"""Sums over x in the loop of a kernel that reduces the same [x, r] array over r
(helion.inductor.mix_order): on the CPU, from the generated kernels."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch

import helion
from helion._compat import requires_torch_version
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_resident_reductions import staged_tensors
from helion._testing.cute_source import function_from_ast
from helion._testing.inductor_cpu import SOURCE_RE
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import fake_cuda
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import stock_inductor_fusion

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor import scheduler
from torch._inductor.choices import InductorChoices
from torch._inductor.exc import InductorError
from torch._inductor.fx_passes.control_dependencies import preserve_node_ordering
from torch._inductor.scheduler import Scheduler
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from helion.inductor import config as inductor_backend_config
from helion.inductor import fusion_plan
from helion.inductor import mix_order
from helion.inductor.choices import HelionChoices
from helion.inductor.choices import is_split
from helion.inductor.fx_passes.post_grad import HelionPostGradPass
from helion.inductor.support import MIX_ORDER_FINISHES
from helion.inductor.support import MIX_ORDER_LAYOUTS
from helion.inductor.support import mix_order_split
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

X, R = 65536, 384
# Rows that Inductor's own pairs do not take, as no power of two divides 35**3. So a loop
# over them comes from join_sums_over_x().
ODD = 42875
# Rows that no split divides
PRIME = 65537

_needs_finishes = pytest.mark.skipif(
    not MIX_ORDER_FINISHES, reason="this PyTorch asks no kernel to end the sums"
)


@pytest.fixture(autouse=True)
def _stock_inductor_fusion(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for setting in ("HELION_INDEX_DTYPE", "HELION_DISABLE_AUTOTUNER_HEURISTICS"):
        monkeypatch.delenv(setting, raising=False)
    with stock_inductor_fusion():
        yield


def _mixed(fn: Callable[..., object], *args: torch.Tensor, **options) -> list[str]:
    """The kernels of a searched graph that run sums over x in the loop of a sum over
    r."""
    options = {"autotune_effort": "full", **options}
    return [s for s in helion_sources(fn, *args, **options) if "ws[0, tile_y" in s]


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("small_too", [False, True])
def test_inductors_pairs_need_a_large_array_by_default(backend, small_too) -> None:
    def fn(x):
        return x.sum(-1), x.sum(0)

    options = {"triton.mix_order_reduction_non_strict_mode": small_too}
    x = cuda_tensor(8192, 384)
    assert bool(_mixed(fn, x, backend=backend, **options)) == small_too


def _all_loops_pay():
    """For what a loop leaves, whatever it saves. With several results it can take a launch
    more."""
    return mock.patch.object(fusion_plan._Cost, "pays", return_value=True)


def _scaled(x):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_the_loop_adds_up_what_it_computes(backend: str) -> None:
    (kernel,) = _mixed(_scaled, cuda_tensor(X, R), backend=backend)
    assert kernel.endswith("""\
    for tile_y in hl.tile(2048):
        rdim = hl.zeros([tile_y, 384]).size(1)
        part0 = hl.zeros([tile_y, rdim], dtype=torch.float32)
        for tile_x in hl.tile(32):
            tmp0 = in0[tile_y, tile_x, :]
            tmp1 = torch.sum(tmp0, -1)
            tmp2 = tmp1.reshape([tile_y, tile_x, 1])
            tmp3 = tmp0 * tmp2
            out0[tile_y, tile_x, :] = tmp3
            part0 = part0 + torch.sum(tmp3, 1)
        ws[0, tile_y, :] = part0
""")


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("sums_in", [torch.float32, torch.float64])
def test_rows_summed_in_float64_stay_apart(backend: str, sums_in: torch.dtype) -> None:
    # The dtype of the sum counts, not that of x.
    def fn(x):
        y = x.float() * x.to(sums_in).sum(-1, keepdim=True).float()
        return y, y.sum(0)

    for dtype in (torch.float32, torch.float64):
        joined = _mixed(fn, cuda_tensor(X, R, dtype=dtype), backend=backend)
        assert bool(joined) is (sums_in == torch.float32)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_loop_takes_no_later_reduction_over_r(backend: str) -> None:
    # Inductor compares one reader of x at a time, so the two reductions over r meet only
    # when the loop has formed.
    def sum_in_float64(x):
        return x.sum(-1), x.sum(0), x.sum(-1, dtype=torch.float64)

    def amax(x):
        return x.sum(-1), x.sum(0), x.amax(-1)

    for fn in (sum_in_float64, amax):
        (kernel,) = _mixed(fn, cuda_tensor(ODD, R), backend=backend, **NEXT_READER)
        assert "float64" not in kernel and "torch.amax(" not in kernel


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_an_own_pair_takes_no_sum_that_waits_for_a_loop(backend: str) -> None:
    # Inductor would pair the product over x with the first reduction over r, and add
    # the sum over x to them, which _can_join() keeps apart from such rows.
    def fn(x, y, z, rows):
        return rows(x - y), (x * y).prod(0), (x + y + z).sum(0), x.sum(-1), z.amax(0)

    def in_float64(x, y, z):
        return fn(x, y, z, lambda t: t.sum(-1, dtype=torch.float64))

    def amax(x, y, z):
        return fn(x, y, z, lambda t: t.amax(-1))

    for graph in (in_float64, amax):
        args = [cuda_tensor(X, R) for _ in range(3)]
        assert not _mixed(graph, *args, backend=backend)


def _unused(x):
    # Nothing but the two sums reads y, so the kernel does not store it.
    y = x * x.sum(-1, keepdim=True)
    return y.sum(-1), y.sum(0)


def _rms_norm_backward(g, w, rstd, x):
    g, x = g.float(), x.float()
    s = (g * w * x).sum(1, keepdim=True)
    dx = g * w * rstd - s * rstd.pow(3) / x.size(1) * x
    return dx.bfloat16(), (g * x * rstd).sum(0)


def _layer_norm_backward(g, w, _rstd, x):
    g, x = g.float(), x.float()
    centered = x - x.mean(-1, True)
    rstd = (centered.square().mean(-1, True) + 1e-6).rsqrt()
    normed, gw = centered * rstd, g * w
    dx = gw - gw.mean(-1, True) - normed * (gw * normed).mean(-1, True)
    return (dx * rstd).bfloat16(), (g * normed).sum(0), g.sum(0)


def _softmax_backward(g, _w, _rstd, p):
    y = g.float() * p
    z = y - p * y.sum(-1, True)
    return z, z.sum(0)


@pytest.mark.parametrize(
    ("fn", "stored", "sums"),
    [
        (_rms_norm_backward, 1, 1),
        (_layer_norm_backward, 1, 2),
        (_softmax_backward, 1, 1),
        (lambda g, w, rstd, x: _unused(x.float()), 1, 1),
    ],
    ids=["rms_norm", "layer_norm", "softmax", "unused"],
)
def test_one_kernel_runs_the_backward_of_a_norm(fn, stored: int, sums: int) -> None:
    low = {"dtype": torch.bfloat16}
    args = (
        cuda_tensor(32768, 768, **low),
        cuda_tensor(768),
        cuda_tensor(32768, 1),
        cuda_tensor(32768, 768, **low),
    )
    (kernel,) = _mixed(fn, *args)
    assert kernel.count("out0[") == stored and "out1[" not in kernel
    assert kernel.count(", tile_y, :] = part") == sums


def test_a_sum_joins_the_kernel_that_has_most_of_what_it_reads() -> None:
    # The kernel with the sine comes first and has x. The other one has z and w.
    def fn(x, z, w):
        a, b = x.sin() * x.sum(-1, True), z.cos() * w * z.sum(-1, True)
        return a, b, (x * z * w).sum(0)

    # Inductor's own plan has no such loop at 42875 rows.
    (kernel,) = _mixed(fn, *(cuda_tensor(ODD, R) for _ in range(3)))
    assert "torch.cos(" in kernel and "torch.sin(" not in kernel


def _split_as_the_sum(x, w):
    # x.sum(0) has 343 splits of 125 rows, the loops of the last sum.
    return (x * w).sum(1), (x + w).sum(0), x.view(343, 125, R).sum(1)


def _product_beside_the_sum(x, w):
    return (x * w).sum(1), (x + w).sum(0), x.prod(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("fn", [_split_as_the_sum, _product_beside_the_sum])
def test_the_loop_takes_no_other_reduction(fn, backend: str) -> None:
    args = cuda_tensor(ODD, R), cuda_tensor(ODD, R)
    (kernel,) = _mixed(fn, *args, backend=backend)
    assert "torch.prod(" not in kernel and "ws[1, " not in kernel


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_pair_takes_no_sum_of_what_another_kernel_computes(backend: str) -> None:
    # The wrapper would hand y to the pair before it allocates y.
    def fn(x):
        y = x * x
        return x.sum(1), x.sum(0), y, y.sum(0)

    x = cuda_tensor(X, R)
    (kernel,) = _mixed(fn, x, backend=backend, autotune_effort="none")
    assert "ws[1, " not in kernel


# With this limit, Inductor compares each reader of an array with the next one only. So
# two of them can first meet when a third has joined a loop.
NEXT_READER = {"max_fusion_buffer_group_pairwise_attempts": 1}


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("choices", [HelionChoices, InductorChoices])
def test_a_pair_takes_sums_over_x_of_its_own_rows_only(choices, backend: str) -> None:
    # The split of (x + w).sum(0) has the loops of x.view(512, 128, R).sum(1), and is
    # next to it once it has joined the first sum. Together they gave
    #     unexpected group: (65536, 384) != (128, 196608)
    def fn(x, w):
        return (
            (x * w).sum(1),
            x.view(512, 128, R).sum(1),
            x.view(256, 256, R).sum(1),
            (x + w).sum(0),
        )

    args = cuda_tensor(X, R), cuda_tensor(X, R)
    with V.set_choices_handler(choices()):
        (kernel,) = _mixed(fn, *args, backend=backend, **NEXT_READER)
    assert "[tile_y, 384]" in kernel and "ws[1, " not in kernel


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("effort", ["none", "full"])
def test_sums_of_other_rows_that_fused_before_form_no_pair(
    effort: str, backend: str
) -> None:
    # x.sum(1) is split into the loops of the second sum, and the two fuse. As they are
    # then, they could pair with the first sum. But the pair undoes the split:
    #     unexpected group: (32768, 512) != (1048576, 16)
    def fn(x):
        return x.view(32768, 512).sum(1), x.view(16, 32, 32768).sum(2), x.sum(1)

    x = cuda_tensor(16, 1048576)
    assert not _mixed(fn, x, backend=backend, autotune_effort=effort)


def test_two_loops_take_a_sum_each() -> None:
    def fn(x, z):
        y, v = x * x.sum(-1, True), z - z.sum(-1, True)
        return y, v, y.sum(0), v.sum(0)

    first, second = _mixed(fn, cuda_tensor(X, R), cuda_tensor(X, 768))
    assert "hl.zeros([tile_y, 384])" in first and "torch.sum(tmp0, -1)" in first
    assert "hl.zeros([tile_y, 768])" in second and "torch.sum(tmp0, -1)" in second


@pytest.mark.parametrize(
    ("x", "split"),
    [
        (65536, 32),
        # The powers of two come first: 16 divides it, and so does 27.
        (16 * 27 * 125, 16),
        # 20 divides it, and so do 73 and 137. A multiple of 4 comes before them.
        (200020, 20),
        # The largest divisor of 35**3 from 32 down to 16
        (42875, 25),
        (PRIME, 32),
    ],
)
def test_a_split_divides_x_where_one_can(x: int, split: int) -> None:
    # For each of the 8 * 152 splits that a GB300 runs at once, 32 to 63 rows
    with fake_cuda():
        assert mix_order_split(x, torch.device("cuda")) == split
    (kernel,) = _mixed(_scaled, cuda_tensor(x, R))
    divides = x % split == 0
    assert (f"for tile_x in hl.tile({split}):" in kernel) is divides
    # Inductor's own run takes no other split than a power of two that divides x.
    with mock.patch.object(fusion_plan, "_has_orders", lambda nodes: False):
        pair = _mixed(lambda x: (x.sum(0), x.sum(1)), cuda_tensor(x, R))
    assert bool(pair) is (divides and split in (16, 32))


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_the_last_split_of_other_rows_is_shorter(backend: str) -> None:
    (kernel,) = _mixed(_scaled, cuda_tensor(PRIME, R), backend=backend)
    assert kernel.endswith("""\
    split = hl.register_block_size(32, 32)
    for tile_y in hl.tile(65537, block_size=split):
        rdim = hl.zeros([tile_y, 384]).size(1)
        part0 = hl.zeros([rdim], dtype=torch.float32)
        for tile_x in hl.tile(tile_y.begin, tile_y.end):
            tmp0 = in0[tile_x, :]
            tmp1 = torch.sum(tmp0, -1)
            tmp2 = tmp1.reshape([tile_x, 1])
            tmp3 = tmp0 * tmp2
            out0[tile_x, :] = tmp3
            part0 = part0 + torch.sum(tmp3, 0)
        ws[0, tile_y.id, :] = part0
""")


def test_the_shorter_split_has_partials_of_its_own() -> None:
    # 65537 rows are 2048 splits of 32 and one of a single row. A view of 2048 would have
    # no place for the partials of the last one.
    loops = []

    def recording(pair, finished):
        launches = [*mixed(pair, finished)]
        loops.append(sum(launches, fusion_plan.Traffic()))
        yield from launches

    mixed = fusion_plan._mixed_launches
    with mock.patch.object(fusion_plan, "_mixed_launches", recording):
        code = helion_output_code(
            _scaled, cuda_tensor(PRIME, R), autotune_effort="full"
        )
    assert "workspace_0.view(1, 2049, 384)" in code
    # The loop loads x and stores y and the partials. Another launch adds those up.
    row = R * torch.float32.itemsize
    assert loops[-1] == fusion_plan.Traffic((2 * PRIME + 2 * 2049 + 1) * row, 2)


@skipUnlessBackends(["cute"])
def test_a_search_of_other_rows_starts_from_layouts_that_compile() -> None:
    # CuTe refuses the reference config of such a loop, so the seeds have to fit it.
    (source,) = _mixed(_scaled, cuda_tensor(200003, R), backend="cute")
    (function,) = (
        node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
    )
    names = {"torch": torch, "helion": helion, "hl": hl}
    kernel = function_from_ast(function, names, "<sums over x and r>")
    x, ws = torch.empty(200003, R), torch.empty(1, 1563, R)
    with cpu_target():
        bound = cpu_bind(kernel, (x, torch.empty_like(x), ws))
        seeds = bound.config_spec.create_config_generation().seed_flat_config_pairs()
        assert len(seeds) > 4
        assert staged_tensors(bound.to_code(seeds[0][1])) == {"in0"}
        # A longer block from elsewhere would leave rows of ws as they were.
        longer = helion.Config.from_dict(seeds[0][1].config | {"block_sizes": [256, 1]})
        assert bound.config_spec.normalized_config(longer).block_sizes == [128, 1]


def _adds_at_a_computed_index(x, t):
    return _add_rows(x, t, torch.arange(len(x), device=x.device) + 7)


def _sums_overlapping_rows(x):
    s = x.sum(-1, keepdim=True)
    return s, (x * s).sum(0)


def _sums_overlapping_rows_of_a_view(x):
    return _sums_overlapping_rows(x.view(-1).unfold(0, 4096, 2048))


def _sums_rows_from_last_to_first(x):
    return _scaled(x.flip(0))


def _sums_rows_behind_a_pad(x):
    return _scaled(torch.nn.functional.pad(x[:-1], (0, 0, 1, 0)))


def _sums_rows_ahead_of_a_pad(x):
    end = x.view(-1)[-65536 * 4096 :].view(65536, 4096)
    return _scaled(torch.nn.functional.pad(end, (0, 1, 0, 1)))


def _sums_rows_times_one_value_each(x):
    # The 257 values of w[i] are one for each of 257 rows, and not a row.
    y, w = x.view(331, 257, 257).flip(1), x[:331]
    y = y * (y.sum(-1, keepdim=True) * w[..., None])
    return y, y.sum((0, 1))


def _sums_rows_of_a_long_table(x):
    # 524,293 rows of 4,096 values, each of which overlaps the next.
    table = x.view(-1).unfold(0, 4096, 2048)
    y = x * (x + table[x[:, 0].long()]).sum(-1, keepdim=True)
    return y, y.sum(0)


def _sums_rows_far_apart(x):
    # The argument is the first row of a storage with 2**31 elements more.
    return _scaled(x.as_strided((65537, 4096), (32768, 1)))


def _sums_rows_with_gaps(x):
    return _scaled(x.view(len(x), 4, -1)[:, :, :96].flatten(1))


@pytest.mark.parametrize(
    ("fn", "rows", "columns", "backends"),
    [
        (_scaled, 169343, 129, ("cute", "triton")),
        # Rows this short stay apart, whatever their dtype.
        (_scaled, 169343, 128, ("triton",)),
        # No array is loaded as in0[tile_x, :].
        (_sums_rows_with_gaps, PRIME, 400, ("triton",)),
        (_sums_rows_from_last_to_first, PRIME, 4097, ("triton",)),
        (_sums_rows_behind_a_pad, PRIME, 4097, ("triton",)),
        (_sums_rows_ahead_of_a_pad, PRIME, 4097, ("triton",)),
        (_sums_rows_times_one_value_each, 85067, 257, ("triton",)),
        # x of [524309, 4096] has more than 2**31 elements.
        (_scaled, 524287, 4096, ("cute", "triton")),
        (_scaled, 524309, 4096, ("triton",)),
        # Here x itself has, and its storage half as many.
        (_sums_overlapping_rows, 524309, 4096, ("triton",)),
        (_sums_overlapping_rows_of_a_view, 524310, 2048, ("triton",)),
        # Here the table has, and x half as many.
        (_sums_rows_of_a_long_table, 262147, 4096, ("triton",)),
        # Here the rows of x are 2**15 apart, and the last starts 2**31 behind the first.
        (_sums_rows_far_apart, PRIME, 4096, ("triton",)),
        (_adds_at_a_computed_index, PRIME, R, ("triton",)),
    ],
)
def test_cute_takes_other_splits_only_where_it_has_staged_layouts(
    fn, rows: int, columns: int, backends: tuple[str, ...]
) -> None:
    """For bf16 rows of 128 values or fewer, one loop is mostly no faster than separate
    kernels. The other loops that CuTe declines have no start config, but for the rows
    with gaps, and it compiles at most 3 of 120 random configs of each."""
    x = cuda_tensor(rows, columns)
    if fn is _sums_overlapping_rows:
        x = cuda_tensor(rows + 1, columns // 2).as_strided(x.shape, (columns // 2, 1))
    if fn is _sums_rows_far_apart:
        x = cuda_tensor((rows - 1) * 32768 + columns)[:columns]
    args = (x,)
    if fn is _adds_at_a_computed_index:
        args = (x, cuda_tensor(rows + 7, columns))
    with inductor_config.patch(assert_indirect_indexing=False):
        for backend in ("cute", "triton"):
            assert bool(_mixed(fn, *args, backend=backend)) is (backend in backends)


@pytest.mark.parametrize(
    ("setting", "value", "joined"),
    [
        ("HELION_INDEX_DTYPE", "int32", True),
        # Neither leaves a start config that compiles.
        ("HELION_INDEX_DTYPE", "int64", False),
        ("HELION_DISABLE_AUTOTUNER_HEURISTICS", "1", False),
    ],
)
def test_cute_takes_other_splits_only_under_settings_with_staged_layouts(
    monkeypatch: pytest.MonkeyPatch, setting: str, value: str, joined: bool
) -> None:
    def key(backend: str) -> object:
        with (
            inductor_config.patch(cuda_backend="helion"),
            inductor_backend_config.patch(backend=backend),
        ):
            return HelionPostGradPass(None).uuid()

    default = {backend: key(backend) for backend in ("cute", "triton")}
    monkeypatch.setenv(setting, value)
    x = cuda_tensor(PRIME, R)
    assert bool(_mixed(_scaled, x, backend="cute")) is joined
    assert _mixed(_scaled, x, backend="triton")
    # The graph cache would give another process the plan of this one.
    assert (key("cute") == default["cute"]) is joined
    assert key("triton") == default["triton"]


def _reads_at_another_index(x):
    y = x * x.sum(-1, True)
    return y.sum(-1), (y.flip(0) * x).sum(0), y


def _needs_the_finished_sum(x):
    s = x.sum(0)
    return (x * s).sum(-1), s


def _maximum_over_x(x):
    y = x * x.sum(-1, True)
    return y, y.amax(0)


def _product_over_x(x):
    # The loop could multiply, but PyTorch would finish the partial products.
    y = x * x.sum(-1, True)
    return y, y.prod(0)


@pytest.mark.parametrize(
    "fn",
    [
        _reads_at_another_index,
        _needs_the_finished_sum,
        _maximum_over_x,
        _product_over_x,
    ],
)
def test_a_sum_that_the_loop_cannot_add_up_stays_apart(fn) -> None:
    assert not _mixed(fn, cuda_tensor(ODD, R))


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize(
    "rows",
    [
        lambda x: x - x.amax(-1, True),
        lambda x: x * x.prod(-1, True),
        lambda x: x.softmax(-1),
    ],
    ids=["amax", "prod", "softmax"],
)
def test_only_rows_that_are_summed_take_a_sum_over_x(rows, backend: str) -> None:
    def fn(x):
        y = rows(x)
        return y, y.sum(-1), y.sum(0)

    assert not _mixed(fn, cuda_tensor(ODD, R), backend=backend)


def _maximum_of_each_row(_m, x):
    return x.amax(-1), (x * x).sum(0)


def _update_of_each_row(m, x):
    m.copy_((x - m).exp().sum(-1, True).log())
    return x.sum(0)


@pytest.mark.parametrize(
    ("fn", "backend"),
    [
        (_maximum_of_each_row, "cute"),
        (_maximum_of_each_row, "triton"),
        # join_sums_over_x() takes this one under Triton.
        (_update_of_each_row, "cute"),
    ],
)
@pytest.mark.parametrize("x", [ODD, PRIME])
def test_only_the_join_pairs_the_sums_that_waited(x: int, fn, backend: str) -> None:
    # Neither reduction needs the other, so Inductor's check would pair them once the
    # sum over x stops waiting. It has fewer conditions than join_sums_over_x().
    args = cuda_tensor(x, 1), cuda_tensor(x, R)
    assert not _mixed(fn, *args, backend=backend)


def _maximum_beside_a_cast(x):
    return x.bfloat16(), x.amax(-1), x.sum(0)


def _entropy_of_a_softmax(x):
    p = x.softmax(-1)
    return p, (p * p.log()).sum(-1), p.sum(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("fn", [_maximum_beside_a_cast, _entropy_of_a_softmax])
def test_a_plan_keeps_the_reductions_in_inductors_own_loops(fn, backend: str) -> None:
    # In a run in which x.sum(0) waits, the row reduction leaves the loop for a kernel that
    # stores the rows. That plan has fewer bytes, and no loop.
    x = cuda_tensor(X, 2048)
    (kernel,) = _mixed(fn, x, backend=backend)
    assert "-1)" in kernel and "part0 = part0 + torch.sum(" in kernel


def test_a_new_loop_does_not_make_up_for_one_of_inductors() -> None:
    # In the run that shows the loops, z has two sums in one, and x.sum(0) is in none.
    def fn(x, z):
        y = z * z.sum(-1, keepdim=True)
        return *_maximum_beside_a_cast(x), y, y.sum(0), (y * z).sum(0)

    own, new = _mixed(fn, cuda_tensor(X, 2048), cuda_tensor(X, R))
    assert "torch.amax(" in own and own.count("ws[") == 1
    assert "torch.amax(" not in new and new.count("ws[") == 2


def _scaled_and_rounded(x):
    y = (x * x.sum(-1, keepdim=True)).bfloat16()
    return y, y.sum(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_loop_has_to_save_enough(backend: str) -> None:
    # In a kernel of its own, the sum over x loads y again: 38 MB of float32, or 19 MB
    # of bfloat16.
    x = cuda_tensor(24576, R)
    assert _mixed(_scaled, x, backend=backend)
    assert not _mixed(_scaled_and_rounded, x, backend=backend)
    with mock.patch.object(fusion_plan, "MIN_SAVED_IN_LOOP", 0):
        assert _mixed(_scaled_and_rounded, x, backend=backend)


def test_each_loop_has_to_save_enough() -> None:
    def fn(*xs):
        return [y for x in xs for y in _scaled_and_rounded(x)]

    small, large = cuda_tensor(24576, R), cuda_tensor(X, R)
    assert not _mixed(fn, small, small.clone(), small.clone())
    # A loop that pays does not bring in one that does not.
    (kernel,) = _mixed(fn, small, large)
    assert "for tile_y in hl.tile(2048):" in kernel


def test_the_sums_of_a_loop_that_does_not_pay_fuse_as_usual() -> None:
    def fn(x, z):
        y = x * x.sum(-1, keepdim=True)
        return *_scaled(z), y.sum(0), y.square().sum(0)

    # Each sum over x would save a load of the 25 MB of x.
    args = cuda_tensor(16384, R), cuda_tensor(X, R)
    sources = helion_sources(fn, *args, autotune_effort="full")
    assert sum("ws[0, tile_y, :]" in source for source in sources) == 1
    # One kernel has both.
    assert sum("acc1 = acc1 + torch.sum(" in source for source in sources) == 1


def test_inductors_own_loops_need_not_pay() -> None:
    def fn(x, z):
        return x.sum(1), x.sum(0), *_scaled(z)

    # That of x saves one load of 19 MB.
    low = cuda_tensor(24576, R, dtype=torch.bfloat16)
    assert len(_mixed(fn, low, cuda_tensor(X, 768))) == 2


def test_more_in_inductors_own_loop_has_to_save_enough_too() -> None:
    # Its loop has x.sum(1) and x.sum(0). It can compute y and sum it, too.
    def fn(*xs):
        out = []
        for x in xs:
            rows = x.sum(1, keepdim=True)
            y = (x * rows).bfloat16()
            out += [rows, x.sum(0), y, y.sum(0)]
        return out

    small, large = cuda_tensor(24576, R), cuda_tensor(X, R)
    for args, sums in (
        ([small], [1]),
        ([large], [2]),
        # What one loop saves does not count for another. (Equal kernels are one here.)
        ([small, small.clone(), small.clone()], [1]),
        ([small, large], [1, 2]),
    ):
        kernels = _mixed(fn, *args)
        assert [kernel.count("ws[") for kernel in kernels] == sums


def test_a_loop_has_to_pay_without_another_one() -> None:
    # Both sums over x load c, and one kernel has them if there is no loop. One loop alone
    # saves a load of y, but c is loaded once more. Two would save 87 MiB.
    def fn(a, b, c):
        y, z = ((x * x.sum(-1, keepdim=True)).bfloat16() for x in (a, b))
        return y, z, (y * c).sum(0), (z * c).sum(0)

    a, b = cuda_tensor(2 * X, R), cuda_tensor(2 * X, R)
    assert not _mixed(fn, a, b, cuda_tensor(2 * X, R, dtype=torch.bfloat16))


def test_what_has_no_loop_fuses_as_in_the_best_plan() -> None:
    # A loop takes no row with a stride. There the best plan is one in which the split of
    # the last sum takes y before any other pair forms.
    def first(x):
        y = x * x.flatten()[:768:2]
        return y, y.sum(-1), (y * x).sum(0)

    def fn(x, z):
        return *first(x), *_scaled(z)

    x, z = cuda_tensor(X, R), cuda_tensor(X, 768)
    alone = helion_sources(first, x, autotune_effort="full")
    beside = helion_sources(fn, x, z, autotune_effort="full")
    assert _mixed(fn, x, z) and set(alone) < set(beside)


def test_a_loop_forms_beside_a_part_that_keeps_inductors_plan() -> None:
    # That part is best as Inductor plans it. In the run that shows the loops its split
    # takes y, and another kernel loads x again.
    def own(x):
        y = x * x.flatten()[:768:2]
        return (x * x.sum(-1, keepdim=True)).bfloat16(), y, y.sum(0)

    def fn(x, z):
        return *own(x), *_scaled(z)

    x = cuda_tensor(24576, R)
    assert _mixed(fn, x, cuda_tensor(X, 768))
    alone = helion_sources(own, x, autotune_effort="full")
    beside = helion_sources(fn, x, cuda_tensor(X, 768), autotune_effort="full")
    assert set(alone) < set(beside)


def test_inductors_own_loop_takes_the_same_beside_a_new_one() -> None:
    # CuTe has no fast rows for a sum of integers, so no new loop takes one. Inductor's
    # own does, and then the value that is computed from it.
    def own(x):
        return x.int().sum(1) + 1, x.sum(0)

    def fn(x, z):
        return *own(x), *_scaled(z)

    x, z = cuda_tensor(X, R), cuda_tensor(X, 768)
    (alone,) = _mixed(own, x)
    assert alone in _mixed(fn, x, z)
    assert len(_mixed(fn, x, z)) == 2


def test_a_loop_and_what_has_none_may_need_two_orders() -> None:
    # The kernels of a loop fuse in the order of the scores. In that of the best plan
    # without loops, none would compute z for its sum. What has no loop needs that order:
    # its split takes y before y.sum(-1) can.
    def scaled(x, w):
        z = x * x.sum(-1, keepdim=True)
        y = x * w
        return y, z, (y * z).sum(0), y.amax()

    def first(x):
        y = x * x.flatten()[:768:2]
        return y, y.sum(-1), (y * x).sum(0)

    def fn(x, w, z):
        return *scaled(x, w), *first(z)

    x, w = cuda_tensor(X, R), cuda_tensor(R)
    alone = helion_sources(first, x, autotune_effort="full")
    beside = helion_sources(fn, x, w, cuda_tensor(X, R), autotune_effort="full")
    assert _mixed(fn, x, w, cuda_tensor(X, R)) and set(alone) < set(beside)


def test_two_loops_pay_for_what_they_gather_twice() -> None:
    # One kernel for both sums over x loads t[i] once, and the two loops twice. That is
    # 48 MiB, if all rows of t are read.
    def fn(a, b, t, i):
        y, z = ((x * x.sum(-1, keepdim=True)).bfloat16() for x in (a, b))
        return y, z, (y * t[i]).sum(0), (z * t[i]).sum(0)

    a, b, i = cuda_tensor(X, R), cuda_tensor(X, R), cuda_tensor(X, dtype=torch.int64)
    for rows in (X, 256):
        t = cuda_tensor(rows, R, dtype=torch.bfloat16)
        assert bool(_mixed(fn, a, b, t, i, assert_indirect_indexing=False)) is (
            rows < X
        )


def test_what_has_no_loop_does_not_keep_loops_out() -> None:
    # The run that shows the loops also puts t * y.sum(0) into the kernel of y. That saves
    # 16.5 MiB, but it is no loop.
    def fn(t, z):
        y = t.relu()
        return y, t * y.sum(0), *_scaled(z)

    assert _mixed(fn, cuda_tensor(64, X), cuda_tensor(X, 768))


def test_a_kernel_that_reads_two_loops_does_not_add_up_what_they_save() -> None:
    # y.sum(0) and z.sum(0) would each save 21 MiB in a loop of Inductor's. Another kernel
    # has the last step of a.sum(0) and of b.sum(0).
    def fn(a, b):
        r, s = a.sum(1, keepdim=True), b.sum(1, keepdim=True)
        y, z = a * r, b * s
        return r, s, y, z, a.sum(0) + b.sum(0), y.sum(0), z.sum(0)

    kernels = _mixed(fn, cuda_tensor(12288, 512), cuda_tensor(12288, 512))
    assert kernels and not any("ws[1, tile_y, :]" in kernel for kernel in kernels)


def test_a_reduction_stays_in_inductors_loop_if_its_nodes_stay_together() -> None:
    # x is as long as it is wide, so an ordinary kernel could have both reductions, too. No
    # sum of x is split: neither waits for a loop, and that of z takes no node of theirs.
    def fn(x, z):
        return x.sum(1), (x * x.T).sum(0), *_scaled(z)

    assert len(_mixed(fn, cuda_tensor(12288, 12288), cuda_tensor(X, R))) == 2


def test_a_loop_that_stays_waits_for_no_result_of_its_own() -> None:
    # The loop of z updates m, which has to wait for what reads m before. Inductor drops
    # that inside of a kernel. While the loop of y is tried, that of z stays as it is.
    #     AssertionError: Topological sort failed!
    # (CuTe takes no such update into a loop.)
    def fn(x, z, m):
        k = z.sum(-1, keepdim=True).sign()
        total = (z + k).sum(0)
        m.copy_(m * k)
        y = torch.cat([x, x * k], -1)
        return total, y.sum(0), y.sum(-1)

    args = cuda_tensor(X, R), cuda_tensor(X, R), cuda_tensor(X, 1)
    kernels = _mixed(fn, *args, backend="triton")
    assert len(kernels) == 2
    assert any(re.search(r"in\d\[tile_y, tile_x\] = ", kernel) for kernel in kernels)


def _launches(code: str) -> list[str]:
    """The kernels in the order in which they run, without those that finish a sum."""
    names = re.findall(r"^    .*\bhelion_(\w+)_\d+\(", code, re.MULTILINE)
    return [name for name in names if name != "partials_sum"]


def test_the_kernels_of_a_loop_keep_their_place_among_the_others() -> None:
    # The loop comes after rows, which reads m before the update, and ahead of the update,
    # which needs its sum.
    def fn(x, m, v):
        early, rows = v.relu(), m.float().sum(-1)
        y = x * x.sum(-1, keepdim=True)
        total = (y + m).sum(0)
        m.copy_(y * total + early)
        return early, rows, y, total

    low = cuda_tensor(X, R, dtype=torch.bfloat16)
    args = cuda_tensor(X, R), low, cuda_tensor(X, R)
    assert _launches(helion_output_code(fn, *args, autotune_effort="full")) == [
        "fused__to_copy_sum",
        "fused_add_mul_sum",
        "fused_add_copy_copy__mul_relu",
    ]


def test_an_update_waits_for_a_reader_that_a_loop_leaves() -> None:
    # m keeps its values until (m * x).amax(0) has read them. Without the loop that is in
    # the kernel of y, which the update needs anyway. Inductor drops the wait for such a
    # kernel, if both access m at one index. The loop takes the kernel apart:
    #     fused_mul_sum, fused_add_copy__mul, fused_amax_mul
    # No graph is known that gets there. So this drops each such wait.
    prune = scheduler._prune_redundant_deps

    def drop_all(*args):
        with mock.patch.object(Scheduler, "fusable_weak_dep", return_value=True):
            prune(*args)

    def fn(x, w, m):
        y = x * w * (x * w).sum(-1, keepdim=True)
        out = (m * y).sum(-1), (m * x).amax(0), y, y.sum(0)
        m.copy_(m + y * out[-1])
        return out

    args = cuda_tensor(X, R), cuda_tensor(X, R), cuda_tensor(X, R)
    with mock.patch.object(scheduler, "_prune_redundant_deps", drop_all):
        code = helion_output_code(fn, *args, autotune_effort="full")
    assert "ws[0, tile_y, :] = " in code
    launches = _launches(code)
    (update,) = (i for i, name in enumerate(launches) if "copy_" in name)
    assert all("amax" not in name for name in launches[update:])


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_try_keeps_the_order_of_two_conditionals(backend: str) -> None:
    # The second waits for the first, which reads y. In the try for the loop of y.sum(0),
    # the kernel of y must not take the sum that reads `second`:
    #     RuntimeError: Cycle detected in memory planning graph
    def cond(p, x):
        branches = (lambda a: (a.sin(),)), (lambda a: (a.cos(),))
        return torch.ops.higher_order.cond(p, *branches, (x,))[0]

    def fn(p, x, u, c):
        y = x * c
        first, second = cond(p, y), cond(p, u)
        return first, second, y, (y + second).sum(1), y.sum(0)

    args = torch.tensor(True), cuda_tensor(ODD, R), cuda_tensor(R), cuda_tensor(1)
    assert not _mixed(fn, *args, backend=backend)


def test_a_list_on_the_cpu_keeps_inductors_plan() -> None:
    # PyTorch's Triton backend for the CPU keeps the list as one node, called op3_op4. The
    # loop of y.sum(0) would need the ancestors of op3 and op4:
    #     KeyError: 'op3'
    # This stops at the plan, as the rest of the compile needs a GPU and a Triton with a
    # backend for the CPU.
    def fn(x, a, b):
        y = x * x.sum(-1, keepdim=True)
        return y, y.sum(0), *torch._foreach_add([a, b], 1)

    choose = fusion_plan.LeastTraffic.__call__

    def planned(self, nodes):
        assert not fusion_plan._loops(choose(self, nodes))
        raise RuntimeError("planned")

    cpu = torch.device("cpu")
    args = (cuda_tensor(X, R), *(cuda_tensor(n, device=cpu) for n in (64, 32)))
    with (
        inductor_config.patch(cpu_backend="triton", compile_threads=1),
        mock.patch.object(fusion_plan.LeastTraffic, "__call__", planned),
        pytest.raises(InductorError, match="RuntimeError: planned"),
    ):
        _mixed(fn, *args)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_loop_beside_a_list_waits_for_no_result_of_its_own(backend: str) -> None:
    # The loop of y updates k. That has to wait for q, which reads k, and y needs q too.
    # Inductor drops the wait and fills in all other dependencies again, also that of the
    # sum on y, which is in the same loop. The kernels of the list are sorted by them:
    #     AssertionError: Topological sort failed!
    def fn(x, k, a, b):
        q = k * k.sum(-1, keepdim=True)
        y = x * x.sum(-1, keepdim=True) * q.amax(0)
        k.copy_(y)
        return y, q, (y * q).sum(0), *torch._foreach_add([a, b], 1)

    args = (cuda_tensor(X, R) for _ in range(4))
    # CuTe takes no update of an array that the loop loads, and it does not load k.
    assert _mixed(fn, *args, backend=backend)


def test_a_mean_stays_in_its_loop() -> None:
    # No graph is known in which a sum over x would take it out.
    mean = {"op0": fusion_plan._Mean(frozenset({"op0"}), loops=True)}
    own = fusion_plan._Cost(fusion_plan.Traffic(2**30, 3, means=mean), 0)
    assert fusion_plan._Cost(fusion_plan.Traffic(0, 2, means=mean), 0).pays(own)
    assert not fusion_plan._Cost(fusion_plan.Traffic(0, 2), 0).pays(own)


def test_a_loop_without_new_sums_is_not_tried() -> None:
    # Inductor pairs x.sum(-1) with the product. One run shows its loop and that of z, and
    # only the latter is tried.
    def fn(x, z):
        return x.sum(-1), x.prod(0), z.sum(-1), z.sum(0)

    runs = mock.Mock(wraps=fusion_plan._fused)
    with mock.patch.object(fusion_plan, "_fused", runs):
        assert len(_mixed(fn, cuda_tensor(X, R), cuda_tensor(ODD, R))) == 2
    assert runs.call_count == 2


def test_a_loop_takes_no_more_launches() -> None:
    # The values of both results come in another order than those of the partials, so that
    # each sum has a launch of its own behind the loop, and then a kernel computes both
    # products. Without the loop a kernel finishes the sums with their products. (From
    # December 2026 on, PyTorch's loop takes as few launches. PyTorch 2.16 has none for
    # partials in another order.)
    def fn(x, a):
        y = x * x.sum((1, 2), keepdim=True)
        return y, y.mT.sum(0) * a, (y * x).mT.sum(0) * a

    args = cuda_tensor(X, 12, 32), cuda_tensor(32, 12)
    with _all_loops_pay():
        looped = helion_output_code(fn, *args, autotune_effort="full")
    found = helion_output_code(fn, *args, autotune_effort="full")
    assert ("ws[" in looped) is MIX_ORDER_FINISHES
    if not MIX_ORDER_FINISHES:
        return
    if MIX_ORDER_LAYOUTS:
        assert "ws[" in found
    else:
        assert "ws[" not in found
        assert _calls(found) == _calls(looped) - 1


def test_two_loops_have_to_save_more_than_inductors_one() -> None:
    # Inductor has both sums over x in one loop, as they share c, and a.sum(1) apart. Two
    # loops would have each beside its own row sum. Either plan loads four arrays.
    def fn(a, b, c, z):
        return a.sum(1), b.sum(1), (a * c).sum(0), (b + c).sum(0), *_scaled(z)

    a, b, c = (cuda_tensor(16384, R) for _ in range(3))
    kernels = _mixed(fn, a, b, c, cuda_tensor(X, 768))
    assert sorted(kernel.count("ws[") for kernel in kernels) == [1, 2]


def test_a_loop_has_to_save_enough_against_any_other_plan() -> None:
    # A kernel for (y * x).sum(0) alone loads y and x, and the loop neither. But that sum
    # can also take y, so that only y.sum(-1) reads it back. Against that a loop saves one
    # load, of 27 MB with 160 columns.
    def fn(*xs):
        ys = [(x, x.relu()) for x in xs]
        return [z for x, y in ys for z in (y, y.sum(-1), (y * x).sum(0))]

    x, z, longer = (cuda_tensor(ODD, r) for r in (160, 160, 256))
    assert not _mixed(fn, x)
    assert not _mixed(fn, x, z)
    assert _mixed(fn, longer)
    # The sum of x keeps the place that it has in the best plan without loops.
    alone = helion_sources(fn, x, autotune_effort="full")
    beside = helion_sources(fn, x, longer, autotune_effort="full")
    assert {source for source in alone if source not in beside} == set()


def test_a_loop_over_short_rows_has_to_save_more_under_cute() -> None:
    # A load of y in bfloat16 is 2 bytes for each value, and one in float32 4 bytes.
    short, longer = cuda_tensor(2**18, 128), cuda_tensor(2**18, 160)
    assert _mixed(_scaled, short)
    assert not _mixed(_scaled_and_rounded, short)
    assert _mixed(_scaled_and_rounded, longer)
    assert _mixed(_scaled_and_rounded, short, backend="triton")

    # What another loop saves does not count.
    def fn(x, z):
        return *_scaled_and_rounded(x), *_scaled(z)

    (kernel,) = _mixed(fn, short, cuda_tensor(X, 768))
    assert "hl.zeros([tile_y, 768])" in kernel

    # Inductor's own loop takes the values anyway.
    def more(x):
        rows = x.sum(1, keepdim=True)
        y = (x * rows).bfloat16()
        return rows, x.sum(0), y, y.sum(0)

    (kernel,) = _mixed(more, short)
    assert kernel.count("ws[") == 2


def test_few_values_are_not_worth_a_loop_of_their_own() -> None:
    # Inductor's limits for a pair: 5 * 2**20 values and 4096 rows
    with mock.patch.object(fusion_plan, "MIN_SAVED_IN_LOOP", 0):
        assert not _mixed(_scaled, cuda_tensor(8192, 512))
        assert _mixed(_scaled, cuda_tensor(8192, 768))
    assert not _mixed(_scaled, cuda_tensor(2048, 8192))


@pytest.mark.parametrize("r", [24, 32, 63, 64, 96])
def test_cute_takes_no_sums_of_short_rows(r: int) -> None:
    x = cuda_tensor(524288, r)
    assert bool(_mixed(_scaled, x, backend="cute")) is (r == 96)
    assert _mixed(_scaled, x, backend="triton")
    # Inductor's own pairs stay.
    (kernel,) = _mixed(lambda x: (x.sum(0), x.sum(1)), x, backend="cute")
    assert "for tile_x in hl.tile(128):" in kernel


def _random_numbers(x):
    y = x * x.sum(-1, keepdim=True)
    return y + torch.rand_like(y), y.sum(0)


def _dropout(x):
    y = x * x.sum(-1, keepdim=True)
    return torch.nn.functional.dropout(y, 0.5, True), y.sum(0)


def _sum_of_integers(x):
    y = x * x.int().sum(-1, keepdim=True)
    return y, y.sum(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("fn", [_random_numbers, _dropout, _sum_of_integers])
def test_cute_takes_no_loop_without_fast_rows(fn, backend: str) -> None:
    kernels = _mixed(fn, cuda_tensor(X, R), backend=backend)
    assert bool(kernels) is (backend == "triton")


@pytest.mark.parametrize("rows", [X, PRIME])
def test_a_loop_loads_an_array_that_another_kernel_wrote(rows: int) -> None:
    def fn(x, mask, values):
        x[mask] = values
        return _scaled(x)

    mask = cuda_tensor(rows, R, dtype=torch.bool)
    assert _mixed(fn, cuda_tensor(rows, R), mask, cuda_tensor(1000), backend="cute")


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_cute_takes_no_loop_over_one_row(backend: str) -> None:
    def fn(x):
        y = x.float()
        return y, (y * y.sum(-1, keepdim=True)).sum(0)

    x = cuda_tensor(1, R, dtype=torch.bfloat16).expand(X, R)
    assert bool(_mixed(fn, x, backend=backend)) is (backend == "triton")


def _computes_the_rows_first(x, _one, _i):
    y = x.exp()
    z = y * y.sum(-1, keepdim=True)
    return y, z, z.sum(0)


def _one_row_beside_others(x, one, _i):
    y = x * one
    return y, (y * y.sum(-1, keepdim=True)).sum(0)


def _rows_with_gaps(x, _one, _i):
    y = x.reshape(X, -1)
    y = y * y.sum(-1, keepdim=True)
    return y, y.sum(0)


def _rows_behind_a_gap(x, _one, _i):
    y = x[:, 8:].float()
    y = y * y.sum(-1, keepdim=True)
    return y, y.sum(0)


def _values_at_loaded_places(x, _one, i):
    y = x.gather(1, i)
    y = y * y.sum(-1, keepdim=True)
    return y, y.sum(0)


@pytest.mark.parametrize(
    "fn",
    [
        _computes_the_rows_first,
        _one_row_beside_others,
        _rows_with_gaps,
        _rows_behind_a_gap,
        _values_at_loaded_places,
    ],
)
def test_cute_takes_a_loop_that_loads_another_row_for_each_x(fn) -> None:
    x = cuda_tensor(X, R)
    if fn is _rows_with_gaps:
        x = cuda_tensor(X, 2, R // 2 + 8)[:, :, : R // 2]
    args = cuda_tensor(1, R).expand(X, R), cuda_tensor(X, R, dtype=torch.int64)
    assert _mixed(fn, x, *args, backend="cute", assert_indirect_indexing=False)


@pytest.mark.parametrize(
    ("dtype", "pieces", "gap", "backend"),
    [
        (torch.bfloat16, 2, 5, "cute"),
        (torch.bfloat16, 2, 6, "cute"),
        (torch.bfloat16, 1, 5, "cute"),
        (torch.float32, 2, 5, "cute"),
        (torch.bfloat16, 2, 5, "triton"),
    ],
)
def test_cute_takes_no_rows_in_pieces_that_begin_at_an_odd_half(
    dtype: torch.dtype, pieces: int, gap: int, backend: str
) -> None:
    def fn(x):
        y = x.reshape(X, R).float()
        y = y * y.sum(-1, keepdim=True)
        return y, y.sum(0)

    def ahead(x):
        return fn(x[:, :, :-gap])

    def behind(x):
        return fn(x[:, :, gap:])

    x = cuda_tensor(X, pieces, R // pieces + gap, dtype=dtype)
    joins = backend == "triton" or pieces == 1 or gap * dtype.itemsize % 4 == 0
    # The pieces lie ahead of the gaps or behind them, and the graph or its input is
    # the slice.
    for f, args in ((ahead, x), (behind, x), (fn, x[:, :, :-gap]), (fn, x[:, :, gap:])):
        assert bool(_mixed(f, args, backend=backend)) is joins


def _cat(x):
    y = x * x.sum(-1, keepdim=True)
    return torch.cat([y, 2 * y]), y.sum(0)


def _stack_of_sums(x):
    s = x.sum(-1, keepdim=True)
    return torch.stack([s, 2 * s]), (x * s).sum(0)


def _cat_with_another_array(x, z):
    y = x * x.sum(-1, keepdim=True)
    return torch.cat([y, z]), y.sum(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_cute_takes_no_loop_that_stores_two_parts_of_a_buffer(backend: str) -> None:
    # Both parts of the cat lie in out0, so to CuTe the loop stores out0 twice.
    x = cuda_tensor(X, R)
    for fn in (_cat, _stack_of_sums):
        assert bool(_mixed(fn, x, backend=backend)) is (backend == "triton")
    # Another kernel copies z.
    assert _mixed(_cat_with_another_array, x, cuda_tensor(X, R), backend=backend)


@pytest.mark.parametrize("effort", ["none", "full"])
def test_inductors_own_pair_stores_two_parts_of_a_buffer(effort: str) -> None:
    def fn(x):
        return torch.cat([x * 2, x * 3]), x.sum(-1), x.sum(0)

    assert _mixed(fn, cuda_tensor(X, R), backend="cute", autotune_effort=effort)


def test_a_loop_takes_ten_loads() -> None:
    def fn(*xs):
        y = total = xs[0] * xs[0].sum(-1, True)
        for x in xs[1:]:
            total = total + x
        return y, total.sum(0)

    args = [cuda_tensor(16384, 512) for _ in range(11)]
    assert _mixed(fn, *args[:10])
    assert not _mixed(fn, *args)
    assert _mixed(fn, *args, **{"triton.mix_order_reduction_max_reads": 11})


def _updates_a_row(m, x):
    y = (x - m).exp()
    m.copy_(y.sum(-1, True).log())
    return y, y.sum(0)


def _updates_another_array(m, x):
    y = x * x.sum(-1, True)
    m.copy_(y.sum(-1, True))
    return y, y.sum(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_cute_takes_no_loop_that_updates_what_it_loads(backend: str) -> None:
    args = cuda_tensor(X, 1), cuda_tensor(X, R)
    assert bool(_mixed(_updates_a_row, *args, backend=backend)) is (backend == "triton")
    assert _mixed(_updates_another_array, *args, backend=backend)


def _put_rows(x, t, i):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0), t.index_put((i,), y)


def _add_rows(x, t, i):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0), t.index_put((i,), y, accumulate=True)


def _put_beside_inductors_own_pair(x, t, i):
    return x.sum(-1), x.sum(0), t.index_put((i,), x)


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("fn", [_put_rows, _add_rows, _put_beside_inductors_own_pair])
def test_cute_takes_no_loop_that_stores_at_a_loaded_index(fn, backend: str) -> None:
    # Two rows can store to one element of t, so CuTe refuses most configs of the loop.
    args = cuda_tensor(X, R), cuda_tensor(X, R), cuda_tensor(X, dtype=torch.int64)
    with inductor_config.patch(assert_indirect_indexing=False):
        kernels = _mixed(fn, *args, backend=backend)
    store = "hl.atomic_add(out1, " if fn is _add_rows else "hl.arange(rdim) + 384*"
    assert any(store in kernel for kernel in kernels) is (backend == "triton")
    if fn is _put_beside_inductors_own_pair:
        # Inductor's own pair keeps its two sums.
        assert len(kernels) == 1
        with inductor_config.patch(assert_indirect_indexing=False):
            kernels = _mixed(fn, *args, backend=backend, autotune_effort="none")
        assert any(store in kernel for kernel in kernels) is (backend == "triton")


def _stores_it_turned(y):
    g = y * y.sum(-1, keepdim=True)
    return g, g.mT.contiguous(), g.sum(tuple(range(y.ndim - 1)))


def _stores_another_turned(y):
    # This node has a loop over x and one over r, as its factor depends on r alone.
    g = y * y.sum(-1, keepdim=True)
    scale = torch.arange(y.size(1), device=y.device)
    return g, (y * scale).mT.contiguous(), g.sum(0)


def _moves_its_rows(y):
    g = y * y.sum(-1, keepdim=True)
    return g, g.permute(1, 0, 2).contiguous(), g.sum((0, 1))


def _moves_the_sums(y):
    s = y.sum(-1, keepdim=True)
    g = y * s
    return g, s.squeeze(-1).mT.contiguous(), g.sum((0, 1))


@pytest.mark.parametrize(
    ("fn", "shape", "backend"),
    [
        (_stores_it_turned, (X, R), "cute"),
        (_stores_it_turned, (3000, 64, 256), "cute"),
        (_stores_it_turned, (3000, 64, 256), "triton"),
        (_stores_another_turned, (X, R), "cute"),
        (_moves_its_rows, (3000, 64, 256), "cute"),
        (_moves_the_sums, (3000, 64, 256), "cute"),
        # No split divides these, so that the last one is shorter.
        (_stores_it_turned, (PRIME, R), "cute"),
        (_stores_it_turned, (PRIME, R), "triton"),
        (_moves_its_rows, (331, 263, 256), "cute"),
    ],
)
def test_a_loop_stores_row_after_row(fn, shape: tuple[int, ...], backend: str) -> None:
    # The loop has one row at a time. Turned, its values would go to 256 places, and the
    # rows of the others to places with no fixed step from one to the next:
    #     out1[3000*(tile_x.index % 64) + tile_x.index // 64 + ..., :] = tmp3
    # CuTe refuses most configs of that, and a search can end without one.
    assert not _mixed(fn, cuda_tensor(*shape), backend=backend)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_loop_may_leave_a_gap_between_two_rows(backend: str) -> None:
    def fn(y, out):
        g = y * y.sum(-1, keepdim=True)
        out.copy_(g)
        return g.sum(0)

    args = cuda_tensor(X, R), cuda_tensor(X, R + 64)[:, :R]
    (kernel,) = _mixed(fn, *args, backend=backend)
    assert "out0[tile_y, tile_x, :] = " in kernel


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_loop_may_add_all_rows_to_one_on_triton(backend: str) -> None:
    def fn(x, t, i):
        y = x * x.sum(-1, keepdim=True)
        return y, y.sum(0), t.index_put((i,), y, accumulate=True)

    args = cuda_tensor(X, R), cuda_tensor(1, R), cuda_tensor(X, dtype=torch.int64)
    with inductor_config.patch(assert_indirect_indexing=False):
        kernels = _mixed(fn, *args, backend=backend)
    added = any("hl.atomic_add(" in kernel for kernel in kernels)
    assert added is (backend == "triton")


def test_what_only_the_loop_reads_may_lie_in_any_order() -> None:
    # PyTorch pads an array of 1370 values a row to 1376. The mean and the sum of each row
    # are such arrays, but the loop keeps them in registers.
    def fn(y):
        g = y - y.mean(-1, keepdim=True) * y.sum(-1, keepdim=True)
        return g, g.sum((0, 1))

    (kernel,) = _mixed(fn, cuda_tensor(128, 1370, 768))
    assert re.findall(r"out\d+\[.*\] = ", kernel) == ["out0[tile_y, tile_x, :] = "]


@pytest.mark.parametrize("effort", ["none", "full"])
def test_inductors_own_pair_adds_at_a_loaded_index(effort: str) -> None:
    def fn(x, t, i):
        return x.sum(-1), x.sum(0), t.index_put((i,), x, accumulate=True)

    args = cuda_tensor(X, R), cuda_tensor(X, R), cuda_tensor(X, dtype=torch.int64)
    with inductor_config.patch(assert_indirect_indexing=False):
        (kernel,) = _mixed(fn, *args, backend="cute", autotune_effort=effort)
    assert "hl.atomic_add(out1, " in kernel


def _updates_by_an_input(x, s, m):
    y = x + s
    m.copy_(m + s)
    return y.sum(-1), y.sum(0)


def _updates_by_the_sum(x, s, m):
    v = x.sum(-1, True)
    m.copy_(m + v)
    return v, x.sum(0)


@pytest.mark.parametrize("effort", ["none", "full"])
@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_cute_takes_no_loop_that_repeats_an_update(backend: str, effort: str) -> None:
    # CuTe would add s to m for each of the 384 elements of a row.
    args = cuda_tensor(X, R), cuda_tensor(X, 1), cuda_tensor(X, 1)
    options = {"backend": backend, "autotune_effort": effort}
    (kernel,) = _mixed(_updates_by_an_input, *args, **options)
    assert ("in2[tile_y, tile_x] = " in kernel) is (backend == "triton")
    (kernel,) = _mixed(_updates_by_the_sum, *args, **options)
    assert "in1[tile_y, tile_x] = " in kernel


def test_cute_keeps_the_update_out_whatever_class_chooses() -> None:
    # The update meets the loop when y.sum(0) has joined it, so nothing asks
    # takes_mix_order_pair().
    args = cuda_tensor(X, R), cuda_tensor(X, 1), cuda_tensor(X, 1)
    with V.set_choices_handler(InductorChoices()):
        (kernel,) = _mixed(_updates_by_an_input, *args, backend="cute", **NEXT_READER)
    assert "in2[tile_y, tile_x] = " not in kernel


def test_a_loop_can_store_at_an_index_that_it_computes() -> None:
    def fn(x, t):
        y = x * x.sum(-1, keepdim=True)
        rows = torch.arange(X, device=x.device) + 7
        return y, y.sum(0), t.index_put((rows,), y)

    with inductor_config.patch(assert_indirect_indexing=False):
        (kernel,) = _mixed(fn, cuda_tensor(X, R), cuda_tensor(X + 7, R), backend="cute")
    assert "out1[" in kernel


def _sum_over_x_needs_the_rows(b, p, q, x):
    # The buffer of m is free after the loop, and s fits into it.
    m = b.sum(-1, True)
    s = (x - m).exp().sum(-1, True)
    y = x * s
    return s, y, y.sum(0)


def _sum_over_x_needs_no_row(b, p, q, x):
    # The first result fits into the buffer of b.sum().
    return b.sum(-1, True) + p * q, (x * p * q).sum(-1), x.sum(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize("fn", [_sum_over_x_needs_the_rows, _sum_over_x_needs_no_row])
@pytest.mark.parametrize("x", [ODD, PRIME])
def test_cute_keeps_the_loops_inputs_apart_from_its_outputs(
    x: int, fn, backend: str
) -> None:
    args = (cuda_tensor(x, r) for r in (96, 1, 1, R))
    (kernel,) = _mixed(fn, *args, backend=backend)
    assert ("in_out0" in kernel) is (backend == "triton")


@pytest.mark.parametrize("effort", ["none", "full"])
def test_cute_keeps_them_apart_in_inductors_own_pair(effort: str) -> None:
    # Inductor pairs the two sums of x. Then the second result joins them, and fits
    # into the buffer of b.sum().
    def fn(b, p, q, x):
        s = (x * p * q).sum(-1)
        return s, b.sum(-1, True) + p * q, x.sum(0)

    args = (cuda_tensor(X, r) for r in (96, 1, 1, R))
    (kernel,) = _mixed(fn, *args, backend="cute", autotune_effort=effort)
    assert "in_out0" not in kernel


def _calls(code: str) -> int:
    """The launches of a module."""
    calls = r"\bhelion_(?!in_sequence)\w+\(|\.sum\(dim=0\)|\.copy_\("
    return len(re.findall(calls, code.split("def call(")[1]))


def _two_casts(x, z):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0).bfloat16(), (y * x).sum(0).bfloat16()


def _cast_and_sum(x, z):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0).bfloat16(), (y * x).sum(0, keepdim=True)


def _casts_in_turn(x, z):
    # The second cast waits for the first, by way of a kernel of PyTorch.
    y = x * x.sum(-1, keepdim=True)
    a = y.sum(0).bfloat16()
    return y, a, ((y * x).sum(0) + a.sort().values).bfloat16()


def _sums_in_bfloat16(x, z):
    # The first two are rounded, the third is not.
    z = z.bfloat16()
    return z.sum(1), z.sum(0), (z * 2).sum(0).float(), z.sum(0, dtype=torch.float32)


def _joined(x, z):
    y = x * x.sum(-1, keepdim=True)
    return y, torch.cat((y.sum(0), (y * x).sum(0)))


def _product(x, z):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0).bfloat16(), (y * x).sum(0) * 2


def _two_casts_of_a_sum(x, z):
    y = x * x.sum(-1, keepdim=True)
    s = y.sum(0)
    return y, s.bfloat16(), s.half()


def _reversed(x, z):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0).flip(0).bfloat16()


def _casts_to_other_types(x, z):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0).to(torch.uint8), (y * x).sum(0).double()


def _cast_to_complex(x, z):
    y = x * x.sum(-1, keepdim=True)
    return y, y.sum(0).to(torch.complex64), (y * x).sum(0)


@pytest.mark.skipif(MIX_ORDER_FINISHES, reason="one launch ends and casts the sums")
@pytest.mark.parametrize(
    ("fn", "casts"),
    [
        (_two_casts, [["out0[", "out1["]]),
        (_cast_and_sum, [["out0["]]),
        (_casts_in_turn, [["out0["], ["out0["]]),
    ],
)
def test_one_kernel_casts_the_sums_of_a_loop(fn, casts: list[list[str]]) -> None:
    args = cuda_tensor(X, R), cuda_tensor(X, R)
    with _all_loops_pay():
        sources = helion_sources(fn, *args, autotune_effort="full")
    assert any("ws[1, tile_y, :]" in source for source in sources)
    found = [
        [out for out in ("out0[", "out1[", "out2[") if out in source]
        for source in sources
        if ".to(torch.bfloat16)" in source
    ]
    assert found == casts


@_needs_finishes
@pytest.mark.parametrize(
    ("fn", "casts", "launches"),
    [
        (
            _sums_in_bfloat16,
            [".to(torch.bfloat16)", ".to(torch.bfloat16).to(torch.float32)", ""],
            2,
        ),
        (_two_casts, [".to(torch.bfloat16)", ".to(torch.bfloat16)"], 2),
        (_cast_and_sum, [".to(torch.bfloat16)", ""], 2),
        # A kernel for the second cast
        (_casts_in_turn, [".to(torch.bfloat16)", ""], 3),
        (_joined, ["", ""], 2),
        # One for the product
        (_product, [".to(torch.bfloat16)", ""], 3),
        # One for both casts
        (_two_casts_of_a_sum, [""], 3),
        (_reversed, [""], 3),
        (_casts_to_other_types, [".to(torch.uint8)", ".to(torch.float64)"], 2),
        # A kernel for the cast
        (_cast_to_complex, ["", ""], 3),
    ],
)
def test_one_launch_ends_the_sums_of_a_loop(
    fn, casts: list[str], launches: int
) -> None:
    args = cuda_tensor(X, R), cuda_tensor(X, R)
    with _all_loops_pay():
        code = helion_output_code(fn, *args, autotune_effort="full")
    (fold,) = (s for s in SOURCE_RE.findall(code) if "torch.float64" in s)
    ends = [line.strip() for line in fold.splitlines() if "] = acc" in line]
    assert ends == [
        f"out{i}[tile_x] = acc{i}.to(torch.float32){cast}"
        for i, cast in enumerate(casts)
    ]
    # Each sum has a loop of its own, all of the same blocks.
    assert fold.count("for tile_x in hl.tile(384, block_size=block_x):") == len(casts)
    assert fold.count("for tile_r in hl.tile(256, block_size=block_r):") == len(casts)
    assert _calls(code) == launches


@_needs_finishes
def test_a_sum_keeps_each_rounding() -> None:
    def fn(x):
        y = x * x.sum(-1, keepdim=True)
        return (
            y,
            y.sum(0).bfloat16().float(),
            (y * x).sum(0).half().bfloat16(),
            # fp32 holds each int16, but not each int64.
            x.sum(0).short().float().short(),
            (y + 1).sum(0).long().float().long().bfloat16(),
        )

    # Dynamo records the casts of the program. Alone, make_fx traces a pair of casts to
    # the types that the kernel computes in, which need not round the value.
    gm = torch._dynamo.export(fn)(torch.empty(X, R)).graph_module
    with torch.fx.traceback.preserve_node_meta():
        code = helion_output_code(
            torch.fx.Interpreter(gm).run, cuda_tensor(X, R), autotune_effort="full"
        )
    there, back = ".to(torch.bfloat16)", ".to(torch.float32)"
    assert f"out0[tile_x] = acc0.to(torch.float32){there}{back}\n" in code
    half = f".to(torch.float16){back}{there}"
    assert f"out1[tile_x] = acc1.to(torch.float32){half}\n" in code
    assert "out2[tile_x] = acc2.to(torch.float32).to(torch.int16)\n" in code
    wide = f".to(torch.int64){back}.to(torch.int64){there}"
    assert f"out3[tile_x] = acc3.to(torch.float32){wide}\n" in code
    assert _calls(code) == 2


@_needs_finishes
def test_a_cast_that_turns_the_values_keeps_its_kernel() -> None:
    # It loads [12, 32] sums and stores them as [32, 12]. The launch would store them in
    # the order of the partials.
    def fn(x):
        y = x * x.sum((1, 2), keepdim=True)
        return y, y.sum(0).bfloat16().mT.contiguous()

    with _all_loops_pay():
        code = helion_output_code(fn, cuda_tensor(X, 12, 32), autotune_effort="full")
    assert "out0[tile_x] = acc0.to(torch.float32)\n" in code
    assert _calls(code) == 3


@_needs_finishes
def test_a_cast_that_is_checked_keeps_its_kernel() -> None:
    # Inductor checks what a kernel loads and stores, but not the launch that ends a sum.
    def fn(x):
        y = x * x.sum(-1, keepdim=True)
        return y, y.sum(0).half()

    options = {"autotune_effort": "full", "nan_asserts": True}
    code = helion_output_code(fn, cuda_tensor(X, R), **options)
    assert "out0[tile_x] = acc0.to(torch.float32)\n" in code
    (cast,) = re.findall(r"helion_fused__to_copy_\d\((\w+), (\w+)\)", code)
    for name in cast:
        assert f"assert not {name}.isnan()" in code


def test_casts_that_wait_for_each_other_keep_their_kernels() -> None:
    # The cast of s waits for that of t, by way of a sort. The kernel of s comes first,
    # as another sort reads s. One kernel for both casts would wait for itself:
    #     Cycle detected in memory planning graph
    def fn(x):
        y = x * x.sum(-1, keepdim=True)
        s, t = y.sum(0), (y * x).sum(0).bfloat16()
        return y, s.sort().values, (s + t.sort().values).bfloat16(), t

    with _all_loops_pay():
        sources = helion_sources(fn, cuda_tensor(X, R), autotune_effort="full")
    assert any("ws[1, tile_y, :]" in source for source in sources)
    casts = [source for source in sources if ".to(torch.bfloat16)" in source]
    assert len(casts) == 2


@pytest.mark.parametrize(
    ("limits", "one"),
    [
        ({}, True),
        ({"max_fusion_unique_io_buffers": 4}, False),
        # Each sum is finished in a kernel of three nodes.
        ({"max_fusion_size": 5}, False),
    ],
)
def test_the_kernel_for_the_casts_keeps_inductors_limits(
    limits: dict[str, int], one: bool
) -> None:
    def fn(x, a, b):
        y = x * x.sum(-1, keepdim=True)
        s, t = y.sum(0), (y * x).sum(0)
        rows = (s + a).bfloat16(), (s * a).bfloat16()
        others = (t + b).bfloat16(), (t * b).bfloat16()
        return y, *rows, *others

    # One kernel for all casts loads two sums and two rows, and stores four results.
    args = cuda_tensor(X, R), cuda_tensor(R), cuda_tensor(R)
    with _all_loops_pay():
        sources = helion_sources(fn, *args, autotune_effort="full", **limits)
    assert any("ws[1, tile_y, :]" in source for source in sources)
    # If there are two, they have the same source.
    (casts,) = (source for source in sources if ".to(torch.bfloat16)" in source)
    assert "out1[" in casts and ("out3[" in casts) is one


def test_other_choices_may_fuse_the_sums_first() -> None:
    # Only HelionChoices makes them wait for the loop.
    args = cuda_tensor(X, R), cuda_tensor(X, R)
    assert _mixed(_two_casts, *args)
    with V.set_choices_handler(InductorChoices()):
        assert not _mixed(_two_casts, *args)


def test_a_kernel_may_split_arrays_of_two_sizes() -> None:
    # Both sums of the image have chunks of 50176 values. PyTorch 2.16 asserts one size.
    def fn(image, x):
        return image.sum((0, 2, 3)), image.sum((1, 2, 3)), *_scaled(x)

    assert _mixed(fn, cuda_tensor(32, 19, 224, 224), cuda_tensor(X, R))


@pytest.mark.parametrize("sums", [1, 2])
def test_a_loop_takes_sums_in_a_memory_pool(sums: int) -> None:
    def fn(x):
        return _scaled(x) if sums == 1 else _two_casts(x, None)

    with mock.patch.object(Scheduler, "_get_node_mempool", lambda self, node: (0, 1)):
        code = helion_output_code(fn, cuda_tensor(X, R), autotune_effort="full")
    assert f"ws[{sums - 1}, tile_y, :]" in code
    # The loop allocates its results there, and the launch behind it those of the sums.
    # Nothing is left of the last kernels of the sums. (PyTorch 2.16 has no such launch,
    # and a kernel for the casts.)
    _, loop, behind = code.split("use_mem_pool(")
    emptied = MIX_ORDER_FINISHES or sums == 1
    assert (behind.splitlines()[1].strip() == "pass") is emptied
    if MIX_ORDER_FINISHES:
        # y, the partials and the sums
        assert loop.count("= empty_strided_cuda(") == 2 + sums


@pytest.mark.parametrize("casts", [False, True])
def test_a_loop_takes_a_sum_from_behind_another_stream(casts: bool) -> None:
    # In the order of the graph, the last kernel of the sum comes behind that of the sine,
    # which runs on another stream. Nothing is left of it, and without a body the module
    # is no Python:
    #     with default_stream:
    #     return (buf1, buf2, buf5, )
    def fn(x):
        y = x * x.sum(-1, keepdim=True)
        total = y.sum(0)
        return y, y.sin(), total.bfloat16() if casts else total

    get = ir.Operation.get_stream_idx

    def stream(op):
        sine = torch.ops.aten.sin.default
        return 7 if any(node.target is sine for node in op.origins) else get(op)

    options = {"autotune_effort": "full", "reorder_for_peak_memory": False}
    with mock.patch.object(ir.Operation, "get_stream_idx", stream):
        code = helion_output_code(fn, cuda_tensor(X, R), **options)
    assert "ws[0, tile_y, :]" in code
    _, other = code.split("with stream1:")
    _, last = other.split("with default_stream:")
    assert ("pass" in last.split("return (")[0].split()) is (
        MIX_ORDER_FINISHES or not casts
    )


def test_a_sum_in_another_memory_pool_stays_apart() -> None:
    def pool(_self, node):
        # That of the split sum
        return (0, 1) if is_split(node) else None

    with mock.patch.object(Scheduler, "_get_node_mempool", pool):
        assert not _mixed(_scaled, cuda_tensor(X, R))


def test_a_sum_that_another_kernel_waits_for_stays_apart() -> None:
    # The row sum of y waits for the sorted array, which waits for the first kernel.
    # With both sums, that kernel would wait for itself:
    #     Cycle detected in memory planning graph
    def fn(x, a):
        y = x * x.sum(-1, True)
        rows = (a + 1).sort().values
        return y, a * y[:, 0], (y * rows[:, None]).sum(0)

    assert not _mixed(fn, cuda_tensor(X, R), cuda_tensor(X))


def test_a_sum_waits_for_what_it_does_not_load() -> None:
    # Passes that bucket collectives order nodes so. In the loop the sum could not wait
    # for the sort, which needs what the loop computes.
    def fn(x):
        y = x * x.sum(-1, True)
        return y, y.sort(-1).values, y.sum(0)

    def sort_first(graph):
        targets = {str(node.target): node for node in graph.nodes}
        (sort,) = (node for name, node in targets.items() if "sort" in name)
        *_, total = (node for node in graph.nodes if "sum" in str(node.target))
        preserve_node_ordering(graph, {total: OrderedSet([sort])})

    x = cuda_tensor(X, R)
    assert _mixed(fn, x)
    assert not _mixed(fn, x, post_grad_custom_post_pass=sort_first)


def test_without_a_search_inductors_plan_stays() -> None:
    for effort in ("none", "full"):
        with mock.patch.object(fusion_plan, "_has_orders", lambda nodes: False):
            own = helion_sources(_scaled, cuda_tensor(X, R), autotune_effort=effort)
        found = helion_sources(_scaled, cuda_tensor(X, R), autotune_effort=effort)
        assert (found == own) is (effort == "none")


def test_sums_without_a_producer_need_no_orders() -> None:
    # One run shows the loop, and in the other it is tried.
    runs = mock.Mock(wraps=fusion_plan._fused)
    with mock.patch.object(fusion_plan, "_fused", runs):
        assert _mixed(lambda x: (x.sum(-1), x.sum(0)), cuda_tensor(ODD, R))
    assert runs.call_count == 2


def test_a_graph_without_such_sums_skips_the_run() -> None:
    def fn(x):
        y = x.relu()
        return y, (y * x).sum(0)

    with mock.patch.object(fusion_plan, "join_sums_over_x") as join:
        helion_sources(fn, cuda_tensor(X, R), autotune_effort="full")
        join.assert_not_called()
    assert not mix_order.sums_over_x([])
