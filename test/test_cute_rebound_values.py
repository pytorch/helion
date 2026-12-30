"""A pass that reads a value in place of an equal one leaves both right where a loop or
a branch assigns the variable of one of them (``merge_equal_values`` and
``keep_rebound_values`` in ``device_ir.py``).  So does the lowering of a range to the
index of a loop (``GraphInterpreter._shares_a_rebound_variable``)."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.device_ir import NodeArgsGraphInfo
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.language import _tracing_ops
from helion.language import matmul_ops

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.fx import Node

    from helion._compiler.device_ir import DeviceIR


def _kernel(fn: Callable) -> helion.Kernel:
    return helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")(fn)


def equal_sums(x: torch.Tensor, flag: int) -> torch.Tensor:
    """``cse_device_ir`` makes one node of the two maxima, and then of ``p`` and ``q``."""
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        v = x[row, :]
        p = v - v.amax(-1, keepdim=True)
        q = v - v.amax(-1, keepdim=True)
        for _i in range(2):
            p = p * 2
            q = q + 1
        out[row, :] = p + q * 3
    return out


def equal_sums_in_one_branch(x: torch.Tensor, flag: int) -> torch.Tensor:
    """The branch assigns both, and nothing behind it reads either old value: only that
    one statement assigns the two keeps them apart."""
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        v = x[row, :]
        p = v - v.amax(-1, keepdim=True)
        q = v - v.amax(-1, keepdim=True)
        if flag > 0:
            p = p * 2
            q = q + 1
        out[row, :] = p + q * 3
    return out


def one_of_equal_sums(x: torch.Tensor, flag: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        v = x[row, :]
        total, kept = v.sum(-1), v.sum(-1)
        if flag > 0:
            total = total * 2
        out[row, :] = (total + kept * 3)[:, None]
    return out


def equal_sum_beside_two_names(x: torch.Tensor, flag: int) -> torch.Tensor:
    """The ``while`` loop reads ``a`` by two names and changes neither, so ``p`` and
    ``a`` are kept apart (``CompilerState.names_share_variables``)."""
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        v = x[row, :]
        a = v.sum(-1)
        b = a.float()
        p = v.sum(-1)
        step = hl.full([], 0, dtype=torch.int32)
        while step < 2:
            p = p + a + b
            step = step + 1
        out[row, :] = p[:, None]
    return out


def casts_of_a_product(x: torch.Tensor, flag: int) -> torch.Tensor:
    """``narrow_exact_products`` makes one 16-bit product of the two casts."""
    out = torch.empty_like(x)
    for row, column in hl.tile([x.size(0), x.size(1)]):
        a, b = x[row, column].half(), x[row, column].half() + 1
        product = a.float() * b.float()
        p, q = product.half(), product.half()
        for _i in range(2):
            p = p + 2
        out[row, column] = p.float() + q.float() * 3
    return out


def product_behind_a_loop(x: torch.Tensor, flag: int) -> torch.Tensor:
    """It multiplies ``a`` and ``b`` in place of their conversions."""
    out = torch.empty_like(x)
    for row, column in hl.tile([x.size(0), x.size(1)]):
        a, b = x[row, column].half(), x[row, column].half() + 1
        wide = a.float()
        for _i in range(2):
            a = a + 1
        p = (wide * b.float()).half()
        out[row, column] = p.float() + (a - b).float() * 3
    return out


def product_behind_a_branch(x: torch.Tensor, flag: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, column in hl.tile([x.size(0), x.size(1)]):
        a, b = x[row, column].half(), x[row, column].half() + 1
        wide = a.float()
        if flag > 0:
            a = a + 1
        p = (wide * b.float()).half()
        out[row, column] = p.float() + (a - b).float() * 3
    return out


def halves_joined_behind_a_loop(x: torch.Tensor, flag: int) -> torch.Tensor:
    """``elide_split_join_roundtrips`` doubles ``y`` in place of its halves."""
    n, size = x.shape
    out = torch.empty_like(x)
    for row in hl.tile(n):
        y = x[row, :] * 1.0
        low, high = hl.split(y.reshape([row, 2, size // 2]).permute(0, 2, 1))
        for _i in range(2):
            y = y + 1
        z = hl.join(low * 2.0, high * 2.0).permute(0, 2, 1).reshape([row, size])
        out[row, :] = z + y * 3
    return out


def index_behind_a_loop(x: torch.Tensor, flag: int) -> torch.Tensor:
    """``narrow_int64_casts`` adds the int32 ``c`` in place of its conversion."""
    n = x.size(0) * x.size(1)
    values = x.view(n)
    out = torch.empty_like(values)
    for i in hl.tile(n):
        c = n - 1 - i.index
        wide = c.to(torch.int64)
        for _i in range(2):
            c = c + 1
        out[i] = values[(i.index * 0.5).to(torch.int64) + wide] + c * 3
    return out.view_as(x)


def low_word_behind_a_loop(x: torch.Tensor, flag: int) -> torch.Tensor:
    """``fuse_u32_multiply`` multiplies ``a`` in place of its halves."""
    out = torch.empty_like(x)
    for row, column in hl.tile([x.size(0), x.size(1)]):
        a = x[row, column].to(torch.int64) + 70000
        b = x[row, column].to(torch.int64) + 90000
        a0, a1 = a & 0xFFFF, (a >> 16) & 0xFFFF
        b0, b1 = b & 0xFFFF, (b >> 16) & 0xFFFF
        t0 = a0 * b0
        t1 = a1 * b0 + (t0 >> 16)
        t2 = a0 * b1 + (t1 & 0xFFFF)
        for _i in range(2):
            a = a + 1
        low = (((t2 & 0xFFFF) << 16) | (t0 & 0xFFFF)) & 0xFFFFFFFF
        out[row, column] = (low % 1000 + a % 1000).to(torch.float32)
    return out


def _low_word(x: torch.Tensor) -> torch.Tensor:
    a = x.long() + 70000
    return (((a * (a + 20000)) % 2**32) % 1000 + (a + 2) % 1000).float()


def _values_at_the_index(x: torch.Tensor) -> torch.Tensor:
    i = torch.arange(x.numel(), device=x.device)
    c = x.numel() - 1 - i
    return (x.flatten()[i // 2 + c] + (c + 2) * 3).view_as(x)


# One axis, and each case is a rewrite or a statement of its own: no settings to pair.
KERNELS: dict[Callable, Callable[[torch.Tensor], torch.Tensor]] = {
    equal_sums: lambda x: (x - x.amax(-1, keepdim=True)) * 7 + 6,
    equal_sums_in_one_branch: lambda x: (x - x.amax(-1, keepdim=True)) * 5 + 3,
    one_of_equal_sums: lambda x: (x.sum(-1, keepdim=True) * 5).expand_as(x),
    equal_sum_beside_two_names: lambda x: (x.sum(-1, keepdim=True) * 5).expand_as(x),
    casts_of_a_product: lambda x: x * (x + 1) * 4 + 4,
    product_behind_a_loop: lambda x: x * (x + 1) + 3,
    product_behind_a_branch: lambda x: x * (x + 1),
    halves_joined_behind_a_loop: lambda x: x * 5 + 6,
    index_behind_a_loop: _values_at_the_index,
    low_word_behind_a_loop: _low_word,
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fn", KERNELS, ids=lambda fn: fn.__name__)
def test_a_value_outlives_what_a_loop_or_a_branch_makes_of_an_equal_one(
    fn: Callable,
) -> None:
    x = torch.arange(8 * 32, dtype=torch.float32, device=DEVICE).view(8, 32) % 23
    torch.testing.assert_close(_kernel(fn)(x, 1), KERNELS[fn](x), rtol=0, atol=0)


def range_changed_by_a_loop(x: torch.Tensor, flag: int) -> torch.Tensor:
    """In the loop over a row's chunks a range of its columns is the loop's index, which
    the load behind the inner loop reads."""
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        a = x[row, :]
        columns = hl.arange(a.size(1))
        for _i in range(3):
            columns = columns + 1
        out[row, :] = (columns + x[row, :]).sum(-1)[:, None]
    return out


def range_changed_by_a_branch(x: torch.Tensor, flag: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        a = x[row, :]
        columns = hl.arange(a.size(1))
        if flag > 0:
            columns = columns + 3
        out[row, :] = columns + x[row, :]
    return out


def view_of_a_range_updated_in_a_loop(x: torch.Tensor, flag: int) -> torch.Tensor:
    """The view has the variable of the range, which the update has to reach."""
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        a = x[row, :]
        columns = hl.arange(a.size(1))
        view = columns.detach()
        for _i in range(3):
            view += 1
        out[row, :] = (columns + x[row, :]).sum(-1)[:, None]
    return out


def view_from_a_branch_updated_in_a_loop(x: torch.Tensor, flag: int) -> torch.Tensor:
    """The config decides the branch, so only one arm is generated.  The range and its view
    leave it with one variable."""
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        a = x[row, :]
        size = a.size(1)
        if row.block_size == 1:
            columns = hl.arange(size)
            view = columns.detach()
        else:
            columns = hl.arange(size) + 1
            view = columns.detach()
        for _i in range(3):
            view += 1
        out[row, :] = (columns + x[row, :]).sum(-1)[:, None]
    return out


def unchanged_range(x: torch.Tensor, flag: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        a = x[row, :]
        columns = hl.arange(a.size(1))
        for _i in range(3):
            a = a + 1
        out[row, :] = (columns + a + x[row, :]).sum(-1)[:, None]
    return out


def _columns(x: torch.Tensor) -> torch.Tensor:
    return torch.arange(x.size(1), device=x.device) + x


RANGES: dict[Callable, Callable[[torch.Tensor], torch.Tensor]] = {
    range_changed_by_a_loop: lambda x: (_columns(x) + 3).sum(-1, True).expand_as(x),
    range_changed_by_a_branch: lambda x: _columns(x) + 3,
    view_of_a_range_updated_in_a_loop: (
        lambda x: (_columns(x) + 3).sum(-1, True).expand_as(x)
    ),
    view_from_a_branch_updated_in_a_loop: (
        lambda x: (_columns(x) + 3).sum(-1, True).expand_as(x)
    ),
    unchanged_range: lambda x: (_columns(x) + x + 3).sum(-1, True).expand_as(x),
}
ROLLED = helion.Config(block_sizes=[1], reduction_loops=[16])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fn", RANGES, ids=lambda fn: fn.__name__)
def test_a_changed_range_leaves_the_loads_of_its_row_in_place(fn: Callable) -> None:
    x = torch.arange(8 * 65, dtype=torch.float32, device=DEVICE).view(8, 65) % 11
    result = _kernel(fn).bind((x, 1)).compile_config(ROLLED)(x, 1)
    torch.testing.assert_close(result, RANGES[fn](x), rtol=0, atol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("fn", RANGES, ids=lambda fn: fn.__name__)
def test_only_the_loop_over_the_chunks_assigns_its_index(fn: Callable) -> None:
    code = cpu_bind(_kernel(fn), (torch.empty(8, 65), 1)).to_code(ROLLED)
    assigned = [
        (ast.unparse(node.targets[0]), ast.unparse(node.value))
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Assign)
    ]
    (index,) = {value for name, value in assigned if name == "rindex_1"}
    assert index.startswith("roffset_1 + ")
    # A range that nothing assigns needs no variable of its own.
    assert any(value == "rindex_1" for _, value in assigned) == (
        fn is not unchanged_range
    )


def _int8_sums(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``multiply_int8_in_bf16`` gives all three conversions one fp32 sum."""
    m, k = a.shape
    n = b.size(1)
    out = torch.empty([m, n], device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        total = hl.zeros([tile_m, tile_n], dtype=torch.int32)
        for tile_k in hl.tile(k):
            total = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=total)
        p, q = total.to(torch.float32), total.to(torch.float32)
        for _i in range(2):
            p = p * 2
            q = q + 1
        out[tile_m, tile_n] = p + q * 3 + total.to(torch.bfloat16).to(torch.float32)
    return out


def _calls(device_ir: DeviceIR, target: Callable) -> list[Node]:
    return [
        node
        for info in device_ir.graphs
        for node in info.graph.nodes
        if node.target is target
    ]


@pytest.mark.cpu_only
def test_the_conversions_of_an_int8_sum_start_a_loop_apart() -> None:
    # The BF16 tensor cores that multiply int8 exactly are those of sm_100 and sm_103.
    a = torch.zeros(64, 128, dtype=torch.int8)
    b = torch.zeros(128, 32, dtype=torch.int8)
    device_ir = cpu_bind(_kernel(_int8_sums), (a, b)).host_function.device_ir
    (product,) = _calls(device_ir, matmul_ops.dot)
    assert product.args[0].meta["val"].dtype == torch.bfloat16
    (loop,) = [
        node
        for node in _calls(device_ir, _tracing_ops._for_loop)
        if node.args[2] == [2]
    ]
    # Both start from the one fp32 sum, which is read behind the loop: each from a copy,
    # which nothing but its merge reads there.
    (total,) = [node for node in _calls(device_ir, _tracing_ops._phi) if node < loop]
    assert total.meta["val"].dtype == torch.float32
    p, q = loop.args[3]
    assert p is not q
    for start in (p, q):
        assert start.target is torch.ops.aten.clone.default and start.args == (total,)
        assert {user.target for user in start.users if user > loop} == {
            _tracing_ops._phi
        }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_conversions_of_an_int8_sum_keep_their_values() -> None:
    a = torch.randint(-8, 8, (64, 128), dtype=torch.int8, device=DEVICE)
    b = torch.randint(-8, 8, (128, 32), dtype=torch.int8, device=DEVICE)
    total = (a.double() @ b.double()).float()
    expected = total * 7 + 6 + total.to(torch.bfloat16).float()
    torch.testing.assert_close(_kernel(_int8_sums)(a, b), expected, rtol=0, atol=0)


def _equal_work_behind_a_branch(x: torch.Tensor, flag: int) -> torch.Tensor:
    out = torch.empty([x.size(0)], device=x.device)
    for row in hl.tile(x.size(0)):
        v = x[row, :]
        top = v.amax(-1, keepdim=True)
        total = (v - top).exp().sum(-1)
        if flag > 0:
            top = top + 1
        again = (v - v.amax(-1, keepdim=True)).exp().sum(-1)
        out[row] = total + again + top.sum(-1)
    return out


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fn", "count"),
    [(equal_sums, 1), (one_of_equal_sums, 1), (_equal_work_behind_a_branch, 3)],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_equal_sums_stay_one_sum(fn: Callable, count: int) -> None:
    # A copy of the value, not a second sweep over the row. ``again`` reads the copy of
    # the maximum and is ``total`` all the same.
    device_ir = cpu_bind(_kernel(fn), (torch.zeros(8, 1000), 1)).host_function.device_ir
    (root,) = [device_ir.graphs[index].graph for index in device_ir.root_ids]
    reductions = (torch.ops.aten.amax.default, torch.ops.aten.sum.dim_IntList)
    assert sum(node.target in reductions for node in root.nodes) == count


def _equal_sums_of_a_changed_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], device=x.device)
    for row in hl.tile(x.size(0)):
        v = hl.atomic_add(x, [row, slice(None)], 1.0)
        p = v.sum(-1)
        top = v.amax(-1)
        q = v.sum(-1)
        for _i in range(2):
            p = p + 1
        out[row] = p + q + top
    return out


@pytest.mark.cpu_only
def test_a_copy_of_a_sum_leaves_the_sweep_whole() -> None:
    # Ahead of ``top`` the copy of ``p`` would end the sweep over the row. A second one
    # would need the atomic again, so no config could roll the sums.
    bound = cpu_bind(_kernel(_equal_sums_of_a_changed_row), (torch.zeros(8, 256),))
    (loop,) = bound.config_spec.reduction_loops
    assert loop.persistent_reason is None


@pytest.mark.cpu_only
def test_a_loop_takes_the_narrowed_product() -> None:
    args = (torch.zeros(8, 32), 1)
    device_ir = cpu_bind(_kernel(casts_of_a_product), args).host_function.device_ir
    (loop,) = _calls(device_ir, _tracing_ops._for_loop)
    (product,) = [
        node
        for node in _calls(device_ir, torch.ops.aten.mul.Tensor)
        if node.meta["val"].dtype == torch.float16
    ]
    # The analyses follow the arguments of the loop's body to what its call takes.
    body = device_ir.graphs[loop.args[0]]
    assert isinstance(body, NodeArgsGraphInfo)
    assert body.node_args == loop.args[3] == [product]


def _two_names_of_one_tensor(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], device=x.device)
    for tile in hl.tile(x.size(0)):
        a = x[tile, 0]
        b = a.float()
        step = hl.full([], 0, dtype=torch.int32)
        while step < 3:
            b = b + a
            step = step + 1
        out[tile] = 7 * b - 4 * a
    return out


def _two_names_of_one_of_equal_sums(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], device=x.device)
    for row in hl.tile(x.size(0)):
        v = x[row, :]
        a = v.sum(-1)
        b = a.float()
        kept = v.sum(-1)
        step = hl.full([], 0, dtype=torch.int32)
        while step < 3:
            b = b + a
            step = step + 1
        out[row] = 7 * b - 4 * kept
    return out


def _two_names_behind_a_loop_over_an_equal_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], device=x.device)
    for row in hl.tile(x.size(0)):
        v = x[row, :]
        a = v.sum(-1)
        b = a.float()
        half = v.sum(-1)
        for _i in range(1):
            half = half * 0.5
        out[0, row] = half
        step = hl.full([], 0, dtype=torch.int32)
        while step < 3:
            b = b + a
            step = step + 1
        out[1, row] = b * 6
    return out[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "fn",
    [
        _two_names_of_one_tensor,
        _two_names_of_one_of_equal_sums,
        _two_names_behind_a_loop_over_an_equal_sum,
    ],
    ids=lambda fn: fn.__name__,
)
def test_a_while_loop_that_reads_a_tensor_by_two_names_stays_as_it_is(
    fn: Callable,
) -> None:
    # The ``while`` loop adds ``b`` to itself (KNOWN_GAPS.md,
    # second-holder-reads-the-rebound-value), and ``a``, ``kept`` and ``half`` have the
    # variable of ``b`` as well. In these kernels the errors cancel, so none of them may
    # be repaired alone.
    x = torch.zeros(8, 12, device=DEVICE)
    x[:, 0] = torch.arange(8)
    torch.testing.assert_close(_kernel(fn)(x), x[:, 0] * 24, rtol=0, atol=0)
