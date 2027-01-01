"""Compare computed-fragment reductions and reshaped dots with eager PyTorch."""

from __future__ import annotations

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_fragment_simulator import simulate_independent_fragment
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _config(bound: helion.kernel.BoundKernel) -> helion.Config:
    """The default config on one thread axis, with staged values.  (A product over pairs
    asks for four axes in the default one, and a program has three.  The simulator has no
    warps, which a layout in registers reduces over.)"""
    spec = bound.config_spec
    config = {
        **spec.default_config().config,
        "num_threads": [1] * len(spec.num_threads),
    }
    if "cute_fragment_register_lanes" in config:
        config["cute_fragment_register_lanes"] = 0
    return spec.normalized_config(helion.Config.from_dict(config))


def _render(kernel: helion.Kernel, *args: object) -> str:
    with cpu_target():
        bound = cpu_bind(kernel, args)
        return bound.to_code(_config(bound))


def _random(rows: int, columns: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(41 * rows + 7 * columns)
    return torch.randint(-7, 9, (3, rows, columns), generator=generator).float()


# The simulator checks the emitted coordinates. CUDA also checks the SDK's
# lowering of the predicates and the synchronization between stages.
_SIMULATOR_AND_CUDA = pytest.mark.parametrize(
    "native", [False, pytest.param(True, marks=pytest.mark.cuda, id="cuda")]
)


@skipIfNotCUDA()
def _launch(kernel: helion.Kernel, *args: object) -> tuple[torch.Tensor, ...]:
    args = tuple(v.to(DEVICE) if isinstance(v, torch.Tensor) else v for v in args)
    bound = kernel._bind_isolated(args)
    result = bound.compile_config(_config(bound))(*args)
    return tuple(t.cpu() for t in (result if isinstance(result, tuple) else (result,)))


def _check(
    kernel: helion.Kernel,
    inputs: dict[str, torch.Tensor],
    expected: torch.Tensor | dict[str, torch.Tensor],
    *constants: object,
    blocks: int = 3,
    native: bool = False,
    exact: bool = True,
) -> str:
    """Compare the same small inputs on the simulator and selected CUDA cases."""
    reference = {"out": expected} if isinstance(expected, torch.Tensor) else expected
    args = (*inputs.values(), *constants)
    if native:
        outputs = dict(zip(reference, _launch(kernel, *args), strict=True))
        code = ""
    else:
        outputs = {name: torch.empty_like(t) for name, t in reference.items()}
        code = _render(kernel, *args)
        simulate_independent_fragment(code, inputs, outputs, blocks)
    tol = 0 if exact else None
    torch.testing.assert_close(outputs, reference, rtol=tol, atol=tol)
    return code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reduce_product(
    x: torch.Tensor, y: torch.Tensor, kind: hl.constexpr
) -> torch.Tensor:
    batch, rows, inner = x.shape
    outputs = 2 if kind == "captured_groups" else 1
    out = torch.empty([batch, outputs], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        r, k, c = hl.arange(rows), hl.arange(inner), hl.arange(y.size(2))
        product = hl.dot(x[i, r, k], y[i, k, c])
        if kind == "min":
            out[i, 0] = product.amin(-1).sum(-1)
        elif kind == "sum":
            out[i, :] = product.sum(-1, keepdim=True).amax(0)
        elif kind == "mean":
            out[i, :] = product.mean(-1, keepdim=True).amax(0)
        elif kind == "all":
            out[i, 0] = product.amin(-1).mean()
        elif kind == "unit":
            out[i, 0] = product.mean(-1).amax(0)
        elif kind == "groups":
            grouped = product.reshape(product.size(0), 2, -1)
            out[i, 0] = grouped.amin(0).sum(-1).amax(0)
        elif kind == "captured_groups":
            for j in hl.grid(2):
                grouped = (product + j).reshape(rows, 2, -1)
                out[i, j] = grouped.amin(0).sum(-1).amax(0)
        else:
            out[i, 0] = product.var(-1).amin(0)
    return out


# A padding row's zero beats every real sum or mean of the negative products.
# Vary the divisor independently of the row padding, including a size-one
# reduction that Inductor can lower as a pointwise operation.
_STATISTICS = [
    ("min", 3),
    ("sum", 3),
    ("mean", 8),
    ("mean", 6),
    ("all", 8),
    ("unit", 1),
    ("var", 6),
    ("groups", 6),
]


@_SIMULATOR_AND_CUDA
@pytest.mark.parametrize("kind,columns", _STATISTICS)
def test_reduce_product_rows(kind: str, columns: int, native: bool) -> None:
    x = -(_random(11, 16).abs() + 1)
    y = _random(16, columns).abs() + 1
    product = x @ y
    if kind == "min":
        expected = product.amin(-1).sum(-1, keepdim=True)
    elif kind == "sum":
        expected = product.sum(-1).amax(-1, keepdim=True)
    elif kind == "var":
        expected = product.var(-1).amin(-1, keepdim=True)
    elif kind == "all":
        expected = product.amin(-1).mean(-1, keepdim=True)
    elif kind == "groups":
        groups = product.reshape(3, 11, 2, -1)
        expected = groups.amin(1).sum(-1).amax(-1, keepdim=True)
    else:
        expected = product.mean(-1).amax(-1, keepdim=True)
    _check(
        _reduce_product, {"x": x, "y": y}, expected, kind, native=native, exact=False
    )


@_SIMULATOR_AND_CUDA
@pytest.mark.parametrize("rows,columns", [(8, 6), (6, 8)])
def test_grouped_dot_with_one_padded_axis(
    rows: int, columns: int, native: bool
) -> None:
    # Both products occupy 8 by 8 lanes. Only the first has groups of three.
    x, y = torch.ones(3, rows, 16), torch.ones(3, 16, columns)
    expected = torch.full((3, 1), 16.0 * (columns // 2))
    _check(_reduce_product, {"x": x, "y": y}, expected, "groups", native=native)


@_SIMULATOR_AND_CUDA
def test_grouped_dot_captured_by_loop(native: bool) -> None:
    x, y = torch.ones(3, 8, 16), torch.ones(3, 16, 6)
    expected = torch.tensor([[48.0, 51.0]]).expand(3, 2)
    _check(
        _reduce_product, {"x": x, "y": y}, expected, "captured_groups", native=native
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reshape_producer(x: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
    out = x.new_empty((x.size(0), 1))
    for i in hl.grid(x.size(0)):
        r, c = hl.arange(6), hl.arange(8)
        if kind == "mean":
            v = x[i, r, c, hl.arange(3)].mean(-1)
        elif kind == "prod":
            v = x[i, r, c, hl.arange(3)].prod(-1)
        elif kind == "select":
            v = torch.select(x[i, r, c, hl.arange(4)], 2, 0)
        elif kind == "slice":
            v = x[i, r, c, hl.arange(4)].narrow(2, 0, 1)
        elif kind == "expand":
            v = x[i, r, 0, 0][:, None].expand(-1, 8)
        elif kind == "fmin":
            two = torch.tensor(2.0, dtype=x.dtype, device=x.device)
            v = torch.fmin(x[i, r, c, 0], two)
        elif kind == "atomic":
            local = hl.full([64], 1, dtype=torch.int32)
            v = hl.atomic_add(local, [x[i, r, c, 0].int()], 1)
        else:
            v = x[i, r, c, 0]
            for _ in hl.grid(2):
                v = -v
        out[i, 0] = v.reshape(2, -1).float().amin(0).sum(-1)
    return out


@pytest.mark.parametrize(
    "kind",
    [
        "mean",
        "prod",
        "select",
        "slice",
        "expand",
        "fmin",
        "carry",
        pytest.param("atomic", marks=pytest.mark.cuda),
    ],
)
def test_full_axis_before_reshape(kind: str) -> None:
    # Each producer gives 48 ones. Splitting at the physical midpoint
    # would leave 32 minima instead of 24. Use distinct atomic indices
    # so that every thread sees the initial value of its counter.
    x = torch.ones(3, 6, 8, 4, dtype=torch.float16 if kind == "fmin" else torch.float32)
    if kind == "atomic":
        x[..., 0] = torch.arange(48).reshape(6, 8)
    expected = x.new_full((3, 1), 24)
    _check(_reshape_producer, {"x": x}, expected, kind, native=kind == "atomic")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _range_variance(x: torch.Tensor) -> torch.Tensor:
    batch, rows, columns = x.shape
    out = torch.empty([batch, rows], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        v = x[i, hl.arange(rows), hl.arange(columns)]
        out[i, hl.arange(rows)] = hl.cumsum(v.var(-1), dim=0)
    return out


def test_variance_already_uses_the_range_length() -> None:
    # The mean already divides by 7. This happens to equal the divisor
    # that a variance with correction=1 would use for all eight lanes.
    x = torch.ones(3, 4, 7)
    _check(_range_variance, {"x": x}, x.var(-1).cumsum(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeated_range_variance(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 3], device=x.device, dtype=x.dtype)
    for i in hl.grid(x.size(0)):
        rows = hl.arange(3).unsqueeze(1) * 10
        values = (rows + hl.arange(3)).float()
        out[i, hl.arange(3)] = hl.cumsum(values.var(-1), 0)
    return out


def test_repeated_range_variance() -> None:
    x = _random(3, 3)
    # Both ranges have three elements. Each row has variance one.
    _check(_repeated_range_variance, {"x": x}, torch.tensor([[1.0, 2.0, 3.0]] * 3))
    _check(_range_variance, {"x": x}, x.var(-1).cumsum(-1), exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gram_of_pairs(x: torch.Tensor, with_sum: hl.constexpr):
    batch, rows, inner = x.shape
    gram = torch.empty([batch, 2, 2], dtype=x.dtype, device=x.device)
    total = torch.empty([batch, 2], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        if with_sum:
            value = x[i, hl.arange(rows), hl.arange(inner)] - 1.0
            pairs = value.reshape(-1, 2)
        else:
            value = hl.full([rows, inner], -1.0) + x[i, :, :]
            pairs = value.reshape(value.size(0) * (inner // 2), 2)
        gram[i, :, :] = hl.dot(pairs.T, pairs)
        if with_sum:
            # This registers a block the length of K after the dot was traced.
            total[i, :] = pairs.sum(0)
    if with_sum:
        return gram, total
    return gram


@_SIMULATOR_AND_CUDA
@pytest.mark.parametrize("with_sum", [False, True])
def test_gram_of_pairs(with_sum: bool, native: bool) -> None:
    x = _random(11, 16)
    pairs = (x - 1).reshape(3, -1, 2)
    expected = {"gram": pairs.mT @ pairs}
    if with_sum:
        expected["total"] = pairs.sum(1)
    _check(_gram_of_pairs, {"x": x}, expected, with_sum, native=native)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cross_pairs(
    x: torch.Tensor, width: hl.constexpr, layout: hl.constexpr
) -> torch.Tensor:
    def _views(v, width):
        shape = (v.numel() // width, width)
        return v.reshape(shape).T, v.T.reshape(shape)

    batch, rows, columns = x.shape
    out = torch.empty([batch, width, width], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        v = x[i, hl.arange(rows), hl.arange(columns)]
        a = v * 0 + 1 if layout in ("constant", "constant_count") else v
        if layout in ("helper", "helper_sum"):
            lhs, rhs = _views(v, width)
            product = hl.dot(lhs, rhs)
            if layout == "helper":
                out[i, :, :] = product
            else:
                out[i, :, :] = product.sum(-1)[:, None]
        elif layout == "tuple":
            shape = (v.numel() // width, width)
            out[i, :, :] = hl.dot((v * 0 + 1).reshape(shape).T, v.T.reshape(shape))
        elif layout == "split":
            out[i, :, :] = hl.dot(a.reshape(width, -1), v.T.reshape(width, -1).T)
        elif layout == "constant_count":
            # Both arguments are device locals, but only count includes padding.
            group = 2 * 2
            count = v.numel() // group
            out[i, :, :] = hl.dot(a.reshape(count, group).T, v.T.reshape(count, group))
        elif layout == "count":
            count = v.numel() // width
            out[i, :, :] = hl.dot(a.reshape(count, width).T, v.T.reshape(count, width))
        else:
            out[i, :, :] = hl.dot(a.reshape(-1, width).T, v.T.reshape(-1, width))
    return out


# These are distinct shape requests. Compare leading and trailing inferred
# dimensions, implicit and explicit counts, and the coincident lane sizes.
@pytest.mark.parametrize(
    "rows,columns,width,layout",
    [
        (4, 6, 2, "constant"),  # 12 pairs, only 9 shared physical positions
        (5, 6, 2, "pairs"),  # pairs straddle a transposed row boundary
        (6, 5, 2, "count"),  # explicit count computed from numel()
        (6, 4, 2, "split"),
        (6, 8, 4, "pairs"),  # two possible inferred extents after clone
        (8, 6, 4, "split"),
        (3, 8, 4, "split"),  # literal width equals the padded row count
        (8, 6, 4, "constant_count"),
        (8, 6, 4, "count"),
        (8, 6, 4, "tuple"),
        (8, 6, 4, "helper"),  # a typed local function
        (8, 6, 4, "helper_sum"),  # the same view before a reduction
    ],
)
def test_pairs_in_different_layouts(
    rows: int, columns: int, width: int, layout: str
) -> None:
    x = (
        torch.ones(3, rows, columns)
        if layout in ("constant", "constant_count")
        else _random(rows, columns)
    )
    if layout == "split":
        expected = x.reshape(3, width, -1) @ x.mT.reshape(3, width, -1).mT
    else:
        left = torch.ones_like(x) if layout == "tuple" else x
        expected = left.reshape(3, -1, width).mT @ x.mT.reshape(3, -1, width)
        if layout == "helper_sum":
            expected = expected.sum(-1, keepdim=True).expand(3, width, width)
    _check(_cross_pairs, {"x": x}, expected, width, layout)


@pytest.mark.cuda
@pytest.mark.parametrize("layout", ["count", "helper"])
def test_cuda_explicit_pair_count(layout: str) -> None:
    x = _random(8, 6)
    expected = x.reshape(3, -1, 4).mT @ x.mT.reshape(3, -1, 4)
    _check(_cross_pairs, {"x": x}, expected, 4, layout, native=True)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_width(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((x.size(0), 4))
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6)]
        w = v.reshape(-1, v.size(-1) // 2, 2)
        out[i, hl.arange(4)] = w.sum(-1).sum(-1)
    return out


def test_inferred_rows_with_a_split_padded_width() -> None:
    x = torch.arange(1.0, 5.0).view(1, 4, 1).expand(3, 4, 6).contiguous()
    _check(_split_width, {"x": x}, x.sum(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _indexed_width(
    x: torch.Tensor, y: torch.Tensor, ids: torch.Tensor, kind: hl.constexpr
) -> torch.Tensor:
    batch, rows, columns = x.shape
    width = y.size(-1)
    out = x.new_empty((batch, width))
    for i in hl.grid(batch):
        v = x[i, hl.arange(rows), hl.arange(columns)]
        if kind == "gather":
            w = v.reshape(-1, y[i, ids[hl.arange(6)]].size(0))
        elif kind == "range":
            w = v.reshape(-1, y[hl.arange(8)].size(0))
        elif kind == "other":
            other = y[i, hl.arange(4), hl.arange(width)]
            w = v.reshape(-1, other.size(-1))
        elif kind == "shape":
            w = v.reshape(-1, v.shape[0])
        elif kind == "host":
            w = v.reshape(-1, y.size(0))
        else:
            w = v.reshape(-1, v.size(0))
        out[i, hl.arange(width)] = hl.cumsum(w.sum(0), dim=0)
    return out


@pytest.mark.parametrize(
    "kind,width",
    [
        ("gather", 6),
        ("range", 8),
        ("other", 6),
        ("other", 8),
        ("shape", 8),
        ("size", 8),
        ("host", 8),
    ],
)
def test_indexed_width_before_reduction(kind: str, width: int) -> None:
    # Both widths trace to eight. The reduction hides the view from the store.
    x = _random(4 if kind == "gather" else 8, 6)
    y = _random(4, width) if kind == "other" else torch.ones(width)
    if kind == "gather":
        y = torch.ones(3, width)
    inputs = {"x": x, "y": y, "ids": torch.arange(6)}
    _check(_indexed_width, inputs, x.reshape(3, -1, width).sum(1).cumsum(-1), kind)


def _helper_with_padding(v: torch.Tensor, width: int) -> torch.Tensor:
    shape = (v.numel() // width, width)
    return hl.dot((v * 0 + 1).reshape(shape).T, v.T.reshape(shape))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _opaque_dot(
    x: torch.Tensor, bias: torch.Tensor, reduce: hl.constexpr
) -> torch.Tensor:
    out = x.new_empty((x.size(0), 4) if reduce else (x.size(0), 2, 2))
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(x.size(1)), hl.arange(x.size(2))]
        if reduce:
            out[i, :] = _helper_with_padding(v, 4).sum(-1)
        else:
            out[i, :, :] = _helper_with_padding(v, 2) + bias[i, :, :]
    return out


def test_opaque_helper_dot() -> None:
    # K has holes in different places. The left side is constant even
    # in its holes, so masking it independently loses real products.
    x, bias = _random(6, 10), _random(2, 2)
    expected = torch.ones_like(x).reshape(3, -1, 2).mT @ x.mT.reshape(3, -1, 2)
    _check(_opaque_dot, {"x": x, "bias": bias}, expected + bias, False)


def test_opaque_helper_dot_before_reduction() -> None:
    # The dot's physical K holes cannot be projected by its consumer.
    # Keep the existing diagnostic instead of producing a partial sum.
    with pytest.raises(exc.InvalidConfig, match="mixed fragment ownership"):
        _render(_opaque_dot, torch.ones(3, 6, 6), _random(2, 2), True)


def _rows(v: torch.Tensor, width: int) -> torch.Tensor:
    return v.reshape(-1, width)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _conditional_pairs(
    x: torch.Tensor, flags: torch.Tensor, shift: torch.Tensor, kind: hl.constexpr
) -> torch.Tensor:
    out = x.new_empty((x.size(0), 2, 2))
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(x.size(1)), hl.arange(x.size(2))]
        if flags[i]:
            z = v * 2
        else:
            z = v * 3
        if kind == "broadcast":
            # The shift supplies a row bound but no column bound.
            a = (z + shift[i, hl.arange(6)][:, None]).reshape(-1, 2)
        elif kind == "helper":
            a = _rows(z, 2)
        else:
            a = z.reshape(-1, 2)
        out[i, :, :] = hl.dot(a.T, (v * 0 + 1).T.reshape(-1, 2))
    return out


@_SIMULATOR_AND_CUDA
@pytest.mark.parametrize("kind", ["direct", "helper", "broadcast"])
def test_missing_domain_after_a_conditional(kind: str, native: bool) -> None:
    x = torch.ones(3, 6, 10) if kind == "broadcast" else torch.ones(3, 4, 6)
    flags = torch.tensor([True, False, True])
    z = x * torch.where(flags, 2, 3)[:, None, None]
    expected = z.reshape(3, -1, 2).mT @ x.mT.reshape(3, -1, 2)
    inputs = {"x": x, "flags": flags, "shift": torch.zeros(3, 6)}
    _check(_conditional_pairs, inputs, expected, kind, native=native)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shared_mask(
    x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, first: hl.constexpr
):
    dot = x.new_empty((x.size(0), 2, 2))
    total = x.new_empty((x.size(0), 2))
    carried = x.new_empty((x.size(0), 2))
    for i in hl.grid(x.size(0)):
        # The full slice registers a block of 16 before the dot, so the
        # dot and the standalone sum can share the same zero mask.
        s = t[i, :].sum()
        v = x[i, hl.arange(4), hl.arange(6)]
        a = _rows(v + 1, 2)
        acc = y[i, hl.arange(12), hl.arange(2), hl.arange(4)].sum(-1)
        b = acc + 1
        if first:
            total[i, hl.arange(2)] = b.sum(0)
        dot[i, hl.arange(2), hl.arange(2)] = hl.dot(a.T, b) + s
        if not first:
            total[i, hl.arange(2)] = b.sum(0)
        for _ in hl.grid(2):
            acc = acc + _rows(v, 2)
        carried[i, hl.arange(2)] = acc.sum(0)
    return dot, total, carried


@_SIMULATOR_AND_CUDA
@pytest.mark.parametrize("first", [False, True])
def test_mask_shared_by_physical_and_logical_readers(first: bool, native: bool) -> None:
    x, y, t = _random(4, 6), torch.zeros(3, 12, 2, 4), torch.zeros(3, 16)
    a, b = x.reshape(3, -1, 2), y.sum(-1) + 1
    expected = {"dot": (a + 1).mT @ b, "total": b.sum(1), "carried": (a * 2).sum(1)}
    _check(_shared_mask, {"x": x, "y": y, "t": t}, expected, first, native=native)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mixed_views(x: torch.Tensor):
    gram = x.new_empty((x.size(0), 2, 2, 2))
    sums = x.new_empty((x.size(0), 4))
    wide = x.new_empty((x.size(0), 2, 8))
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6)]
        pairs = _rows(v, 2)
        rows = v.reshape(-1, 8)
        for t in hl.tile(4, block_size=2):
            # Only the other operand of the dot needs the physical layout.
            gram[i, t.id, :, :] = hl.dot(v.reshape(-1, 2).T, pairs)
            wide[i, t.id, :] = rows.sum(0)
        w = _rows(v.reshape(-1), v.size(-1))
        sums[i, hl.arange(4)] = hl.cumsum(w.sum(-1), dim=0)
    return gram, sums, wide


def test_views_joining_or_feeding_an_opaque_view() -> None:
    x = _random(4, 6)
    pairs = x.reshape(3, -1, 2)
    expected = {
        "gram": (pairs.mT @ pairs)[:, None].expand(3, 2, 2, 2),
        "sums": x.sum(-1).cumsum(-1),
        "wide": x.reshape(3, -1, 8).sum(1, keepdim=True).expand(3, 2, 8),
    }
    _check(_mixed_views, {"x": x}, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shared_sum(x: torch.Tensor, y: torch.Tensor):
    gram = x.new_empty((x.size(0), 2))
    total = x.new_empty((x.size(0), 1))
    pairs = x.new_empty((x.size(0), 2))
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6), hl.arange(3)].sum(-1)
        w = _rows(v, 2)
        gram[i, hl.arange(2)] = hl.dot(w.T, w).sum(-1)
        # The extra row predicate must not cross into the physical add.
        b = y[i, hl.arange(12), hl.arange(2), hl.arange(4)].sum(-1)
        pairs[i, hl.arange(2)] = (w + b).sum(0)
        total[i, 0] = v.mean(-1).sum(0)
    return gram, total, pairs


def test_opaque_view_does_not_change_a_sibling_reduction() -> None:
    x = _random(4, 18).reshape(3, 4, 6, 3)
    y = torch.zeros(3, 12, 2, 4)
    v = x.sum(-1)
    w = v.reshape(3, -1, 2)
    expected = {
        "gram": (w.mT @ w).sum(-1),
        "pairs": w.sum(1),
        "total": v.mean(-1).sum(-1, keepdim=True),
    }
    _check(_shared_sum, {"x": x, "y": y}, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reshape_rows(x: torch.Tensor, literal: hl.constexpr, three: hl.constexpr):
    batch = x.size(0)
    rows = 8 if three else 4
    r, c = (rows * 6 // 8, 8) if literal else (rows, 6)
    out = torch.empty([batch, r, c], device=x.device, dtype=x.dtype)
    for i in hl.grid(batch):
        if three:
            v = x[i, hl.arange(2), hl.arange(4), hl.arange(6)]
        else:
            v = x[i, hl.arange(4), hl.arange(6)]
        if literal:
            w = v.reshape(-1, 8)
        else:
            w = v.reshape(-1, v.size(-1))
        # Keep the same fragment lowering even for the 2D identity view.
        out[i, hl.arange(r), hl.arange(c)] = hl.cumsum(w * 2, dim=0)
    return out


@pytest.mark.parametrize("literal", [False, True])
@pytest.mark.parametrize("three", [False, True])
def test_literal_and_copied_widths_trace_to_the_same_size(
    literal: bool, three: bool
) -> None:
    x = _random(8, 6).reshape(3, 2, 4, 6) if three else _random(4, 6)
    expected = (x.reshape(3, -1, 8 if literal else 6) * 2).cumsum(1)
    _check(_reshape_rows, {"x": x}, expected, literal, three)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _wide_rows(x: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
    out = torch.empty([x.size(0), 3], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6)]
        w = torch.reshape(input=v, shape=(-1, 8))
        if kind == "sum":
            rows = w.sum(-1)
        elif kind == "mean":
            rows = w.mean(-1)
        elif kind == "var":
            rows = w.var(-1)
        elif kind == "population":
            rows = w.var(-1, correction=0)
        elif kind == "var_mean":
            spread, middle = torch.var_mean(w, dim=-1)
            rows = spread + 2 * middle
        elif kind == "std_mean":
            spread, middle = torch.std_mean(w, dim=-1)
            rows = spread + 2 * middle
        else:
            rows = hl.cumsum(w - 1, dim=0, reverse=True).amax(-1)
        out[i, hl.arange(3)] = hl.cumsum(rows, dim=0)
    return out


@pytest.mark.parametrize(
    "kind", ["sum", "mean", "var", "population", "var_mean", "std_mean", "reverse"]
)
def test_rows_that_the_reshape_fills(kind: str) -> None:
    """Rows of six, reshaped to three rows of eight in four lanes.

    Six is the length of the range that both axes of the trace still show, so a mean
    divided by it. A reverse scan began on the fourth lane, which holds padding.
    ``var_mean`` and ``std_mean`` had no lowering in a kernel of this form.
    """
    x = _random(4, 6)
    w = x.reshape(3, 3, 8)
    rows = {
        "sum": w.sum(-1),
        "mean": w.mean(-1),
        "var": w.var(-1),
        "population": w.var(-1, correction=0),
        "var_mean": w.var(-1) + 2 * w.mean(-1),
        "std_mean": w.std(-1) + 2 * w.mean(-1),
        "reverse": (w - 1).flip(1).cumsum(1).flip(1).amax(-1),
    }[kind]
    _check(_wide_rows, {"x": x}, rows.cumsum(-1), kind, exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rows_and_control_flow(
    x: torch.Tensor, flags: torch.Tensor, kind: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([x.size(0), 2, 3], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6)]
        w = v.reshape(-1, 8)
        if kind == "scalar":
            s = x[i, 0, 0]
            for j in hl.grid(2):
                rows = (v + s + j).reshape(-1, 8).mean(-1)
                out[i, j, hl.arange(3)] = hl.cumsum(rows, dim=0)
        elif kind == "captured":
            for j in hl.grid(2):
                out[i, j, hl.arange(3)] = hl.cumsum((w + j).mean(-1), dim=0)
        elif kind == "carried":
            for j in hl.grid(2):
                w = w * 2 + 1
                out[i, j, hl.arange(3)] = hl.cumsum(w.mean(-1), dim=0)
        elif kind == "again":
            for j in hl.grid(2):
                w = (w + 1).reshape(-1, 8)
                out[i, j, hl.arange(3)] = hl.cumsum(w.mean(-1), dim=0)
        elif kind == "inside":
            if flags[i] > 0:
                rows = hl.cumsum((v * 2).reshape(-1, 8).mean(-1), dim=0)
                out[i, 0, hl.arange(3)] = rows
                out[i, 1, hl.arange(3)] = rows + 1
            else:
                rows = hl.cumsum((v * 3).reshape(-1, 8).mean(-1), dim=0)
                out[i, 0, hl.arange(3)] = rows
                out[i, 1, hl.arange(3)] = rows + 1
        elif kind == "each":
            for j in hl.grid(2):
                if flags[i] > j:
                    v = v * 2
                else:
                    v = v * 3
                out[i, j, hl.arange(3)] = hl.cumsum(v.reshape(-1, 8).mean(-1), dim=0)
        else:
            if kind == "one arm":
                z = v
                if flags[i] > 0:
                    z = v * 2
            elif flags[i] > 0:
                z = v * 2
            else:
                z = v * 3
            rows = hl.cumsum(z.reshape(-1, 8).mean(-1), dim=0)
            out[i, 0, hl.arange(3)] = rows
            out[i, 1, hl.arange(3)] = rows + 1
    return out


_KINDS = (
    *("captured", "scalar", "carried", "again"),
    *("inside", "one arm", "arms", "each"),
)


# The eight ways into or out of a loop or a branch. On CUDA only the two whose
# barriers differ the most.
@pytest.mark.parametrize(
    ("kind", "native"),
    [
        *((kind, False) for kind in _KINDS),
        pytest.param("arms", True, marks=pytest.mark.cuda),
        pytest.param("each", True, marks=pytest.mark.cuda),
    ],
)
def test_rows_that_cross_a_loop_or_a_branch(kind: str, native: bool) -> None:
    """The rows of eight are as long inside as outside. The mean divided by six where
    the reshape was outside of the loop, and the reshape mixed padding into the rows
    where its value came out of a branch."""
    x, flags = _random(4, 6), torch.tensor([2, 0, 1])
    w = x.reshape(3, 1, 3, 8)
    first = w * torch.where(flags > 0, 2, 1 if kind == "one arm" else 3).view(
        3, 1, 1, 1
    )
    if kind == "captured":
        expected = torch.cat([w, w + 1], dim=1).mean(-1).cumsum(-1)
    elif kind == "scalar":
        w = w + x[:, :1, :1, None]
        expected = torch.cat([w, w + 1], dim=1).mean(-1).cumsum(-1)
    elif kind == "carried":
        expected = torch.cat([w * 2 + 1, w * 4 + 3], dim=1).mean(-1).cumsum(-1)
    elif kind == "again":
        expected = torch.cat([w + 1, w + 2], dim=1).mean(-1).cumsum(-1)
    elif kind == "each":
        second = first * torch.where(flags > 1, 2, 3).view(3, 1, 1, 1)
        expected = torch.cat([first, second], dim=1).mean(-1).cumsum(-1)
    else:
        rows = first.mean(-1).cumsum(-1)
        expected = torch.cat([rows, rows + 1], dim=1)
    inputs = {"x": x, "flags": flags}
    _check(_rows_and_control_flow, inputs, expected, kind, native=native, exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reverse_scan_of_a_branch(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 6], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        columns = x[i, hl.arange(4), hl.arange(6)].sum(0)
        if flags[i] > 0:
            z = columns - 1
        else:
            z = columns * 3
        out[i, hl.arange(6)] = hl.cumsum(z, dim=0, reverse=True)
    return out


def test_reverse_scan_of_the_result_of_a_branch() -> None:
    """The scan starts on the sixth column. The seventh and eighth lanes hold what the
    arm computed from padding."""
    x, flags = _random(4, 6), torch.tensor([1, 0, 1])
    columns = x.sum(1)
    z = torch.where(flags[:, None] > 0, columns - 1, columns * 3)
    inputs = {"x": x, "flags": flags}
    _check(_reverse_scan_of_a_branch, inputs, z.flip(1).cumsum(1).flip(1))


def _flat(v: torch.Tensor) -> torch.Tensor:
    return v.reshape(-1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _elements_in_order(
    x: torch.Tensor, like: torch.Tensor, how: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([x.size(0), 24], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6)]
        if how == "flatten":
            flat = v.flatten()
        elif how == "function":
            flat = torch.flatten(input=v, end_dim=-1)
        elif how == "ravel":
            flat = v.ravel()
        elif how == "helper":
            flat = _flat(v)
        elif how == "kept":
            flat = v.unflatten(0, (2, -1)).flatten(start_dim=1).reshape(-1)
        elif how == "halves":
            flat = v.unflatten(0, (2, 2)).flatten()
        elif how == "computed":
            four = 2 * 2
            flat = v.reshape(-1, v.size(1) // 2).reshape(four, -1).reshape(-1)
        elif how == "flipped":
            flat = v.flip(1).reshape(-1, 8).flip(0, 1).reshape(-1)
        else:
            eights = like[i, hl.arange(3), hl.arange(8)]
            w = v.reshape_as(other=eights) * eights
            flat = w.view_as(eights).reshape(-1)
        out[i, hl.arange(24)] = hl.cumsum(flat, dim=0) + flat.mean()
    return out


# Nine cases, one for each way to the new lengths. The arguments of a method, of a
# function with keywords and of ``ravel`` are read in different places, and a helper
# hides the call. ``unflatten`` changes one axis of two, with a factor left open
# ("kept") or both given ("halves"), which could also be the padded lanes. The others
# compute the sizes, flip the value in between, and take them from another tensor.
@pytest.mark.parametrize(
    "how",
    [
        *("flatten", "function", "ravel", "helper"),
        *("kept", "halves", "computed", "flipped", "like"),
    ],
)
def test_other_calls_that_lay_a_value_out_again(how: str) -> None:
    """A flip leaves the padding behind the elements, which came first with it."""
    x, like = _random(4, 6), _random(3, 8)
    if how == "like":
        flat = (x.reshape(3, 3, 8) * like).reshape(3, -1)
    elif how == "flipped":
        flat = x.flip(2).reshape(3, 3, 8).flip(1, 2).reshape(3, -1)
    else:
        flat = x.reshape(3, -1)
    expected = flat.cumsum(1) + flat.mean(1, keepdim=True)
    inputs = {"x": x, "like": like}
    _check(_elements_in_order, inputs, expected, how, exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeated_elements(x: torch.Tensor, how: hl.constexpr) -> torch.Tensor:
    out = torch.empty([x.size(0), 48], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6)]
        if how == "columns":
            w = v.repeat(1, 2)
        elif how == "rows":
            w = torch.tile(v, (2, 1)).T
        elif how == "each column":
            w = v.repeat_interleave(2, dim=1)
        else:
            w = v.repeat_interleave(2)
        flat = w.flatten()
        out[i, hl.arange(48)] = hl.cumsum(flat, dim=0) + flat.var(0)
    return out


@pytest.mark.parametrize("how", ["columns", "rows", "each column", "each element"])
def test_a_repeat_leaves_the_padding_behind_the_last_copy(how: str) -> None:
    x = _random(4, 6)
    flat = {
        "columns": x.repeat(1, 1, 2),
        "rows": x.repeat(1, 2, 1).mT,
        "each column": x.repeat_interleave(2, dim=2),
        "each element": x.flatten(1).repeat_interleave(2, dim=1),
    }[how].reshape(3, 48)
    expected = flat.cumsum(1) + flat.var(1, keepdim=True)
    _check(_repeated_elements, {"x": x}, expected, how, exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _largest_of_a_repeat(x: torch.Tensor, columns: hl.constexpr) -> torch.Tensor:
    out = torch.empty([x.size(0), 8, 3], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6)]
        w = v.repeat(2, 2) if columns else v.repeat(2, 1)
        out[i, hl.arange(8), :] = torch.topk(w, 3, dim=-1).values
    return out


@pytest.mark.parametrize("columns", [False, True])
def test_the_largest_elements_of_a_repeat(columns: bool) -> None:
    """Both copies of a row take part, and the padding of neither."""
    x = _random(4, 6)
    expected = x.repeat(1, 2, 2 if columns else 1).topk(3, dim=-1).values
    _check(_largest_of_a_repeat, {"x": x}, expected, columns)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _spread_of_a_repeat(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 9], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        w = x[i, hl.arange(7), hl.arange(3)].repeat(1, 3)
        spread, middle = torch.var_mean(w, dim=0)
        out[i, hl.arange(9)] = hl.cumsum(spread + 2 * middle, dim=0)
    return out


def test_the_squared_deviations_of_twelve_lanes() -> None:
    """Three copies of the three selected columns contribute nine variances."""
    x = _random(12, 12)
    w = x[:, :7, :3].repeat(1, 1, 3)
    expected = (w.var(1) + 2 * w.mean(1)).cumsum(1)
    _check(_spread_of_a_repeat, {"x": x}, expected, exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _last_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 4], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(4), hl.arange(6)]
        ends = v.select(1, -1) * 2 - v.select(-1, -6)
        out[i, hl.arange(4)] = hl.cumsum(ends, dim=0)
    return out


def test_an_index_counts_from_the_last_element() -> None:
    x = _random(4, 6)
    _check(_last_columns, {"x": x}, (x[:, :, -1] * 2 - x[:, :, 0]).cumsum(1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pairs_of_a_tile(
    x: torch.Tensor, y: torch.Tensor, how: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([x.size(0), 2, 2], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        columns = x[i, 0, hl.arange(6)]
        for t in hl.tile(y.size(2), block_size=16):
            v = columns[None, :] + y[i, 0, t][:, None]
            if how == "flipped":
                w = v.reshape(-1, 2).flip(0)
            elif how == "fours":
                w = (v.reshape(-1, 2) * 2).reshape(-1, 4).T.reshape(-1, 2)
            elif how == "size":
                w = v.reshape(v.size(0), 2, -1).mT.flatten(0, 1)
            elif how == "repeated":
                w = v.repeat(2, 1).reshape(-1, 2)
            else:
                w = v.reshape(-1, 2)
                for _ in hl.grid(2):
                    w = (w + 1).reshape(-1, 2)
            out[i, t.id, :] = hl.cumsum(w, dim=0).amin(0) + w.mean(0)
    return out


_PAIRS = ("flipped", "fours", "size", "repeated", "loop")


@pytest.mark.parametrize(
    ("how", "native"),
    [
        *((how, False) for how in _PAIRS),
        pytest.param("fours", True, marks=pytest.mark.cuda),
    ],
)
def test_padded_columns_in_a_part_of_a_tile(how: str, native: bool) -> None:
    """The tiles have 16 rows and two, of six columns in eight lanes. The lengths of
    their pairs depend on the tile, and so does what a mean divides by."""
    x, y = _random(1, 6), _random(1, 18)

    def pairs(v: torch.Tensor) -> torch.Tensor:
        w = v.reshape(3, -1, 2)
        match how:
            case "flipped":
                w = w.flip(1)
            case "fours":
                w = (w * 2).reshape(3, -1, 4).mT.reshape(3, -1, 2)
            case "size":
                w = v.reshape(3, v.size(1), 2, -1).mT.flatten(1, 2)
            case "repeated":
                w = torch.cat([w, w], dim=1)
            case _:
                w = w + 2
        return w.cumsum(1).amin(1) + w.mean(1)

    tiles = (x + y.mT).split(16, dim=1)
    expected = torch.stack([pairs(v) for v in tiles], dim=1)
    inputs = {"x": x, "y": y}
    _check(_pairs_of_a_tile, inputs, expected, how, native=native, exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flat_rows_of_a_tile(x: torch.Tensor) -> torch.Tensor:
    batch, rows, a, b = x.shape
    out = torch.empty([batch, (rows + 7) // 8, a * b], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        for t in hl.tile(rows, block_size=8):
            flat = x[i, t, hl.arange(a), hl.arange(b)].flatten(1)
            scan = hl.cumsum(flat.flip(0), dim=0) + flat.mean(1)[:, None]
            out[i, t.id, hl.arange(a * b)] = scan.sum(0)
    return out


def test_flat_rows_of_a_partial_tile() -> None:
    # The last tile has three rows of 3 by 6.
    x = _random(11, 18).reshape(3, 11, 3, 6)
    tiles = [
        part.flip(1).cumsum(1) + part.mean(2, keepdim=True)
        for part in x.flatten(2).split(8, dim=1)
    ]
    expected = torch.stack([tile.sum(1) for tile in tiles], dim=1)
    _check(_flat_rows_of_a_tile, {"x": x}, expected, exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _arguments_in_a_dict(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 4], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        v = x[i, hl.arange(2), hl.arange(16)]
        arguments = {"input": v, "shape": (-1, 8)}
        rows = torch.reshape(**arguments)
        out[i, :] = hl.cumsum(rows.sum(-1), dim=0)
    return out


def test_reshape_arguments_in_a_dict() -> None:
    x = _random(2, 16)
    expected = x.reshape(3, 4, 8).sum(-1).cumsum(1)
    _check(_arguments_in_a_dict, {"x": x}, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _variance_of_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), 4], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        fours = x[i, hl.arange(x.size(1)), hl.arange(x.size(2))].reshape(-1, 4)
        out[i, hl.arange(4)] = hl.cumsum(fours.T.var(1), dim=0)
    return out


@pytest.mark.parametrize("shape", [(64, 4), (9, 12)])
def test_the_squared_deviations_of_a_transposed_value(shape: tuple[int, int]) -> None:
    """The variance's lowering stores them transposed as well, ``row + 4 * column``.

    They were read as if they were contiguous, which mixed the rows, also where
    no row is padding (64 by 4).
    """
    x = _random(*shape)
    expected = x.reshape(3, -1, 4).var(1).cumsum(-1)
    _check(_variance_of_columns, {"x": x}, expected, exact=False)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reverse_scan_in_tiles(x: torch.Tensor) -> torch.Tensor:
    batch, rows, columns = x.shape
    out = torch.empty([batch, (rows + 7) // 8, 2], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        for t in hl.tile(rows, block_size=8):
            pairs = x[i, t, hl.arange(columns)].reshape(-1, 2)
            out[i, t.id, :] = hl.cumsum(pairs - 1, dim=0, reverse=True).sum(0)
    return out


@_SIMULATOR_AND_CUDA
def test_reverse_scan_in_a_partial_tile(native: bool) -> None:
    # The last tile has three rows: nine of its 32 pairs.
    x = _random(11, 6)
    pairs = [p.reshape(3, -1, 2) - 1 for p in x.split(8, dim=1)]
    expected = torch.stack([p.flip(1).cumsum(1).sum(1) for p in pairs], dim=1)
    code = _check(_reverse_scan_in_tiles, {"x": x}, expected, native=native)
    if not native:
        # The host sizes the pairs by the tile, whose size nothing defined.
        assert code.index("_BLOCK_SIZE_1 = 8") < code.index("(3 * _BLOCK_SIZE_1)")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiled_pairs(x: torch.Tensor, chained: hl.constexpr) -> torch.Tensor:
    batch, rows, columns = x.shape
    out = torch.empty([batch, (rows + 7) // 8, 2, 2], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        for t in hl.tile(rows, block_size=8):
            v = x[i, t, hl.arange(columns)] - 1
            if chained:
                # The first view keeps the physical addresses. Its live
                # row count still determines the stride after the transpose.
                pairs = v.reshape(-1, 2)
                out[i, t.id, :, :] = hl.dot(
                    pairs.T.reshape(-1, 2).T, v.T.reshape(-1, 2)
                )
            else:
                out[i, t.id, :, :] = hl.dot(v.reshape(2, -1), v.T.reshape(2, -1).T)
    return out


@_SIMULATOR_AND_CUDA
@pytest.mark.parametrize("chained", [False, True])
def test_pairs_in_partial_tiles(chained: bool, native: bool) -> None:
    def product(v: torch.Tensor) -> torch.Tensor:
        if chained:
            pairs = v.reshape(3, -1, 2)
            return pairs.mT.reshape(3, -1, 2).mT @ v.mT.reshape(3, -1, 2)
        return v.reshape(3, 2, -1) @ v.mT.reshape(3, 2, -1).mT

    x = _random(11, 6).mT.contiguous().mT
    expected = torch.stack([product(v) for v in (x - 1).split(8, dim=1)], dim=1)
    _check(_tiled_pairs, {"x": x}, expected, chained, native=native)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _wrapped_tile(x: torch.Tensor) -> torch.Tensor:
    batch, rows, columns = x.shape
    out = torch.empty([batch, 2, 4], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        for t in hl.tile(rows, block_size=8):
            v = x[i, t, hl.arange(columns)].reshape(t.block_size, 4, 2)
            pairs = v.permute(1, 2, 0).reshape(4, 8, 2)
            out[i, t.id, :] = pairs.amin(1, keepdim=True).sum(-1).reshape(4)
    return out


@_SIMULATOR_AND_CUDA
def test_wrapped_partial_tile(native: bool) -> None:
    # The last tile has no odd rows, so only one minimum counts.
    x = _random(9, 8)
    full = x[:, :8].mT.reshape(3, 4, 8, 2)
    tail = x[:, 8].reshape(3, 4, 2)
    expected = torch.stack([full.amin(2).sum(-1), tail.amin(-1)], dim=1)
    code = _check(_wrapped_tile, {"x": x}, expected, native=native)
    if not native:
        assert "fragment_owned" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reduce_pairs(x: torch.Tensor) -> torch.Tensor:
    batch, rows, columns = x.shape
    out = torch.empty([batch], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        v = x[i, hl.arange(rows), hl.arange(columns)]
        out[i] = v.reshape(-1, 2).amin(0).sum(0)
    return out


def test_reduce_wrapping_pairs() -> None:
    x = _random(4, 6).abs() + 1
    _check(_reduce_pairs, {"x": x}, x.reshape(3, -1, 2).amin(1).sum(1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _factored_rows(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, columns = x.shape
    out = torch.empty([rows], dtype=x.dtype, device=x.device)
    for row in hl.tile(rows, block_size=2):
        # The shift keeps the index expression from folding to a tile load.
        loaded = x[row, :] * scale[row.index + 1][:, None]
        factored = loaded.reshape(loaded.size(0), 4, columns // 4)
        values = factored + factored.amax(-1, keepdim=True)
        out[row] = values.reshape(loaded.size(0), columns).sum(-1)
    return out


def test_scaled_factored_rows() -> None:
    x = _random(3, 128)[0]
    scale = torch.arange(4.0)
    values = (x * scale[1:, None]).reshape(3, 4, 32)
    expected = (values + values.amax(-1, keepdim=True)).sum((1, 2))
    _check(_factored_rows, {"x": x, "scale": scale}, expected, blocks=2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _partial_rows(
    x: torch.Tensor, scale: torch.Tensor, indexed: hl.constexpr
) -> torch.Tensor:
    batch, rows, columns = x.shape
    out = torch.empty([batch, (rows + 15) // 16, 16], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        for t in hl.tile(rows, block_size=16):
            values = x[i, t, hl.arange(columns)]
            if indexed:
                values = values * scale[t.index + 1][:, None]
            v = values.reshape(t.block_size, 16, 8)
            out[i, t.id, :] = v.sum(0).amax(-1)
    return out


@pytest.mark.parametrize("indexed", [False, True])
def test_reduce_partial_rows(indexed: bool) -> None:
    x, scale = _random(20, 128), torch.arange(21.0)
    values = x * scale[None, 1:, None] if indexed else x
    expected = torch.stack(
        [p.sum(1).amax(-1) for p in values.reshape(3, 20, 16, 8).split(16, dim=1)], 1
    )
    _check(_partial_rows, {"x": x, "scale": scale}, expected, indexed)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _unmasked_pairs(x: torch.Tensor) -> torch.Tensor:
    batch, rows, columns = x.shape
    out = torch.empty([batch, 2, 2], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        v = x[i, hl.arange(rows), hl.arange(columns)].reshape(-1, 2)
        out[i, :, :] = hl.dot(v.T, v)
    return out


@pytest.mark.parametrize("shape", [(4, 16), (128, 256)])
def test_dot_reuses_staging(shape: tuple[int, int]) -> None:
    code = _render(_unmasked_pairs, torch.empty(3, *shape))
    assert code.count(".allocate_tensor(") == 2, code
    assert code.count("cute.arch.sync_threads()") == 3, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plain_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    batch, rows, inner = x.shape
    out = torch.empty([batch, rows, y.size(2)], dtype=x.dtype, device=x.device)
    for i in hl.grid(batch):
        r, k, c = hl.arange(rows), hl.arange(inner), hl.arange(y.size(2))
        out[i, :, :] = hl.dot(x[i, r, k], y[i, k, c])
    return out


def test_plain_dot_reuses_staging() -> None:
    code = _render(_plain_dot, torch.empty(3, 8, 16), torch.empty(3, 16, 8))
    assert code.count(".allocate_tensor(") == 3, code
    assert code.count("cute.arch.sync_threads()") <= 4, code
