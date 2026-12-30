"""``cute_mma_dag`` over rows at computed indices (``RowGather``): keys that a list
picks, a tile at a runtime offset, masked reads of either, and the loop, reduction
and stage forms such kernels are written with."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.cute_dense_tcgen05 import require_blackwell_tcgen05_runtime
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cuda


def picked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    best: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Each token attends to the keys its list names; -1 names none."""
    tokens, heads, d = q.shape
    for t_tile, h in hl.tile([tokens, heads], block_size=[1, None]):
        t = t_tile.begin
        peak = hl.full([h], float("-inf"), dtype=torch.float32)
        total = hl.zeros([h], dtype=torch.float32)
        acc = hl.zeros([h, d], dtype=torch.float32)
        for j in hl.tile(best.size(1)):
            at = best[t, j]
            live = at >= 0
            keys = hl.load(k, [at, slice(None)], extra_mask=live[:, None])
            values = hl.load(v, [at, slice(None)], extra_mask=live[:, None])
            z = hl.dot(q[t, h, :], keys.T, out_dtype=torch.float32)
            s = torch.where(live[None, :], z * 0.125, float("-inf"))
            new = torch.maximum(peak, s.amax(-1))
            p, ratio = torch.exp(s - new[:, None]), torch.exp(peak - new)
            total = total * ratio + p.sum(-1)
            step = hl.dot(p.to(v.dtype), values, out_dtype=torch.float32)
            acc = acc * ratio[:, None] + step
            peak = new
        out[t, h, :] = acc / total[:, None]
    return out


def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    best: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The same with a loop that ends at the token's own position."""
    tokens, heads, d = q.shape
    for t_tile, h in hl.tile([tokens, heads], block_size=[1, None]):
        t = t_tile.begin
        peak = hl.full([h], float("-inf"), dtype=torch.float32)
        total = hl.zeros([h], dtype=torch.float32)
        acc = hl.zeros([h, d], dtype=torch.float32)
        for j in hl.tile(t + 1):
            at = best[t, j]
            z = hl.dot(q[t, h, :], k[at, :].T, out_dtype=torch.float32) * 0.125
            new = torch.maximum(peak, z.amax(-1))
            p, ratio = torch.exp(z - new[:, None]), torch.exp(peak - new)
            total = total * ratio + p.sum(-1)
            step = hl.dot(p.to(v.dtype), v[at, :], out_dtype=torch.float32)
            acc = acc * ratio[:, None] + step
            peak = new
        out[t, h, :] = acc / total[:, None]
    return out


def picked_scores(
    q: torch.Tensor, k: torch.Tensor, best: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Scores of the listed keys, then a softmax in a stage of its own."""
    tokens, heads, d = q.shape
    top = best.size(1)
    raw = torch.empty([tokens, top], dtype=torch.float32, device=q.device)
    for t_tile, j in hl.tile([tokens, top], block_size=[1, None]):
        t = t_tile.begin
        z = hl.zeros([heads, j], dtype=torch.float32)
        for i in hl.tile(d):
            z = hl.dot(q[t, :, i], k[best[t, j], i].T, acc=z)
        raw[t, j] = torch.clamp(z, min=0.0).sum(0)
    hl.barrier()
    for t in hl.grid(tokens):
        s = raw[t, :]
        p = torch.exp(s - s.amax(-1, keepdim=True))
        out[t, :] = p / p.sum(-1, keepdim=True)
    return out


def nearest(
    q: torch.Tensor,
    ids: torch.Tensor,
    vectors: torch.Tensor,
    starts: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The least product of each list's queries with 64 vectors: rows through a
    masked table at a runtime offset, and a store at that offset."""
    lists = starts.size(0) - 1
    for c_tile, i in hl.tile([lists, 48], block_size=[1, None]):
        c = c_tile.begin
        first, count = starts[c], starts[c + 1] - starts[c]
        mine = i.index < count
        pair = first + i.index
        rows = hl.load(ids, [pair], extra_mask=mine)
        query = hl.load(q, [rows, slice(None)], extra_mask=mine[:, None])
        cross = hl.dot(query, vectors[:, :].T, out_dtype=torch.float32)
        hl.store(out, [pair], cross.amin(-1), extra_mask=mine)
    return out


def nearest_by_name(
    q: torch.Tensor,
    ids: torch.Tensor,
    vectors: torch.Tensor,
    starts: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``nearest`` and a sum, stored at the rows' own numbers: two stores whose
    index is a load at a computed index itself."""
    lists = starts.size(0) - 1
    for c_tile, i in hl.tile([lists, 48], block_size=[1, None]):
        c = c_tile.begin
        first, count = starts[c], starts[c + 1] - starts[c]
        mine = i.index < count
        rows = hl.load(ids, [first + i.index], extra_mask=mine)
        query = hl.load(q, [rows, slice(None)], extra_mask=mine[:, None])
        cross = hl.dot(query, vectors[:, :].T, out_dtype=torch.float32)
        hl.store(out, [0, rows], cross.amin(-1), extra_mask=mine)
        hl.store(out, [1, rows], cross.sum(-1), extra_mask=mine)
    return out


def key_gradient(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lse: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """A value of two products that is only read transposed."""
    n_keys, d = k.shape
    for n in hl.tile(n_keys):
        acc = hl.zeros([n, d], dtype=torch.float32)
        for m in hl.tile(q.size(0)):
            s = hl.dot(q[m, :], k[n, :].T, out_dtype=torch.float32)
            p = torch.exp(s * 0.125 - lse[m][:, None])
            dp = hl.dot(g[m, :], v[n, :].T, out_dtype=torch.float32)
            ds = (p * dp).to(torch.bfloat16)
            acc = hl.dot(ds.T, q[m, :], acc=acc)
        out[n, :] = acc
    return out


def picked_keys(
    q: torch.Tensor, k: torch.Tensor, best: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The listed keys against each head; -1 names none and scores zero."""
    tokens, heads, d = q.shape
    for t_tile, j in hl.tile([tokens, best.size(1)], block_size=[1, None]):
        t = t_tile.begin
        z = hl.zeros([j, heads], dtype=torch.float32)
        for i in hl.tile(d):
            at = best[t, j]
            keys = hl.load(k, [at, i], extra_mask=(at >= 0)[:, None])
            z = hl.dot(keys, q[t, :, i].T, acc=z)
        out[t, j] = torch.clamp(z, min=0.0).sum(-1)
    return out


def shifted_product(
    x: torch.Tensor, w: torch.Tensor, low: float, out: torch.Tensor
) -> torch.Tensor:
    """A convolution along the rows as four products: the rows of step ``s`` are the
    tile's, ``s`` places up; every other row holds a number that the kernel is called
    with."""
    n, d = x.shape
    for i, j in hl.tile([n, w.size(2)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for s in range(4):
            held = i.index - s >= 0
            for k in hl.tile(d):
                rows = hl.load(x, [i.index - s, k], extra_mask=held[:, None])
                acc = hl.dot(rows, w[s, k, j], acc=acc)
        out[i, j] = torch.where(i.index[:, None] % 2 == 0, acc, low)
    return out


def _case(name: str) -> tuple[Callable[..., torch.Tensor], tuple[Any, ...]]:
    gen = torch.Generator(DEVICE).manual_seed(0)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, device=DEVICE, dtype=torch.bfloat16)

    def lists(rows: int, length: int, below: int) -> torch.Tensor:
        order = torch.rand(rows, below, generator=gen, device=DEVICE).argsort(-1)
        return order[:, :length].int()

    if name in ("picked", "causal", "unaligned"):
        q, k, v = draw(40, 12, 64), draw(96, 64), draw(96, 64)
        if name == "unaligned":
            # (Rows from an odd element on: no packet of 16 bytes copies them.)
            k, v = draw(96, 72)[:, 1:65], draw(96, 72)[:, 1:65]
        # (83: no block size divides it, so the last trip is partial.)
        best = lists(40, 83, 96)
        if name != "causal":
            best[:, 50:] = -1
            best[3, 1:] = -1
        else:
            best = best[:, :40].contiguous()
        kernel = causal_attention if name == "causal" else picked_attention
        return kernel, (q, k, v, best, torch.empty(40, 12, 64, device=DEVICE))
    if name == "stages":
        best = lists(24, 128, 256)
        out = torch.empty(24, 128, device=DEVICE)
        return picked_scores, (draw(24, 32, 64), draw(256, 64) * 0.1, best, out)
    if name == "keys":
        best = lists(24, 128, 256)
        best[:, 100:] = -1
        out = torch.empty(24, 128, device=DEVICE)
        return picked_keys, (draw(24, 32, 128), draw(256, 128), best, out)
    if name == "shifted":
        out = torch.empty(96, 64, device=DEVICE)
        return shifted_product, (draw(96, 64), draw(4, 64, 64), -3.0, out)
    if name in ("nearest", "named"):
        counts = torch.tensor([48, 0, 7, 33, 48], device=DEVICE)
        starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).int()
        total = int(starts[-1])
        ids = torch.randperm(total, generator=gen, device=DEVICE).int()
        inputs = draw(200, 64), ids, draw(64, 64), starts
        if name == "named":
            out = torch.empty(2, total, device=DEVICE)
            return nearest_by_name, (*inputs, out)
        return nearest, (*inputs, torch.empty(total, device=DEVICE))
    lse = torch.full((128,), 4.0, device=DEVICE)
    out = torch.empty(64, 64, device=DEVICE)
    return key_gradient, (
        draw(128, 64),
        draw(64, 64),
        draw(64, 64),
        draw(128, 64),
        lse,
        out,
    )


@functools.cache
def _bound(
    name: str,
) -> tuple[Any, tuple[Any, ...], torch.Tensor]:
    """A program's bound kernel, its inputs and the reference's result."""
    kernel, args = _case(name)
    want = helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(*args).clone()
    bound = helion.kernel(kernel, backend="cute", static_shapes=True).bind(args)
    return bound, args, want


def _check(name: str, config: dict[str, object]) -> None:
    bound, args, want = _bound(name)
    args[-1].fill_(float("nan"))
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    chosen = spec.normalized_config(helion.Config.from_dict(config))
    code = bound.to_code(chosen)
    assert ("mma_bf16" if config["cute_mma_dag"] == "warp" else "tcgen05_mma(") in code
    got = bound.compile_config(chosen)(*args)
    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)


# Every program is a shape of its own (which rows, what they are masked by, how
# the loop ends), and the warp count changes who loads, reduces and exchanges:
# one warp exchanges nothing, two share a tile's rows and four its columns too.
@pytest.mark.parametrize("warps", [1, 2, 4])
@pytest.mark.parametrize(
    "name",
    [
        "picked",
        "unaligned",
        "causal",
        "stages",
        "nearest",
        "named",
        "shifted",
        "gradient",
    ],
)
def test_matches_reference_on_the_tensor_cores(name: str, warps: int) -> None:
    blocks = {
        "nearest": [16],
        "named": [16],
        "gradient": [32, 32],
        "shifted": [32, 32, 32],
    }.get(name, [16, 32])
    _check(
        name,
        {
            "block_sizes": blocks,
            "cute_mma_dag": "warp",
            "cute_mma_dag_warps": warps,
            "cute_mma_dag_stages": 2,
        },
    )


def test_transposed_value_in_tensor_memory() -> None:
    require_blackwell_tcgen05_runtime()
    _check("gradient", {"block_sizes": [64, 64], "cute_mma_dag": "tcgen05"})


# (One, two and four steps of K; a ring of one slot, refilled behind the product,
# and of more, filled ahead of it.)
@pytest.mark.parametrize(
    ("blocks", "stages"), [([64, 128], 1), ([128, 64], 2), ([64, 32], 3)]
)
def test_picked_rows_in_tensor_memory(blocks: list[int], stages: int) -> None:
    require_blackwell_tcgen05_runtime()
    _check(
        "keys",
        {
            "block_sizes": blocks,
            "cute_mma_dag": "tcgen05",
            "cute_mma_dag_stages": stages,
        },
    )


@helion.kernel(backend="cute", static_shapes=True)
def product_of_rows_ahead(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Each row's product is that of the row eight places down."""
    n, d = x.shape
    for i, j in hl.tile([n, w.size(1)]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(d):
            acc = hl.dot(x[i.index + 8, k], w[k, j], acc=acc)
        out[i, j] = acc
    return out


def test_rows_past_the_tensor_read_as_zero() -> None:
    gen = torch.Generator(DEVICE).manual_seed(0)
    x = torch.randn(96, 64, generator=gen, device=DEVICE, dtype=torch.bfloat16)
    # (No rows of the test's own follow the 96 that the kernel is given.)
    rest = torch.full((32, 64), float("nan"), dtype=x.dtype, device=DEVICE)
    x = torch.cat([x, rest])[:96]
    w = torch.randn(64, 64, generator=gen, device=DEVICE, dtype=torch.bfloat16)
    out = torch.full((96, 64), float("nan"), device=DEVICE)
    bound = product_of_rows_ahead.bind((x, w, out))
    config = bound.config_spec.normalized_config(
        helion.Config(
            block_sizes=[32, 32, 32], cute_mma_dag="warp", cute_mma_dag_warps=2
        )
    )
    assert "cp_async_16_zfill" in bound.to_code(config)
    bound.compile_config(config)(x, w, out)
    want = torch.nn.functional.pad(x[8:].float(), (0, 0, 0, 8)) @ w.float()
    torch.testing.assert_close(out, want, rtol=1e-3, atol=1e-3)


@helion.kernel(backend="cute", static_shapes=True)
def product_into_an_image(
    x: torch.Tensor, w: torch.Tensor, image: torch.Tensor
) -> torch.Tensor:
    """The sum of two products for the pixels of 16 rows of 8, every other one of an
    image twice as wide: a row of the sum is a pixel, and its columns go to the planes of
    the channels.  The first pixel of a row stays away."""
    steps, pixels, d = x.shape
    for p, c in hl.tile([pixels, w.size(2)]):
        acc = hl.zeros([p, c], dtype=torch.float32)
        for s in range(steps):
            for k in hl.tile(d):
                acc = hl.dot(x[s, p, k], w[s, k, c], acc=acc)
        row, col = p.index // 8, p.index % 8
        value = acc.to(image.dtype)
        kept = (col > 0)[:, None]
        hl.store(image, [row * 16 + 2 * col, c], value, extra_mask=kept)
    return image


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float8_e4m3fn])
@pytest.mark.parametrize("mode", ["warp", "tcgen05"])
def test_rows_go_to_the_planes_of_an_image(mode: str, dtype: torch.dtype) -> None:
    if mode == "tcgen05":
        require_blackwell_tcgen05_runtime()
    if dtype == torch.float8_e4m3fn and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("the conversion to fp8 needs an sm_89 GPU")
    gen = torch.Generator(DEVICE).manual_seed(0)
    # (Small integers: every sum is exact, and so rounds the same way everywhere.)
    x, w = (
        torch.randint(-1, 2, size, generator=gen, device=DEVICE).to(torch.bfloat16)
        for size in ((2, 128, 64), (2, 64, 64))
    )
    planes = torch.full((64, 16, 16), -7.0, device=DEVICE).to(dtype)
    # A place in the first plane, and the channel: channels are 256 places apart.
    image = planes.view(64, -1).T
    bound = product_into_an_image.bind((x, w, image))
    config = bound.config_spec.normalized_config(
        helion.Config.from_dict(
            {"block_sizes": [64, 64, 64], "cute_mma_dag": mode}
            | ({"cute_mma_dag_warps": 2} if mode == "warp" else {})
        )
    )
    code = bound.to_code(config)
    assert ("mma_bf16" if mode == "warp" else "tcgen05_mma(") in code
    bound.compile_config(config)(x, w, image)
    want = torch.full((64, 16, 16), -7.0, device=DEVICE)
    total = (x.float() @ w.float()).sum(0)
    want[:, :, 2::2] = total.T.view(64, 16, 8)[:, :, 1:]
    torch.testing.assert_close(planes.float(), want.to(dtype).float(), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True)
def product_to_picked_rows(
    x: torch.Tensor, w: torch.Tensor, place: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A row, with the sum of its tile's rows added, goes where a table says, and
    nowhere for -1."""
    for p, c in hl.tile([x.size(1), w.size(2)]):
        acc = hl.zeros([p, c], dtype=torch.float32)
        for s in range(2):
            for k in hl.tile(x.size(2)):
                acc = hl.dot(x[s, p, k], w[s, k, c], acc=acc)
        at = place[p]
        value = (acc + acc.sum(0)[None, :]).to(out.dtype)
        hl.store(out, [at, c], value, extra_mask=(at >= 0)[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True)
def product_to_rows_ahead(
    x: torch.Tensor, w: torch.Tensor, place: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A row goes 70 places down, the last ones past the end."""
    for p, c in hl.tile([x.size(1), w.size(2)]):
        acc = hl.zeros([p, c], dtype=torch.float32)
        for s in range(2):
            for k in hl.tile(x.size(2)):
                acc = hl.dot(x[s, p, k], w[s, k, c], acc=acc)
        out[p.index + 70, c] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def product_to_picked_columns(
    x: torch.Tensor, w: torch.Tensor, place: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The columns of the result are rows, at every other place, and half of them."""
    for p, c in hl.tile([x.size(1), w.size(2)]):
        acc = hl.zeros([p, c], dtype=torch.float32)
        for s in range(2):
            for k in hl.tile(x.size(2)):
                acc = hl.dot(x[s, p, k], w[s, k, c], acc=acc)
        kept = (c.index % 2 == 0)[:, None]
        hl.store(out, [2 * c.index, p], acc.to(out.dtype).T, extra_mask=kept)
    return out


# The tensor's rows are ``length`` elements apart: whole packets, which are stored in
# pairs of elements, or an odd number of elements.
@pytest.mark.parametrize(
    ("kernel", "mode", "length"),
    [
        (product_to_picked_rows, "warp", 64),
        (product_to_picked_rows, "warp", 65),
        (product_to_picked_rows, "tcgen05", 64),
        (product_to_picked_rows, "tcgen05", 65),
        (product_to_rows_ahead, "warp", 65),
        (product_to_rows_ahead, "tcgen05", 64),
        (product_to_picked_columns, "warp", 64),
    ],
)
def test_rows_go_to_computed_places_of_a_matrix(
    kernel: Kernel, mode: str, length: int
) -> None:
    if mode == "tcgen05":
        require_blackwell_tcgen05_runtime()
    gen = torch.Generator(DEVICE).manual_seed(0)
    x, w = (
        torch.randint(-1, 2, size, generator=gen, device=DEVICE).to(torch.bfloat16)
        for size in ((2, 128, 64), (2, 64, 64))
    )
    if kernel is product_to_picked_columns:
        x, w = w, x.mT
    total = (x.float() @ w.float()).sum(0)
    place = torch.randperm(192, generator=gen, device=DEVICE)[:128].to(torch.int32)
    place[::5] = -1
    rows = 256 if kernel is product_to_picked_columns else 192
    # (Eight more rows than the kernel's tensor has, which no store may reach.)
    buffer = torch.full((rows + 8, length), -7.0, device=DEVICE, dtype=torch.bfloat16)
    want = buffer.float()
    if kernel is product_to_picked_rows:
        tiles = total.view(2, 64, 64)
        value = (tiles + tiles.sum(1, keepdim=True)).view(128, 64)
        want[place[place >= 0], :64] = value[place >= 0]
    elif kernel is product_to_rows_ahead:
        want[70:rows, :64] = total[:122]
    else:
        want[:rows:4, :64] = total.T[::2]
    args = (x, w, place, buffer[:rows, :64])
    bound = kernel.bind(args)
    config = bound.config_spec.normalized_config(
        helion.Config.from_dict(
            {"block_sizes": [64, 64, 64], "cute_mma_dag": mode}
            | ({"cute_mma_dag_warps": 2} if mode == "warp" else {})
        )
    )
    code = bound.to_code(config)
    assert ("mma_bf16" if mode == "warp" else "tcgen05_mma(") in code
    bound.compile_config(config)(*args)
    want = want.to(torch.bfloat16).float()
    torch.testing.assert_close(buffer.float(), want, rtol=0, atol=0)
