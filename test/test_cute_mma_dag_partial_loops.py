"""``cute_mma_dag`` over a tile loop that ends inside a tile: before the end of the
tensor dim it walks, or at a bound of the CTA's own.  A move, a tensor copy or a box
that reaches past the end would read or write elements that are not the loop's."""

from __future__ import annotations

from itertools import starmap
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute import cute_mma_dag as dag
from helion._testing import DEVICE
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.exc import InvalidConfig
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

TOKENS, HEADS, D = 40, 12, 64


def written(
    q: torch.Tensor, k: torch.Tensor, probs: torch.Tensor, out: torch.Tensor
) -> None:
    """A store along a loop that ends at the token's own position."""
    for t_tile, h in hl.tile([q.size(0), q.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            z = hl.dot(q[t, h, :], k[j, :].T, out_dtype=torch.float32) * 0.125
            p = torch.exp(z)
            probs[t, h, j] = p
            acc = acc + hl.dot(p.to(k.dtype), k[j, :], out_dtype=torch.float32)
        out[t, h, :] = acc


def written_by_fours(
    q: torch.Tensor, k: torch.Tensor, probs: torch.Tensor, out: torch.Tensor
) -> None:
    """The same with ends that fall between two moves of four values."""
    for t_tile, h in hl.tile([q.size(0), q.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile((t + 1) * 4):
            z = hl.dot(q[t, h, :], k[j, :].T, out_dtype=torch.float32) * 0.125
            p = torch.exp(z)
            probs[t, h, j] = p
            acc = acc + hl.dot(p.to(k.dtype), k[j, :], out_dtype=torch.float32)
        out[t, h, :] = acc


def summed(
    q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    """A sum over the rows that the loop reads: zero past its end."""
    for t_tile, h in hl.tile([q.size(0), q.size(1)], block_size=[1, None]):
        t = t_tile.begin
        total = hl.zeros([k.size(1)], dtype=torch.float32)
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            z = hl.dot(q[t, h, :], k[j, :].T, out_dtype=torch.float32) * 0.125
            p = torch.exp(z)
            row = w[j, :].to(torch.float32)
            total = total + (row * row).sum(0)
            acc = acc + hl.dot(p.to(k.dtype), k[j, :], out_dtype=torch.float32)
        out[t, h, :] = acc + total[None, :]


def summed_part(
    q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    """The same over the first 83 of the rows."""
    for t_tile, h in hl.tile([q.size(0), q.size(1)], block_size=[1, None]):
        t = t_tile.begin
        total = hl.zeros([k.size(1)], dtype=torch.float32)
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile(83):
            z = hl.dot(q[t, h, :], k[j, :].T, out_dtype=torch.float32) * 0.125
            p = torch.exp(z)
            row = w[j, :].to(torch.float32)
            total = total + (row * row).sum(0)
            acc = acc + hl.dot(p.to(k.dtype), k[j, :], out_dtype=torch.float32)
        out[t, h, :] = acc + total[None, :]


def two_layers(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_m in hl.tile(x.size(0)):
        acc = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(24):
            acc = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc)
        hidden = torch.relu(acc.to(x.dtype).to(torch.float32)).to(x.dtype)
        for tile_n in hl.tile(w1.size(0)):
            y[tile_m, tile_n] = hl.dot(hidden, w1[tile_n, :].T).to(x.dtype)


def _config(**extra: object) -> dict[str, object]:
    return {
        "block_sizes": [16, 32],
        "cute_mma_dag": "warp",
        "cute_mma_dag_stages": 2,
        "cute_mma_dag_warps": 1,
        **extra,
    }


def listed(
    w: torch.Tensor, k: torch.Tensor, best: torch.Tensor, out: torch.Tensor
) -> None:
    """Only the products' inner axis runs along the loop, over rows that a list
    names: its entries past the token's own position name none."""
    for t_tile, h in hl.tile([w.size(0), w.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            acc = hl.dot(w[t, h, j] * 0.5, k[best[t, j], :], acc=acc)
        out[t, h, :] = acc


def listed_scaled_rows(
    w: torch.Tensor, k: torch.Tensor, best: torch.Tensor, out: torch.Tensor
) -> None:
    """``listed`` with the factor on the rows and not on the weights."""
    for t_tile, h in hl.tile([w.size(0), w.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            acc = hl.dot(w[t, h, j], k[best[t, j], :] * 0.5, acc=acc)
        out[t, h, :] = acc


def prefix(w: torch.Tensor, k: torch.Tensor, out: torch.Tensor) -> None:
    """``listed`` over the first rows of ``k`` themselves."""
    for t_tile, h in hl.tile([w.size(0), w.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            acc = hl.dot(w[t, h, j] * 0.5, k[j, :], acc=acc)
        out[t, h, :] = acc


def turned(
    w: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    side: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``p`` is read turned over the heads, then along the loop that ends early."""
    for t_tile, h in hl.tile([w.size(0), w.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            z = hl.dot(q[t, h, :], k[j, :].T, out_dtype=torch.float32) * 0.125
            p = torch.exp(z).to(k.dtype)
            side[t, j, :] = hl.dot(p.T, q[t, h, :], out_dtype=torch.float32)
            acc = hl.dot(p, k[j, :], acc=acc)
        out[t, h, :] = acc


def product(
    x: torch.Tensor, y: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    """A computed factor over a loop that no block divides."""
    for m, n in hl.tile([x.size(0), b.size(1)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for j in hl.tile(x.size(1)):
            acc = hl.dot(x[m, j] * y[m, j], b[j, n], acc=acc)
        out[m, n] = acc


def _bf16(*shape: int, device: str | torch.device = "cpu") -> torch.Tensor:
    gen = torch.Generator(device).manual_seed(0)
    return torch.randn(shape, generator=gen, device=device, dtype=torch.bfloat16)


def _written_args(
    longest: int, device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, ...]:
    return (
        _bf16(TOKENS, HEADS, D, device=device),
        _bf16(longest, D, device=device) * 0.1,
        torch.full((TOKENS, HEADS, longest), 7.0, device=device),
        torch.zeros(TOKENS, HEADS, D, device=device),
    )


def test_a_move_across_the_loops_end_is_refused() -> None:
    with gb300_target():
        kernel = helion.kernel(written, backend="cute", static_shapes=True)
        spec = cpu_bind(kernel, _written_args(TOKENS)).config_spec
        assert spec.cute_mma_dag is not None
        with pytest.raises(InvalidConfig, match="can fall inside a move of 4"):
            spec.normalized_config(helion.Config.from_dict(_config()))
        kernel = helion.kernel(written_by_fours, backend="cute", static_shapes=True)
        spec = cpu_bind(kernel, _written_args(4 * TOKENS)).config_spec
        spec.normalized_config(helion.Config.from_dict(_config()))


@pytest.mark.parametrize(
    "k, n, wide", [(24, 40, 40), (24, 40, 64), (32, 40, 40)], ids=str
)
def test_the_chain_needs_loops_over_whole_dims(k: int, n: int, wide: int) -> None:
    """Its blocks need not divide a loop: the end of the tensor clips the rest."""
    args = _bf16(256, k), _bf16(64, k), _bf16(n, 64), _bf16(256, wide)
    with gb300_target():
        kernel = helion.kernel(two_layers, backend="cute", static_shapes=True)
        spec = cpu_bind(kernel, args).config_spec
        config = helion.Config.from_dict(
            {
                "block_sizes": [128, 16, 32],
                "cute_mma_dag": "tcgen05",
                "cute_mma_dag_epilogue": "chain",
            }
        )
        if (k, wide) == (24, n):
            spec.normalized_config(config)
        else:
            with pytest.raises(InvalidConfig, match="chain"):
                spec.normalized_config(config)


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", [written_by_fours, summed, summed_part])
def test_elements_past_the_loops_end_are_left_out(
    kernel: Callable[..., None],
) -> None:
    longest = 4 * TOKENS if kernel is written_by_fours else 96
    args = _written_args(longest, DEVICE)
    if kernel is not written_by_fours:
        args = args[0], args[1], _bf16(96, D, device=DEVICE), args[3]
    want = [x.clone() for x in args]
    helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(*want)
    bound = helion.kernel(kernel, backend="cute", static_shapes=True).bind(args)
    for loads in ("tma", "lane"):
        got = [x.clone() for x in args]
        config = helion.Config.from_dict(_config(cute_mma_dag_loads=loads))
        bound.compile_config(bound.config_spec.normalized_config(config))(*got)
        for mine, reference in zip(got[2:], want[2:], strict=True):
            torch.testing.assert_close(mine, reference, rtol=3e-2, atol=3e-2)


def _listed_args(device: str | torch.device = "cpu") -> tuple[torch.Tensor, ...]:
    """Lists whose entries past a token's own position lie far outside ``k``."""
    generator = torch.Generator(device).manual_seed(3)
    best = torch.randint(0, 50, (64, 64), generator=generator, device=device)
    past = torch.ones_like(best, dtype=torch.bool).triu(1)
    return (
        _bf16(64, 16, 64, device=device),
        _bf16(50, D, device=device),
        best.masked_fill(past, 2**30).int(),
        torch.zeros(64, 16, D, device=device),
    )


LISTED = {"block_sizes": [16, 16], "cute_mma_dag": "warp", "cute_mma_dag_warps": 4}


def test_rows_past_the_loops_end_are_not_addressed() -> None:
    with gb300_target():
        kernel = helion.kernel(listed, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, _listed_args())
        config = helion.Config.from_dict(LISTED)
        code = bound.to_code(bound.config_spec.normalized_config(config))
    picked = [x for x in code.splitlines() if "cp_async_16" in x and "md_gi" in x]
    assert picked and all("cp_async_16_zfill(" in x for x in picked)


@pytest.mark.cuda
def test_listed_rows_have_the_references_values() -> None:
    """An entry past the last row reads zeros, as it does without the owner."""
    w, k, best, out = _listed_args(DEVICE)
    want = out.clone()
    longer = torch.cat([k, torch.zeros_like(k[:1])])
    best[::3, 0] = k.size(0)
    helion.kernel(listed, ref_mode=helion.RefMode.EAGER)(w, longer, best, want)
    bound = helion.kernel(listed, backend="cute", static_shapes=True).bind(
        (w, k, best, out)
    )
    config = bound.config_spec.normalized_config(helion.Config.from_dict(LISTED))
    bound.compile_config(config)(w, k, best, out)
    torch.testing.assert_close(out, want, rtol=3e-2, atol=3e-2)


def prefix_converted(w: torch.Tensor, k: torch.Tensor, out: torch.Tensor) -> None:
    """``prefix`` over fp32 rows, which a pass writes to tiles of the product's type."""
    for t_tile, h in hl.tile([w.size(0), w.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            acc = hl.dot(w[t, h, j] * 0.5, k[j, :].to(w.dtype), acc=acc)
        out[t, h, :] = acc


@pytest.mark.cuda
@pytest.mark.parametrize("kernel", [prefix, prefix_converted])
def test_rows_behind_the_bound_stay_out(kernel: Callable[..., None]) -> None:
    """Row 40 is NaN: the tokens before it share a tile with it and read past none.
    ``k`` starts off a packet's boundary, or has another type than the product."""
    w, _, _, out = _listed_args(DEVICE)
    k = _bf16(80, D + 1, device=DEVICE)[:, 1:]
    if kernel is prefix_converted:
        k = k.float()
    k[40] = float("nan")
    want = out.clone()
    helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(w, k, want)
    bound = helion.kernel(kernel, backend="cute", static_shapes=True).bind((w, k, out))
    config = bound.config_spec.normalized_config(helion.Config.from_dict(LISTED))
    assert config["cute_mma_dag"] == "warp"
    bound.compile_config(config)(w, k, out)
    assert want[:40].isfinite().all() and want[40:].isnan().all()
    torch.testing.assert_close(out, want, rtol=3e-2, atol=3e-2, equal_nan=True)


@pytest.mark.cuda
def test_a_value_read_turned_first_is_masked_along_the_loop() -> None:
    args = (
        _bf16(64, 16, 64, device=DEVICE),
        _bf16(64, D, device=DEVICE) * 0.1,
        _bf16(64, 16, D, device=DEVICE),
        torch.zeros(64, 64, D, device=DEVICE),
        torch.zeros(64, 16, D, device=DEVICE),
    )
    want = [x.clone() for x in args]
    helion.kernel(turned, ref_mode=helion.RefMode.EAGER)(*want)
    bound = helion.kernel(turned, backend="cute", static_shapes=True).bind(args)
    config = helion.Config.from_dict(LISTED | {"block_sizes": [16, 32]})
    bound.compile_config(bound.config_spec.normalized_config(config))(*args)
    for mine, reference in zip(args[3:], want[3:], strict=True):
        torch.testing.assert_close(mine, reference, rtol=3e-2, atol=3e-2)


def test_a_bound_inside_a_packet_leaves_the_kernel_its_default() -> None:
    """``w`` runs along the loop by packets of eight and has no pass that masks it."""
    with gb300_target():
        kernel = helion.kernel(listed_scaled_rows, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, _listed_args())
        spec = bound.config_spec
        with pytest.raises(InvalidConfig, match="multiple of the 8 elements"):
            spec.normalized_config(helion.Config.from_dict(LISTED))
        bound.to_code(spec.default_config())


def prefix_in_parts(w: torch.Tensor, k: torch.Tensor, out: torch.Tensor) -> None:
    """The products of ``prefix`` run in a loop inside the one that ends early."""
    for t_tile, h in hl.tile([w.size(1), w.size(2)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(2)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            for s in hl.grid(w.size(0)):
                acc = hl.dot(w[s, t, h, j] * 0.5, k[s, j, :], acc=acc)
        out[t, h, :] = acc


def prefix_around_a_loop(
    w: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    more: torch.Tensor,
) -> None:
    """The loop that ends early holds its product and a loop with another one."""
    for t_tile, h in hl.tile([w.size(0), w.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        extra = hl.zeros([h, b.size(2)], dtype=torch.float32)
        for j in hl.tile(t + 1):
            acc = hl.dot(w[t, h, j] * 0.5, k[j, :], acc=acc)
            for s in hl.grid(b.size(0)):
                extra = hl.dot(a[t, h, :], b[s, :, :], acc=extra)
        out[t, h, :] = acc
        more[t, h, :] = extra


@pytest.mark.parametrize(
    ("program", "shapes"),
    [
        (prefix_in_parts, [(2, 64, 16, 64), (2, 80, D), (64, 16, D)]),
        (
            prefix_around_a_loop,
            [(64, 16, 64), (80, D), (64, 16, 64), (2, 64, D), (64, 16, D), (64, 16, D)],
        ),
    ],
)
def test_a_loop_inside_the_one_that_ends_early_is_refused(
    program: Callable[..., None], shapes: list[tuple[int, ...]]
) -> None:
    """Nothing zeroes the rows past the bound in the tiles of such a loop."""
    args = tuple(starmap(_bf16, shapes))
    with gb300_target():
        kernel = helion.kernel(program, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        assert spec.cute_mma_dag_facts is not None
        with pytest.raises(InvalidConfig):
            spec.normalized_config(helion.Config.from_dict(LISTED))
        bound.to_code(spec.default_config())


def whole_around_a_loop(
    w: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    more: torch.Tensor,
) -> None:
    """``prefix_around_a_loop`` over all 40 rows of ``k``, for every token."""
    for t_tile, h in hl.tile([w.size(0), w.size(1)], block_size=[1, None]):
        t = t_tile.begin
        acc = hl.zeros([h, k.size(1)], dtype=torch.float32)
        extra = hl.zeros([h, b.size(2)], dtype=torch.float32)
        for j in hl.tile(k.size(0), block_size=16):
            acc = hl.dot(w[t, h, j] * 0.5, k[j, :], acc=acc)
            for s in hl.grid(b.size(0)):
                extra = hl.dot(a[t, h, :], b[s, :, :], acc=extra)
        out[t, h, :] = acc
        more[t, h, :] = extra


def test_a_loop_around_another_may_end_inside_a_tile_for_all() -> None:
    """The packets stop at the tensor's own end, whatever else runs in the loop."""
    shapes = (64, 16, 40), (40, D), (64, 16, 64), (2, 64, D), (64, 16, D), (64, 16, D)
    args = tuple(starmap(_bf16, shapes))
    with gb300_target():
        kernel = helion.kernel(whole_around_a_loop, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, args)
        config = helion.Config.from_dict(LISTED | {"block_sizes": [16]})
        kept = bound.config_spec.normalized_config(config)
        assert kept["cute_mma_dag"] == "warp"
        bound.to_code(kept)


def test_a_loop_that_no_block_divides_has_seeds() -> None:
    args = _bf16(64, 83), _bf16(64, 83), _bf16(83, 64), torch.zeros(64, 64)
    with gb300_target():
        spec = cpu_bind(
            helion.kernel(product, backend="cute", static_shapes=True), args
        ).config_spec
        facts = spec.cute_mma_dag_facts
        (loop,) = [axis for axis in facts.axes if axis.partial]
        assert dag.mma_dag_seed_ladder(loop) == [16, 32, 64, 128]


def test_a_pass_that_cannot_mask_a_computed_factor_is_refused() -> None:
    args = _bf16(64, 40), _bf16(64, 40), _bf16(40, 64), torch.zeros(64, 64)
    config = {
        "block_sizes": [32, 32, 16],
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": 4,
    }
    with gb300_target():
        kernel = helion.kernel(product, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        bound.to_code(spec.normalized_config(helion.Config.from_dict(config)))
        config["cute_mma_dag_derived"] = "pass"
        with pytest.raises(InvalidConfig, match="'pass' route does not"):
            spec.normalized_config(helion.Config.from_dict(config))


def columns(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for m in hl.tile(a.size(0)):
        for n in hl.tile(b.size(1)):
            out[m, n] = hl.dot(a[m, :], b[:, n], out_dtype=torch.float32)


def test_whole_trips_of_eight_columns_release_their_slots() -> None:
    """No block of 16 or more divides 40, one of 8 does."""
    args = _bf16(64, 64), _bf16(40, 64).T, torch.empty(64, 40)
    config = {
        "block_sizes": [64, 8],
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": 4,
        "cute_mma_dag_stages": 2,
        "cute_mma_dag_slot_release": "mbarrier",
    }
    with gb300_target():
        kernel = helion.kernel(columns, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, args)
        spec = bound.config_spec
        code = bound.to_code(spec.normalized_config(helion.Config.from_dict(config)))
    assert "mbarrier_arrive(md_empty" in code


def summed_products(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """A sum of ten products, read transposed alone."""
    for n in hl.tile(out.size(0)):
        acc = hl.zeros([n, out.size(1)], dtype=torch.float32)
        for m in hl.tile(a.size(1)):
            p0 = hl.dot(a[0, m, :], b[0, n, :].T, out_dtype=torch.float32)
            p1 = hl.dot(a[1, m, :], b[1, n, :].T, out_dtype=torch.float32)
            p2 = hl.dot(a[2, m, :], b[2, n, :].T, out_dtype=torch.float32)
            p3 = hl.dot(a[3, m, :], b[3, n, :].T, out_dtype=torch.float32)
            p4 = hl.dot(a[4, m, :], b[4, n, :].T, out_dtype=torch.float32)
            p5 = hl.dot(a[5, m, :], b[5, n, :].T, out_dtype=torch.float32)
            p6 = hl.dot(a[6, m, :], b[6, n, :].T, out_dtype=torch.float32)
            p7 = hl.dot(a[7, m, :], b[7, n, :].T, out_dtype=torch.float32)
            p8 = hl.dot(a[8, m, :], b[8, n, :].T, out_dtype=torch.float32)
            p9 = hl.dot(a[9, m, :], b[9, n, :].T, out_dtype=torch.float32)
            total = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            acc = hl.dot(total.to(a.dtype).T, a[0, m, :], acc=acc)
        out[n, :] = acc


def test_products_of_one_sum_are_asked_once_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = []
    real = dag._Matcher.partners_read_transposed
    monkeypatch.setattr(
        dag._Matcher,
        "partners_read_transposed",
        lambda self, node: asked.append(node) or real(self, node),
    )
    args = _bf16(10, 64, 64), _bf16(10, 64, 64), torch.empty(64, 64)
    with gb300_target():
        kernel = helion.kernel(summed_products, backend="cute", static_shapes=True)
        cpu_bind(kernel, args)
    # (Once for each product that the matcher comes to, and it comes to ten.)
    assert 0 < len(asked) <= 10 * 11


def one_place(
    q: torch.Tensor, v: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
) -> None:
    for i in hl.tile(q.size(0)):
        cross = hl.dot(q[i, :], v[:, :].T, out_dtype=torch.float32)
        hl.store(out, [rows[i]], cross.amin(-1))


def test_an_index_past_the_only_element_writes_nothing() -> None:
    rows = torch.arange(32, dtype=torch.int32)
    with gb300_target():
        kernel = helion.kernel(one_place, backend="cute", static_shapes=True)
        bound = cpu_bind(kernel, (_bf16(32, 64), _bf16(64, 64), rows, torch.empty(1)))
        config = {"block_sizes": [16], "cute_mma_dag": "warp"}
        spec = bound.config_spec
        code = bound.to_code(spec.normalized_config(helion.Config.from_dict(config)))
    assert re.search(r"^ *if md_gi\w* < 1:$", code, re.MULTILINE)
    # (Nor does an index below it address what lies ahead of the tensor.)
    stores = [line for line in code.splitlines() if ".store(" in line or "stg" in line]
    assert stores and not any("md_gi" in line for line in stores)
