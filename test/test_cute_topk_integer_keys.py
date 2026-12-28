"""Register top-k over integers: every bit of an int32 or int64 value orders the row,
and the ends of the type's range come back as they are."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import pairwise
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion.exc import BackendUnsupported
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipIfRefEagerMark("reads generated code")]

ROWS, WIDTH, K = 96, 50, 9


def merged(
    page: torch.Tensor, score: torch.Tensor, best: torch.Tensor, largest: hl.constexpr
) -> None:
    """The ``K`` extreme pairs of a score and a page, compared as one int64 key."""
    for r in hl.tile(page.size(0)):
        low = page[r, :].to(torch.int64) & 0xFFFFFFFF
        key = (score[r, :].to(torch.int64) << 32) | low
        best[r, :] = torch.topk(key, best.size(1), dim=-1, largest=largest).values


def ranked(
    page: torch.Tensor,
    score: torch.Tensor,
    best: torch.Tensor,
    ids: torch.Tensor,
    pages: torch.Tensor,
    largest: hl.constexpr,
) -> None:
    """The extreme scores with their columns, and what another tensor holds there."""
    for r in hl.tile(page.size(0)):
        values, at = torch.topk(score[r, :] ^ 5, best.size(1), dim=-1, largest=largest)
        best[r, :] = values
        ids[r, :] = at.to(torch.int32)
        pages[r, :] = torch.gather(page[r, :], 1, at)


def direct(
    page: torch.Tensor,
    score: torch.Tensor,
    best: torch.Tensor,
    ids: torch.Tensor,
    pages: torch.Tensor,
    largest: hl.constexpr,
) -> None:
    """``ranked`` for the scores as they are in memory."""
    for r in hl.tile(page.size(0)):
        values, at = torch.topk(score[r, :], best.size(1), dim=-1, largest=largest)
        best[r, :] = values
        ids[r, :] = at.to(torch.int32)
        pages[r, :] = torch.gather(page[r, :], 1, at)


def extremes(
    page: torch.Tensor, score: torch.Tensor, best: torch.Tensor, largest: hl.constexpr
) -> None:
    """The extreme int64 values of a row in memory."""
    for r in hl.tile(score.size(0)):
        best[r, :] = torch.topk(
            score[r, :], best.size(1), dim=-1, largest=largest
        ).values


def in_order(
    page: torch.Tensor, score: torch.Tensor, best: torch.Tensor, largest: hl.constexpr
) -> None:
    """All of them."""
    for r in hl.tile(score.size(0)):
        best[r, :] = torch.sort(score[r, :], dim=-1, descending=largest).values


KERNELS = {
    "merged": merged,
    "ranked": ranked,
    "direct": direct,
    "extremes": extremes,
    "in_order": in_order,
}
# (These have the columns too.)
COLUMNS = ("ranked", "direct")


def _args(name: str, largest: bool, device: str | torch.device) -> tuple[object, ...]:
    generator = torch.Generator(device).manual_seed(0)
    shape = ROWS, WIDTH
    page = torch.randint(0, 1000, shape, generator=generator, device=device).int()
    # (Different scores in a row, so that eager names the same columns.)
    score = torch.rand(shape, generator=generator, device=device).argsort(-1).int()
    score = (score - WIDTH // 2) * 80_000_000
    ends = torch.iinfo(torch.int32)
    if name in ("extremes", "in_order"):
        score, ends = score.to(torch.int64) << 32, torch.iinfo(torch.int64)
    # The ends of the type, both in some rows.
    score[::3, 7], score[::2, 11] = ends.min, ends.max
    if name == "ranked":
        score ^= 5
    if name in COLUMNS:
        outputs = [torch.zeros(ROWS, K, dtype=torch.int32, device=device)] * 3
    else:
        width = WIDTH if name == "in_order" else K
        outputs = [torch.zeros(ROWS, width, dtype=torch.int64, device=device)]
    return page, score, *(tensor.clone() for tensor in outputs), largest


def _bind(name: str, args: tuple[object, ...], device: str) -> BoundKernel:
    made = helion.kernel(KERNELS[name], backend="cute", static_shapes=True)
    return cpu_bind(made, args) if device == "cpu" else made.bind(args)


@pytest.mark.parametrize("name", list(KERNELS))
def test_takes_the_register_selection(name: str) -> None:
    bound = _bind(name, _args(name, True, "cpu"), "cpu")
    spec = bound.config_spec
    assert spec.cute_topk_search_enabled
    code = bound.to_code(spec.default_config())
    assert "topk_keys = cute.make_rmem_tensor(" in code


@pytest.mark.parametrize("width", [128, 256])
def test_a_wide_sort_keeps_its_loop(width: int) -> None:
    score = torch.zeros(8, width, dtype=torch.int64)
    args = score.int(), score, score.clone(), False
    bound = _bind("in_order", args, "cpu")
    spec = bound.config_spec
    assert spec.cute_topk_search_enabled == (width == 128)
    code = bound.to_code(spec.default_config())
    assert ("topk_keys" in code) == (width == 128)
    assert ("sort_rank" in code) == (width == 256)


@pytest.mark.parametrize(
    "n,k,fits",
    [
        (1024, 128, True),
        (2049, 128, False),
        (4096, 128, False),
        (8192, 16, True),
        (32768, 16, False),
    ],
)
def test_a_network_that_compiles_for_minutes_is_none(
    n: int, k: int, fits: bool
) -> None:
    score = torch.zeros(4, n, dtype=torch.int64)
    args = score.int(), score, torch.zeros(4, k, dtype=torch.int64), True
    spec = _bind("extremes", args, "cpu").config_spec
    assert spec.cute_topk_search_enabled == fits


def as_numbers(page: torch.Tensor, out: torch.Tensor, ids: torch.Tensor) -> None:
    for r in hl.tile(page.size(0)):
        numbers = page[r, :].to(torch.float32)
        out[r, :], at = torch.topk(numbers, out.size(1), dim=-1)
        ids[r, :] = at.to(torch.int32)


def doubled(page: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(page.size(0)):
        numbers = page[r, :].to(torch.bfloat16) * 2.0
        out[r, :] = torch.topk(numbers, out.size(1), dim=-1).values


@pytest.mark.parametrize("integers", [False, True])
def test_a_search_gives_no_lane_more_keys_than_that(integers: bool) -> None:
    page = torch.zeros(4, 32768, dtype=torch.int32)
    if integers:
        score = page.to(torch.int64)
        args = page, score, torch.zeros(4, 1, dtype=torch.int64), True
        spec = _bind("extremes", args, "cpu").config_spec
    else:
        made = helion.kernel(doubled, backend="cute", static_shapes=True)
        out = torch.zeros(4, 1, dtype=torch.bfloat16)
        spec = cpu_bind(made, (page, out)).config_spec
    assert spec.cute_topk_choices["cute_topk_lanes_per_row"] == (16, 8, 32)
    seeds = spec.compiler_seed_configs
    lanes = {seed.config.get("cute_topk_lanes_per_row", 16) for seed in seeds}
    # (With 16 where the device has more registers.)
    assert {8, 32} <= lanes <= {8, 16, 32}


def test_numbers_made_of_integers() -> None:
    """Nothing else takes a row that is integers but for its type."""
    made = helion.kernel(as_numbers, backend="cute", static_shapes=True)
    page = torch.zeros(8, 256, dtype=torch.int32)
    out = torch.zeros(8, 128)
    bound = cpu_bind(made, (page, out, out.int()))
    assert "topk_keys" in bound.to_code(bound.config_spec.default_config())
    out = torch.zeros(8, 129)
    with pytest.raises(BackendUnsupported, match="torch.topk input"):
        cpu_bind(made, (page, out, out.int())).to_code(helion.Config(block_sizes=[1]))


def two_rows(page: torch.Tensor, score: torch.Tensor, out: torch.Tensor) -> None:
    """A row of integers ahead of the row of numbers that is ranked."""
    for r in hl.tile(page.size(0)):
        pages = page[r, :]
        _, at = torch.topk(score[r, :], out.size(1), dim=-1)
        out[r, :] = torch.gather(pages, 1, at)


def test_a_row_of_integers_leaves_the_ranked_row_its_direct_loads() -> None:
    page = torch.zeros(8, 64, dtype=torch.int32)
    score = torch.zeros(8, 64, dtype=torch.bfloat16)
    made = helion.kernel(two_rows, backend="cute", static_shapes=True)
    bound = cpu_bind(made, (page, score, torch.zeros(8, 4, dtype=torch.int32)))
    code = bound.to_code(bound.config_spec.default_config())
    assert "cute.recast_ptr(score.iterator, dtype=cutlass.Uint16)" in code


@skipIfNotCUDA()
@pytest.mark.cuda
@pytest.mark.parametrize(
    "name,largest,layout",
    # Every kernel in both directions, and with the selected keys in every lane or
    # split among them.
    pairwise(
        name=list(KERNELS),
        largest=[False, True],
        layout=["replicated", "distributed"],
    ),
)
def test_values_and_columns(name: str, largest: bool, layout: str) -> None:
    args, want = _args(name, largest, DEVICE), _args(name, largest, DEVICE)
    helion.kernel(KERNELS[name], ref_mode=helion.RefMode.EAGER)(*want)
    bound = _bind(name, args, "cuda")
    spec = bound.config_spec
    for tensor in args[2:-1]:
        assert isinstance(tensor, torch.Tensor)
        tensor.fill_(-7)
    config = spec.default_config()
    config.config["cute_topk_selection_layout"] = layout
    bound.compile_config(spec.normalized_config(config))(*args)
    for mine, reference in zip(args[2:-1], want[2:-1], strict=True):
        assert torch.equal(mine, reference)
