"""The packed layout of the exact fp32 SIMT GEMM (``simt_gemm_packed.py``).

The generated programs run thread by thread on the CPU
(``helion._testing.cute_simt_gemm_model``), on operands of small integers, so
a right result is an equal one.
"""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.simt_gemm_packed import _NAMES
from helion._compiler.cute.simt_gemm_packed import OperandTile
from helion._compiler.cute.simt_gemm_packed import PackedGemm
from helion._compiler.cute.simt_gemm_packed import packed_block
from helion._compiler.cute.simt_gemm_packed import packed_gemm
from helion._compiler.cute.simt_gemm_packed import step_range
from helion._testing import import_example
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_simt_gemm_model import run_packed_gemm
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _partial_products(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """One product for each 64 k steps, its bias added in the epilogue."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n, helion.cdiv(k, 64)), device=a.device, dtype=a.dtype)
    for tile_m, tile_n, outer in hl.tile([m, n, k], block_size=[None, None, 64]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(outer.begin, outer.end):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n, outer.id] = 2 * acc + 1
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _product_from_column_one(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Columns 1 to n of a tile of 32, zeros where they would pass column n."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([0, 1], [m, n + 1], block_size=[None, 32]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        if tile_n.begin + 32 <= n:
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n.index - 1] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _product_before_its_operand(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Columns -1 to n - 2 of the product of k steps -1 to k - 2."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([0, -1], [m, n - 1]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(-1, k - 1):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n.index + 1] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _product_from_step_one(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(1, k + 1):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _product_twice(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((2, m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        for i in hl.grid(2):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[i, tile_m, tile_n] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _product_of_packed_names(
    _cute_simt_gemm_runtime: torch.Tensor, packed: torch.Tensor
) -> torch.Tensor:
    """Arguments and values with the names that a program would give its own."""
    m, packed_end = _cute_simt_gemm_runtime.shape
    _, n = packed.shape
    out = torch.empty((m, n), device=packed.device, dtype=packed.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        packed_1_acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(packed_end):
            packed_1_acc = torch.addmm(
                packed_1_acc,
                _cute_simt_gemm_runtime[tile_m, tile_k],
                packed[tile_k, tile_n],
            )
        out[tile_m, tile_n] = packed_1_acc
    return out


#: The orders in which copies and threads of a CTA can get there.
_ORDERS = (
    {"late_copies": False},
    {"late_copies": True},
    {"late_copies": False, "last_thread_first": True},
)


def _operand(rows: int, columns: int, storage: str) -> torch.Tensor:
    """A matrix of small integers in one of the storage orders."""
    generator = torch.Generator().manual_seed(rows * columns)

    def values(*shape: int) -> torch.Tensor:
        return torch.randint(-7, 8, shape, generator=generator).float()

    if storage == "rows":
        return values(rows, columns)
    if storage == "columns":
        return values(columns, rows).T
    if storage == "wide rows":  # 16-byte aligned, and longer than the matrix
        return values(rows, columns + 8)[:, 4 : columns + 4]
    if storage == "unaligned":
        return values(rows * columns + 1)[1:].view(rows, columns)
    assert storage == "every other"
    return values(rows, 2 * columns)[:, ::2]


def _packed(
    bound: BoundKernel[torch.Tensor],
    *,
    tile: tuple[int, int, int],
    threads: tuple[int, int],
    groups: int = 1,
) -> helion.Config:
    default = bound.config_spec.default_config().config
    roots = len(default["block_sizes"]) - 3
    return bound.config_spec.normalized_config(
        helion.Config.from_dict(
            {
                **default,
                "block_sizes": [*tile, *default["block_sizes"][3:]],
                "num_threads": [*threads, *([0] * (roots + 1))],
                "cute_simt_mma": True,
                "cute_simt_mma_layout": "packed",
                "cute_simt_mma_k_groups": groups,
            }
        )
    )


@pytest.mark.parametrize(
    ("shape", "storage", "tile", "threads", "groups", "copies"),
    [
        # The left operand turned around in registers, the right one copied.
        ((64, 64, 128), ("rows", "rows"), (32, 32, 32), (2, 32), 1, {16}),
        ((64, 64, 64), ("rows", "rows"), (32, 32, 64), (4, 32), 4, {16}),
        # Both copied; both turned around.
        ((32, 64, 64), ("columns", "rows"), (32, 32, 32), (2, 32), 2, {16}),
        ((32, 64, 64), ("wide rows", "columns"), (32, 32, 32), (2, 32), 2, set()),
        # Rows and columns past the operands' ends, whole packets of k steps.
        ((33, 70, 36), ("rows", "columns"), (32, 32, 32), (2, 32), 1, set()),
        # Every packet of a k step or of a row partly outside: word by word.
        ((33, 70, 66), ("rows", "rows"), (32, 32, 32), (2, 32), 2, {4}),
        # No aligned packets.
        ((32, 48, 32), ("unaligned", "rows"), (32, 16, 32), (2, 16), 1, {4, 16}),
        ((32, 32, 64), ("every other", "unaligned"), (32, 32, 32), (2, 32), 2, {4}),
    ],
)
def test_packed_gemm_is_the_product_of_every_storage_order(
    shape: tuple[int, int, int],
    storage: tuple[str, str],
    tile: tuple[int, int, int],
    threads: tuple[int, int],
    groups: int,
    copies: set[int],
) -> None:
    m, n, k = shape
    a, b = _operand(m, k, storage[0]), _operand(k, n, storage[1])
    bound = cpu_bind(_product, (a, b))
    code = bound.to_code(_packed(bound, tile=tile, threads=threads, groups=groups))
    for order in _ORDERS:
        result, by_size = run_packed_gemm(code, (a, b), **order)
        assert torch.equal(result, a @ b)
        assert set(by_size) == copies


@pytest.mark.parametrize("k", [256, 200, 130])
def test_packed_gemm_over_a_tile_of_k(k: int) -> None:
    a, b = _operand(32, k, "rows"), _operand(k, 32, "rows")
    bound = cpu_bind(_partial_products, (a, b))
    code = bound.to_code(_packed(bound, tile=(32, 32, 32), threads=(2, 32), groups=2))
    result, by_size = run_packed_gemm(code, (a, b), late_copies=True)
    parts = [a[:, at : at + 64] @ b[at : at + 64] for at in range(0, k, 64)]
    assert torch.equal(result, 2 * torch.stack(parts, dim=-1) + 1)
    # 130 k steps end inside a packet of the left operand, 200 at the end of
    # one and inside a step of the loop.
    assert set(by_size) == ({4, 16} if k == 130 else {16})
    assert ("cp_async_16_zfill" in code) == (k != 256)


def test_packed_block_is_the_squarest_in_whole_packets() -> None:
    def shape(*args: int) -> tuple[int, ...] | None:
        block = packed_block(*args)
        return block and (
            block.rows,
            block.columns,
            block.row_threads,
            block.column_threads,
        )

    assert shape(64, 64, 128, 1) == (4, 8, 16, 8)
    assert shape(64, 64, 128, 2) == (8, 8, 8, 8)
    assert shape(64, 64, 128, 4) == (8, 16, 8, 4)
    assert shape(128, 128, 128, 1) == (8, 16, 16, 8)
    # 128x128 over 64 threads is a block of 256 elements, 16x16 over 128 one
    # of two, and 48 rows are no power of two of 4, 8 or 16.
    assert shape(128, 128, 64, 1) is None
    assert shape(16, 16, 128, 1) is None
    assert shape(48, 64, 128, 1) is None


@pytest.mark.parametrize("pid", ["persistent_blocked", "persistent_interleaved"])
def test_packed_gemm_in_a_persistent_launch(pid: str) -> None:
    # Two CTAs compute nine tiles.  The operands of a CTA's next tile go where
    # the finished one stands, once every thread has read its elements.
    a, b = _operand(96, 64, "rows"), _operand(64, 96, "rows")
    with patch_target_facts(num_sm=2):
        bound = cpu_bind(_product, (a, b), num_sm=2)
        config = _packed(bound, tile=(32, 32, 32), threads=(2, 32))
        code = bound.to_code(
            helion.Config.from_dict({**config.config, "pid_type": pid})
        )
        for order in _ORDERS:
            result, _by_size = run_packed_gemm(code, (a, b), **order)
            assert torch.equal(result, a @ b)


def test_packed_gemm_in_a_loop_of_its_tile() -> None:
    # The second product's operands go where the first one stands.
    a, b = _operand(32, 64, "rows"), _operand(64, 32, "rows")
    bound = cpu_bind(_product_twice, (a, b))
    code = bound.to_code(_packed(bound, tile=(32, 32, 32), threads=(2, 32)))
    assert "accumulate_products" in code
    for order in _ORDERS:
        result, _by_size = run_packed_gemm(code, (a, b), **order)
        assert torch.equal(result, torch.stack([a @ b, a @ b]))


@pytest.mark.parametrize("storage", ["rows", "columns"])
def test_packed_gemm_of_a_grid_that_starts_at_column_one(storage: str) -> None:
    # Of rows side by side no packet is aligned, and the grid's last tile ends
    # behind the operand.
    a, b = _operand(32, 64, "rows"), _operand(64, 64, storage)
    bound = cpu_bind(_product_from_column_one, (a, b))
    config = helion.Config.from_dict(
        {
            **bound.config_spec.default_config().config,
            "block_sizes": [32, 32],
            "num_threads": [2, 0],
            "cute_simt_mma": True,
            "cute_simt_mma_layout": "packed",
        }
    )
    code = bound.to_code(config)
    assert "accumulate_products" in code
    result, by_size = run_packed_gemm(code, (a, b))
    assert set(by_size) == ({4} if storage == "rows" else set())
    expected = torch.zeros(32, 64)
    expected[:, :32] = a @ b[:, 1:33]
    assert torch.equal(result, expected)


@pytest.mark.parametrize("storage", ["rows", "columns"])
def test_packed_gemm_of_a_shifted_k_loop_reads_inside_the_operands(
    storage: str,
) -> None:
    # (The model refuses a read outside an operand.)  What is outside is zero.
    a, b = _operand(32, 64, storage), _operand(64, 32, storage)
    for kernel, expected in (
        (_product_before_its_operand, a[:, :63] @ b[:63, :31]),
        (_product_from_step_one, a[:, 1:] @ b[1:]),
    ):
        bound = cpu_bind(kernel, (a, b))
        code = bound.to_code(_packed(bound, tile=(32, 32, 32), threads=(2, 32)))
        assert "accumulate_products" in code
        result, _by_size = run_packed_gemm(code, (a, b))
        if kernel is _product_before_its_operand:
            assert torch.equal(result[:, 0], torch.zeros(32))
            result = result[:, 1:]
        assert torch.equal(result, expected)


def test_packed_gemm_without_k_steps() -> None:
    # No thread waits for a copy, so none is made.
    a, b = torch.ones(32, 0), torch.ones(0, 32)
    bound = cpu_bind(_product, (a, b))
    code = bound.to_code(_packed(bound, tile=(32, 32, 32), threads=(2, 32)))
    assert "accumulate_products" in code
    result, by_size = run_packed_gemm(code, (a, b), late_copies=True)
    assert torch.equal(result, torch.zeros(32, 32)) and not by_size


def test_a_packed_program_has_names_of_its_own() -> None:
    a, b = _operand(32, 64, "rows"), _operand(64, 32, "rows")
    bound = cpu_bind(_product_of_packed_names, (a, b))
    code = bound.to_code(_packed(bound, tile=(32, 32, 32), threads=(2, 32), groups=2))
    result, _by_size = run_packed_gemm(code, (a, b))
    assert torch.equal(result, a @ b)
    # Every name that a program defines is one it has reserved.
    a, b = _operand(32, 40, "rows"), _operand(40, 32, "rows")
    bound = cpu_bind(_product, (a, b))
    code = bound.to_code(_packed(bound, tile=(32, 32, 32), threads=(2, 32), groups=2))
    defined = {
        node.id.removeprefix("packed_")
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Store)
        and node.id.startswith("packed_")
    }
    assert "smem" in defined and defined <= set(_NAMES)


def test_packed_gemm_refuses_what_it_has_no_program_for() -> None:
    bound = cpu_bind(_product, (torch.ones(64, 64), torch.ones(64, 64)))
    for tile, threads, groups, reason in (
        ((16, 16, 32), (8, 16), 1, "no register block of whole packets"),
        ((32, 32, 16), (4, 32), 2, "do not divide the packets"),
    ):
        config = _packed(bound, tile=tile, threads=threads, groups=groups)
        with pytest.raises(exc.BackendUnsupported, match=reason):
            bound.to_code(config)


def _gemm(
    m: int, n: int, bk: int, threads: int, groups: int, *, k_contiguous: bool = True
) -> PackedGemm | str:
    """The program of a GEMM whose operands have both that storage order."""

    def operand(extent: int) -> OperandTile:
        return OperandTile(
            access=lambda row, k: f"x[{row}, {k}]",
            strides=(None, 1) if k_contiguous else (1, None),
            extent=extent,
            offset_var="offset",
            row_tests=(),
            k_contiguous=k_contiguous,
            whole_packets=True,
        )

    return packed_gemm(
        lhs=operand(m),
        rhs=operand(n),
        bk=bk,
        steps=step_range((0, 64), whole=True, some=True),
        k_tests=(),
        total_threads=threads,
        groups=groups,
        shared_capacity=232448,
    )


def test_a_packed_program_fits_the_threads_and_the_shared_memory() -> None:
    assert isinstance(_gemm(128, 128, 32, 128, 1), PackedGemm)
    # Eight threads would hold two blocks of 4x4 elements at once.
    assert _gemm(4, 256, 32, 8, 1) == (
        "a thread turns 64 blocks of an operand around during 32 k steps"
    )
    # Four finished tiles of 128x128.
    assert _gemm(128, 128, 64, 512, 4) == (
        "its tiles take 262144 bytes of shared memory, and a CTA has 232448"
    )


def test_packed_layout_is_an_option_from_sm_100_on() -> None:
    args = (torch.ones(256, 256), torch.ones(256, 256))
    new = cpu_bind(_product, args)
    old = cpu_bind(_product, args, capability=(9, 0))
    packed = _packed(new, tile=(64, 64, 64), threads=(2, 64), groups=4).config
    with pytest.raises(exc.InvalidConfig, match="cute_simt_mma_layout must be one of"):
        old.config_spec.normalize(dict(packed))
    repaired = dict(packed)
    old.config_spec.normalize(repaired, _fix_invalid=True)
    assert repaired["cute_simt_mma_layout"] == "blocked"
    for groups in (3, 2.0, True):
        config = {**packed, "cute_simt_mma_k_groups": groups}
        with pytest.raises(exc.InvalidConfig, match="k_groups must be one of"):
            new.config_spec.normalize(dict(config))
        new.config_spec.normalize(config, _fix_invalid=True)
        assert config["cute_simt_mma_k_groups"] is 1  # noqa: F632 - an int
    # A config from before the option has one group, and the layout it names.
    before = {k: v for k, v in packed.items() if k != "cute_simt_mma_k_groups"}
    before["cute_simt_mma_layout"] = "blocked"
    before["block_sizes"], before["num_threads"] = [64, 64, 16], [16, 16, 0]
    code = new.to_code(helion.Config.from_dict(before))
    assert "cute.math.fma(" in code and "accumulate_products" not in code


def _seeds(
    shape: tuple[int, int, int], kernel: helion.Kernel = _product
) -> tuple[BoundKernel[torch.Tensor], list[helion.Config], list[helion.Config]]:
    """The compiler's seeds and leads for an ``m x n x k`` product on a B200."""
    m, n, k = shape
    bound = cpu_bind(kernel, (torch.empty(m, k), torch.empty(k, n)))
    spec = bound.config_spec
    return bound, spec.compiler_seed_configs, spec.autotuner_lead_seeds


@pytest.mark.parametrize(
    ("shape", "tile", "threads", "groups"),
    [
        # 1,024 CTAs on 148 SMs are seven waves, six of them full.
        ((2048, 2048, 2048), [64, 64, 64], [2, 64], 2),
        # Twice the tile where the last of many waves does not matter.
        ((4096, 4096, 256), [64, 128, 32], [1, 128], 1),
        # Smaller tiles, for more CTAs than SMs, or for a narrow output.
        ((256, 256, 256), [16, 32, 64], [2, 32], 4),
        ((16, 512, 4096), [16, 32, 64], [2, 32], 4),
    ],
)
def test_packed_lead_seed_fills_the_device(
    shape: tuple[int, int, int], tile: list[int], threads: list[int], groups: int
) -> None:
    _bound, seeds, (lead,) = _seeds(shape)
    assert lead == seeds[0]
    assert lead.block_sizes == tile
    assert lead.num_threads == [*threads, 0]
    assert lead.config["cute_simt_mma_k_groups"] == groups
    assert 1 <= len(seeds) <= 5
    assert {seed.config["cute_simt_mma_layout"] for seed in seeds} == {"packed"}


def test_every_packed_seed_has_a_program() -> None:
    # 100x700: tiles past both ends, and of every shape that is seeded.
    a, b = _operand(100, 300, "rows"), _operand(300, 700, "rows")
    bound = cpu_bind(_product, (a, b))
    seeds = bound.config_spec.compiler_seed_configs
    assert len({tuple(seed.block_sizes[:2]) for seed in seeds}) == 5
    assert "accumulate_products" in bound.to_code(seeds[-1])
    for seed in seeds:
        for k_contiguous in (False, True):
            _assert_has_a_program(seed, k_contiguous=k_contiguous)


def _assert_has_a_program(seed: helion.Config, *, k_contiguous: bool) -> None:
    """By the planner that the lowering asks."""
    bm, bn, bk = seed.block_sizes[:3]
    threads = math.prod(count for count in seed.num_threads[:2])
    groups = seed.config["cute_simt_mma_k_groups"]
    assert isinstance(groups, int)
    program = _gemm(bm, bn, bk, threads, groups, k_contiguous=k_contiguous)
    assert isinstance(program, PackedGemm), program


def test_packed_seeds_of_a_split_k_size_the_split() -> None:
    kernel = helion.kernel(
        import_example("split_k_barrier").split_k_matmul.fn,
        backend="cute",
        static_shapes=True,
        dot_precision="ieee",
    )
    bound, seeds, (lead,) = _seeds((128, 128, 16384), kernel)
    # Four tiles for each of 32 splits are a wave of 148 SMs, and the
    # reducer's 8x16 tiles are another.
    assert lead.block_sizes == [64, 64, 64, 8, 16]
    assert lead.config["split_k"] == 32
    assert "accumulate_products" in bound.to_code(lead)
    # Without a k step there is nothing to split.
    _bound, seeds, _leads = _seeds((128, 128, 0), kernel)
    assert seeds
    # The smallest split of a short K leaves tiles of 32 k steps: no seed has
    # a deeper step, which would have no program.
    bound, seeds, _leads = _seeds((128, 128, 512), kernel)
    assert {seed.block_sizes[2] for seed in seeds} == {16, 32}
    for seed in seeds:
        _assert_has_a_program(seed, k_contiguous=True)


def test_a_dynamic_output_has_packed_seeds_and_no_lead() -> None:
    kernel = helion.kernel(
        _product.fn, backend="cute", static_shapes=False, dot_precision="ieee"
    )
    _bound, seeds, leads = _seeds((2048, 2048, 2048), kernel)
    assert seeds and leads == []
    assert {seed.config["cute_simt_mma_layout"] for seed in seeds} == {"packed"}
