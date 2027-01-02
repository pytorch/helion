"""The persistent grouped GEMM example reaches the tcgen05 grouped family.

``examples.grouped_gemm.grouped_gemm_jagged_persistent`` hand-rolls its tile
scheduler: ``hl.grid`` workers, an ``hl.grid`` over the groups and one over
each group's tiles, and row/column indices built with ``hl.arange`` from
``register_block_size`` blocks under data-dependent branches.  No CuTe MMA
family lowers that structure directly (the collective marker needs grid
tiles, the tcgen05 planner ``hl.tile`` tiles); the segmented-matmul
normalization (``cute_segmented_matmul_tiling``, proposed automatically under
autotuning) recognises the schedule as the per-group tile loop it spells out
and emits the segment tile space ``grouped_gemm_jagged`` gets, which the
tcgen05 grouped scheduler takes over.  The refusal cases pin the proof: a
schedule that skips a tile, a wider row mask, a changed store value or a
dropped column mask keep the original program, while the column-fastest
linearization, a commuted tile index and a constant worker count are the
same schedule.  So does a schedule that reads a prelude name at a value the
prelude or a loop rebinds afterwards, and a schedule in one of the forms
beyond the strided worklist whose offsets are wider than the row indices.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING

from benchmarks.cute.matmul_sweep import _group_rows
import pytest
import torch
from torch._inductor.codecache import PyCodeCache

from test._cute_grouped_gemm_split_sizes import _selected_config
from test.cute_population_contracts import tcgen05_mma_support
from test.test_cute_shared_rhs_grouped import _plans

import helion
from helion._compiler.cute.cute_mma import analyze_tcgen05_grouped_worklist
from helion._compiler.cute.grouped_row_union import CONFIG_KEY
from helion._compiler.cute.grouped_row_union import PAIRED_CLC
from helion._compiler.cute.grouped_row_union import ArangeRows
from helion._compiler.cute.grouped_row_union import GroupedRowUnionPlan
from helion._compiler.cute.grouped_row_union import carrier_schedule
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing.cute_codegen import compile_reference
from helion._testing.cute_codegen import reference_host_function
from helion._testing.cute_codegen import run_cpu_reference
from helion._testing.cute_device_layout import device_layout_table
from helion._testing.cute_structural_kernels import _offset_mm

_examples_grouped_gemm = import_example("grouped_gemm")
grouped_gemm_jagged = _examples_grouped_gemm.grouped_gemm_jagged
grouped_gemm_jagged_persistent = _examples_grouped_gemm.grouped_gemm_jagged_persistent

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


# (total_M, N, K, groups): the sweep's ``groupedp`` cell and the example's
# own ``main()`` shapes.
SWEEP_CELL = (8192, 4096, 4096, 8)
EXAMPLE = (640, 128, 256, 4)
# Tensors whose element counts an int16 index type reaches.
NARROW = (64, 64, 64, 3)


@pytest.fixture(autouse=True)
def _cpu_only(request: pytest.FixtureRequest) -> Generator[None, None, None]:
    if request.node.get_closest_marker("cuda"):
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        yield
    torch.set_num_threads(previous)


def _args(
    shape: tuple[int, int, int, int], offsets_dtype: torch.dtype = torch.int32
) -> tuple[torch.Tensor, ...]:
    total_m, n, k, groups = shape
    offsets = [0]
    for rows in _group_rows(total_m, groups, seed=groups):
        offsets.append(offsets[-1] + rows)
    assert offsets[-1] == total_m
    return (
        torch.empty(total_m, k, dtype=torch.bfloat16),
        torch.empty(k, n, dtype=torch.bfloat16),
        torch.tensor(offsets, dtype=offsets_dtype),
    )


def _bind(
    fn: Callable[..., object], args: tuple[torch.Tensor, ...], **settings: object
) -> BoundKernel:
    """Bind on the modelled B200 (the module fixture holds the target)."""
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        **settings,
    )
    return kernel._bind_isolated(args)


def _root_loop(bound: BoundKernel) -> ast.For:
    host = bound.host_function
    assert host is not None
    return next(statement for statement in host.body if isinstance(statement, ast.For))


def test_persistent_example_binds_on_the_modelled_b200() -> None:
    # The body calls ``helion.runtime.get_num_sm`` on the host; the modelled
    # target answers it with a plain probe, not a MagicMock the type
    # propagator mistakes for a device-only API function.
    args = _args(EXAMPLE)
    bound = _bind(grouped_gemm_jagged_persistent.fn, args)
    code = bound.to_code(bound.config_spec.default_config())
    assert "helion.runtime.get_num_sm(" in code
    loop = _root_loop(bound)
    assert isinstance(loop.target, ast.Name) and loop.target.id == "worker_id"


@pytest.mark.parametrize("shape", [SWEEP_CELL, EXAMPLE], ids=["sweep_g8", "example_g4"])
def test_persistent_example_reaches_the_grouped_tcgen05_family(
    shape: tuple[int, int, int, int],
) -> None:
    args = _args(shape)
    bound = _bind(
        grouped_gemm_jagged_persistent.fn, args, cute_segmented_matmul_tiling=True
    )
    config = _selected_config(64)
    persistent = bound.to_code(config)
    jagged = _bind(grouped_gemm_jagged.fn, args, cute_segmented_matmul_tiling=True)
    reference = jagged.to_code(config)
    spec = bound.config_spec
    assert spec.tcgen05.search_enabled
    assert bound.host_function is not None
    (fact,) = spec.matmul_facts
    analysis = analyze_tcgen05_grouped_worklist(
        bound.env, bound.host_function.device_ir, fact
    )
    assert analysis is not None
    assert analysis.seed_facts.groups_hint == shape[3]
    assert analysis.seed_facts.packed_m_hint == shape[0]
    assert any(
        seed.config.get("tcgen05_grouped_mode") == "worklist_nm"
        for seed in spec.compiler_seed_configs
    )
    # The schedule and its schedule-only registrations are gone from the program.
    loop = _root_loop(bound)
    assert isinstance(loop.target, ast.Tuple)
    source = "\n".join(ast.unparse(statement) for statement in bound.host_function.body)
    assert "register_block_size" not in source
    assert "register_tunable" not in source
    assert "arange" not in source
    # The same tcgen05 grouped program as the per-group tile loop's, whose
    # output is ``torch.empty``: this one's is ``torch.zeros``, and its
    # kernel zeroes the rows no group covers in the fill's place.
    assert "cute.gemm(" in persistent
    plans = _plans(persistent)
    assert plans[0].pop("zero_uncovered_rows") is True
    assert plans == _plans(reference)
    assert "_helion_zero_fill" not in persistent


_SOURCE = textwrap.dedent(inspect.getsource(grouped_gemm_jagged_persistent.fn))
_SOURCE = _SOURCE[_SOURCE.index("def ") :]

# (replacements, rewritten): schedule variants of the live persistent example
# (stepped ``hl.grid`` + ``group_m`` L2 swizzle). Each case isolates one
# distinct admission or rejection check (worker count, group_m form, swizzle
# arithmetic, keyword step, tile coverage, non-positive group_m, masks, store,
# a prelude tile count of a name that the prelude or a loop rebinds afterwards).
_VARIANTS = {
    "constant_worker_count": (
        (("helion.runtime.get_num_sm(A_packed.device)", "8"),),
        True,
    ),
    "constant_group_m": (
        (
            (
                'hl.register_tunable(\n        "group_m", helion.autotuner.PowerOfTwoFragment(1, 16, 8)\n    )',
                "8",
            ),
        ),
        True,
    ),
    "modulo_swizzle_row": (
        (
            (
                "pid_in_group - n_tile_idx * group_size_m",
                "pid_in_group % group_size_m",
            ),
        ),
        True,
    ),
    "keyword_step_grid": (
        (
            (
                "hl.grid(worker_id, num_group_tiles, num_workers)",
                "hl.grid(worker_id, num_group_tiles, step=num_workers)",
            ),
        ),
        True,
    ),
    "skips_a_tile": (
        (
            (
                "hl.grid(worker_id, num_group_tiles, num_workers)",
                "hl.grid(worker_id + 1, num_group_tiles, num_workers)",
            ),
        ),
        False,
    ),
    "zero_group_m_tunable": (
        (
            (
                "helion.autotuner.PowerOfTwoFragment(1, 16, 8)",
                "helion.autotuner.IntegerFragment(0, 16, 8)",
            ),
        ),
        False,
    ),
    # The count is of 32 columns: the source visits one column of 32-wide
    # tiles, whatever B's width.
    "tile_count_of_a_rebound_name": (
        (
            (
                "    K2, N = B.shape\n",
                (
                    "    N = 32\n"
                    "    num_n_tiles = helion.cdiv(N, BLOCK_N)\n"
                    "    K2, N = B.shape\n"
                ),
            ),
            (
                "    num_n_tiles = helion.cdiv(N, BLOCK_N)\n    num_pid_in_group",
                "    num_pid_in_group",
            ),
        ),
        False,
    ),
    # The count is of 32 columns here too: the loop's ``width = N`` comes
    # after the prelude counted the column tiles.
    "tile_count_of_a_name_a_loop_rebinds": (
        (
            (
                "    num_n_tiles = helion.cdiv(N, BLOCK_N)\n",
                "    width = 32\n    num_n_tiles = helion.cdiv(width, BLOCK_N)\n",
            ),
            (
                "                num_m_tiles = (m_size + BLOCK_M - 1) // BLOCK_M\n",
                (
                    "                num_m_tiles = (m_size + BLOCK_M - 1) // BLOCK_M\n"
                    "                width = N\n"
                ),
            ),
            ("cols_valid = col_idx < N", "cols_valid = col_idx < width"),
        ),
        False,
    ),
    "wider_row_mask": ((("row_idx < group_end", "row_idx < group_end + 1"),), False),
    "scaled_store": ((("acc.to(out.dtype)", "(acc * 2).to(out.dtype)"),), False),
    "row_mask_only_store": (
        (("extra_mask=valid_2d", "extra_mask=rows_valid[:, None]"),),
        False,
    ),
}


_STRIDED_SOURCE = textwrap.dedent(
    """\
    def grouped_gemm_jagged_persistent(
        A_packed: torch.Tensor,
        B: torch.Tensor,
        group_offsets: torch.Tensor,
    ) -> torch.Tensor:
        num_workers = helion.runtime.get_num_sm(A_packed.device)
        BLOCK_M = hl.register_block_size(32, 128)
        BLOCK_N = hl.register_block_size(32, 128)
        total_M, K = A_packed.shape
        K2, N = B.shape
        assert K == K2
        out = torch.zeros(
            total_M,
            N,
            dtype=torch.promote_types(A_packed.dtype, B.dtype),
            device=A_packed.device,
        )
        G = group_offsets.size(0) - 1
        for worker_id in hl.grid(num_workers):
            for g in hl.grid(G):
                group_start = group_offsets[g]
                group_end = group_offsets[g + 1]
                m_size = group_end - group_start
                if m_size > 0:
                    num_m_tiles = (m_size + BLOCK_M - 1) // BLOCK_M
                    num_n_tiles = (N + BLOCK_N - 1) // BLOCK_N
                    num_group_tiles = num_m_tiles * num_n_tiles
                    for local_tile in hl.grid(num_group_tiles):
                        tile_in_group = local_tile * num_workers + worker_id
                        if tile_in_group < num_group_tiles:
                            m_tile_idx = tile_in_group % num_m_tiles
                            n_tile_idx = tile_in_group // num_m_tiles
                            base_row = group_start + m_tile_idx * BLOCK_M
                            base_col = n_tile_idx * BLOCK_N
                            row_idx = base_row + hl.arange(BLOCK_M)
                            col_idx = base_col + hl.arange(BLOCK_N)
                            rows_valid = row_idx < group_end
                            cols_valid = col_idx < N
                            acc = hl.zeros([BLOCK_M, BLOCK_N], dtype=torch.float32)
                            for k_tile in hl.tile(K):
                                k_idx = k_tile.index
                                a_blk = hl.load(
                                    A_packed,
                                    [row_idx, k_idx],
                                    extra_mask=rows_valid[:, None],
                                )
                                b_blk = hl.load(
                                    B,
                                    [k_idx, col_idx],
                                    extra_mask=cols_valid[None, :],
                                )
                                acc = torch.addmm(acc, a_blk, b_blk)
                            valid_2d = rows_valid[:, None] & cols_valid[None, :]
                            hl.store(
                                out,
                                [row_idx, col_idx],
                                acc.to(out.dtype),
                                extra_mask=valid_2d,
                            )
        return out
    """
)

# (replacements, rewritten): classic strided 1-arg ``hl.grid`` + guard variants.
_STRIDED_VARIANTS = {
    "row_fastest": ((), True),
    "column_fastest": (
        (
            ("tile_in_group % num_m_tiles", "tile_in_group // num_n_tiles"),
            ("tile_in_group // num_m_tiles", "tile_in_group % num_n_tiles"),
        ),
        True,
    ),
    "commuted_tile_index": (
        (
            (
                "local_tile * num_workers + worker_id",
                "worker_id + num_workers * local_tile",
            ),
        ),
        True,
    ),
    "skips_a_tile": (
        (
            (
                "local_tile * num_workers + worker_id",
                "local_tile * num_workers + worker_id + 1",
            ),
        ),
        False,
    ),
    # The mask keeps 32 columns: ``n_cols`` was bound before ``N`` became
    # B's width.
    "mask_bound_of_a_rebound_name": (
        (
            (
                "    K2, N = B.shape\n",
                "    N = 32\n    n_cols = N\n    K2, N = B.shape\n",
            ),
            ("cols_valid = col_idx < N", "cols_valid = col_idx < n_cols"),
        ),
        False,
    ),
    # The mask keeps 32 columns: ``n_cols`` was bound to the prelude's
    # ``width``, which the loop rebinds.
    "mask_bound_of_a_name_a_loop_rebinds": (
        (
            (
                "    G = group_offsets.size(0) - 1\n",
                (
                    "    G = group_offsets.size(0) - 1\n"
                    "    width = 32\n"
                    "    n_cols = width\n"
                ),
            ),
            (
                "                num_m_tiles = (m_size + BLOCK_M - 1) // BLOCK_M\n",
                (
                    "                num_m_tiles = (m_size + BLOCK_M - 1) // BLOCK_M\n"
                    "                width = N\n"
                ),
            ),
            ("cols_valid = col_idx < N", "cols_valid = col_idx < n_cols"),
        ),
        False,
    ),
    # ``N`` is rebound in a form the alias map does not read: the columns
    # tiled and masked are 32, not B's width.
    "width_rebound_by_a_tuple": (
        (("    assert K == K2\n", "    assert K == K2\n    N, K2 = 32, K\n"),),
        False,
    ),
}

# The strided source with the count of its column tiles moved to the prelude.
_PRELUDE_COUNT = (
    (
        "    G = group_offsets.size(0) - 1\n",
        (
            "    G = group_offsets.size(0) - 1\n"
            "    num_n_tiles = (N + BLOCK_N - 1) // BLOCK_N\n"
        ),
    ),
    ("                num_n_tiles = (N + BLOCK_N - 1) // BLOCK_N\n", ""),
)

# (replacements, source, offsets dtype, index dtype, rewritten).
# The strided form retains its arange width through the rewrite. Extended
# schedules and cdiv preludes still require offsets no wider than the rows.
_WIDTH_CASES = {
    "example_wide_offsets": ((), "example", torch.int64, torch.int32, False),
    "example_wide_rows": ((), "example", torch.int64, torch.int64, True),
    "example_narrow_rows": ((), "example", torch.int32, torch.int16, False),
    "strided_wide_offsets": ((), "strided", torch.int64, torch.int32, True),
    "strided_narrow_rows": ((), "strided", torch.int32, torch.int16, True),
    "strided_cdiv_wide_offsets": (
        (
            (
                "num_n_tiles = (N + BLOCK_N - 1) // BLOCK_N",
                "num_n_tiles = helion.cdiv(N, BLOCK_N)",
            ),
        ),
        "strided",
        torch.int64,
        torch.int32,
        False,
    ),
    "strided_prelude_count_wide_offsets": (
        _PRELUDE_COUNT,
        "strided",
        torch.int64,
        torch.int32,
        False,
    ),
    "strided_prelude_count": (
        _PRELUDE_COUNT,
        "strided",
        torch.int32,
        torch.int32,
        True,
    ),
}


def _run_variant(
    base_source: str,
    name: str,
    replacements: tuple[tuple[str, str], ...],
    rewritten: bool,
    tmp_path: Path,
    offsets_dtype: torch.dtype = torch.int32,
    shape: tuple[int, int, int, int] = EXAMPLE,
    **settings: object,
) -> None:
    source = base_source
    for old, new in replacements:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    # Kernels are parsed from their source file.
    path = tmp_path / f"{name}.py"
    path.write_text(
        "import helion\nimport helion.language as hl\nimport torch\n\n" + source
    )
    spec = importlib.util.spec_from_file_location(f"_persistent_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = _args(shape, offsets_dtype)
    bound = _bind(
        module.grouped_gemm_jagged_persistent,
        args,
        cute_segmented_matmul_tiling=True,
        **settings,
    )
    loop = _root_loop(bound)
    assert isinstance(loop.target, ast.Tuple) == rewritten
    assert bound.config_spec.tcgen05.search_enabled == rewritten


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_schedule_variants(variant: str, tmp_path: Path) -> None:
    replacements, rewritten = _VARIANTS[variant]
    _run_variant(_SOURCE, variant, replacements, rewritten, tmp_path)


@pytest.mark.parametrize("variant", sorted(_STRIDED_VARIANTS))
def test_strided_schedule_variants(variant: str, tmp_path: Path) -> None:
    replacements, rewritten = _STRIDED_VARIANTS[variant]
    _run_variant(
        _STRIDED_SOURCE, f"strided_{variant}", replacements, rewritten, tmp_path
    )


@pytest.mark.parametrize("case", sorted(_WIDTH_CASES))
def test_offsets_wider_than_the_row_indices(case: str, tmp_path: Path) -> None:
    replacements, base, offsets_dtype, index_dtype, rewritten = _WIDTH_CASES[case]
    _run_variant(
        _SOURCE if base == "example" else _STRIDED_SOURCE,
        f"width_{case}",
        replacements,
        rewritten,
        tmp_path,
        offsets_dtype,
        NARROW,
        index_dtype=index_dtype,
    )


def _strided_kernel(
    registration: str = "BLOCK_M = hl.register_block_size(32, 128)",
) -> Callable[..., torch.Tensor]:
    # One worker lets reference mode run the original schedule on a CPU.
    source = _STRIDED_SOURCE.replace("helion.runtime.get_num_sm(A_packed.device)", "1")
    source = source.replace("BLOCK_M = hl.register_block_size(32, 128)", registration)
    return PyCodeCache.load(
        "import torch\nimport helion\nimport helion.language as hl\n" + source
    ).grouped_gemm_jagged_persistent


@pytest.mark.parametrize(
    "index,layout",
    [
        (torch.int16, torch.int32),
        (torch.int32, torch.int64),
        (torch.uint16, torch.int32),
        (torch.uint16, torch.int64),
    ],
)
def test_strided_wide_offsets_use_arange_width(
    index: torch.dtype, layout: torch.dtype
) -> None:
    fn = _strided_kernel()
    a = torch.ones((64, 64), dtype=torch.bfloat16)
    b = torch.eye(64, dtype=a.dtype)
    wide = -(1 << (8 * index.itemsize))
    offsets = torch.tensor([wide, wide + 1], dtype=layout)
    args = (a, b, offsets)
    bound = _bind(fn, args, index_dtype=index, cute_segmented_matmul_tiling=True)
    definition = reference_host_function(bound)
    rewritten = compile_reference(bound, definition, "<normalized strided kernel>")
    source = bound.to_code(_selected_config(64, source_m_tile=32))
    assert "'shared_rhs': True" in source
    if index is torch.uint16:
        # CPU PyTorch has no mixed scalar + uint16 implementation. Check
        # the sign bit without running hundreds of tiles of the source.
        offsets.copy_(offsets.new_tensor([0, 32769]))
        assert device_layout_table(source, "group_offsets", offsets) == [(0, 64)]
        torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), a)
    for begin, end, first, length in (
        (0, 1, 0, 1),
        (wide, wide + 1, 0, 1),
        (wide - 4, wide + 2, 0, 2),
        (-wide + 5, -wide + 17, 5, 12),
        (wide + 4, wide + 4, 4, 0),
        (wide + 61, wide + 80, 61, 3),
    ):
        offsets.copy_(offsets.new_tensor([begin, end]))
        expected = torch.zeros_like(a)
        expected[first : first + length] = 1
        if index.is_signed:
            torch.testing.assert_close(run_cpu_reference(bound, fn, args), expected)
        torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), expected)
        assert device_layout_table(source, "group_offsets", offsets) == [
            (first, length)
        ]


def test_strided_uint8_rows_wrap_at_the_arange_width() -> None:
    # uint8 is small enough to exercise the high bit in the source on
    # CPU, but cannot index the inputs of a tcgen05 GEMM.
    fn = _strided_kernel()
    a = torch.ones((12, 12), dtype=torch.bfloat16)
    offsets = torch.tensor([0, 1], dtype=torch.int32)
    args = (a, torch.eye(12, dtype=a.dtype), offsets)
    bound = _bind(fn, args, index_dtype=torch.uint8, cute_segmented_matmul_tiling=True)
    rewritten = compile_reference(bound, reference_host_function(bound), "<uint8>")
    assert isinstance(_root_loop(bound).target, ast.Tuple)
    for begin, end in ((-256, -255), (261, 265), (0, 129), (255, 257)):
        offsets.copy_(offsets.new_tensor([begin, end]))
        torch.testing.assert_close(
            run_cpu_reference(bound, rewritten, args),
            run_cpu_reference(bound, fn, args),
        )


def test_strided_unsigned_padding_keeps_both_intervals() -> None:
    # A bind that ends exactly at the wrap boundary can still use a single
    # interval. The next bind needs a different mask even with dynamic sizes.
    fn = _strided_kernel()
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        index_dtype=torch.uint8,
        cute_segmented_matmul_tiling=True,
    )
    a = torch.arange(1, 255, dtype=torch.bfloat16)[:, None]
    b = torch.ones((1, 1), dtype=a.dtype)
    offsets = torch.tensor([128, 129], dtype=torch.int32)
    safe = kernel.bind((a[:129], b, offsets))
    assert safe.config_spec.tcgen05.search_enabled
    saved = safe.config_spec.default_config()
    args = a, b, offsets
    bound = kernel.bind(args)
    assert bound is not safe
    assert isinstance(_root_loop(bound).target, ast.Tuple)
    rewritten = compile_reference(bound, reference_host_function(bound), "<padding>")
    for begin, end, prefix in (
        (128, 129, 0),
        (129, 130, 1),
        (130, 254, 2),
        (250, 251, 122),
        (250, 250, 0),
        (2, 250, 2),
    ):
        offsets.copy_(offsets.new_tensor([begin, end]))
        expected = torch.zeros_like(a)
        expected[:prefix] = a[:prefix]
        expected[begin:end] = a[begin:end]
        torch.testing.assert_close(run_cpu_reference(bound, fn, args), expected)
        torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), expected)
    # Leaving the original worker loop intact fails the barrier check.
    # Keep the old default, including the inert batch raster, renderable.
    for cfg in (
        bound.config_spec.default_config(),
        saved,
        helion.Config(block_sizes=[32, 32, 32]),
    ):
        assert "cutlass.Uint8(" in bound.to_code(cfg)


def test_strided_unsigned_padding_uses_the_source_registration() -> None:
    fn = _strided_kernel(
        "width = 32\n    BLOCK_M = hl.register_block_size(width)\n    width = 128"
    )
    a = torch.ones((254, 1), dtype=torch.bfloat16)
    args = a, torch.ones((1, 1), dtype=a.dtype), torch.tensor([240, 241])
    bound = _bind(fn, args, index_dtype=torch.uint8, cute_segmented_matmul_tiling=True)
    rewritten = compile_reference(bound, reference_host_function(bound), "<rebound>")
    expected = torch.zeros_like(a)
    expected[:16] = 1
    expected[240] = 1
    torch.testing.assert_close(run_cpu_reference(bound, fn, args), expected)
    torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), expected)


def test_strided_uint16_padding() -> None:
    # CPU PyTorch cannot add the scalar start to a uint16 arange. The
    # 128 lanes start at 65410, skip 65534 and 65535, then store 0 and 1.
    a = torch.ones((65534, 1), dtype=torch.bfloat16)
    args = a, torch.ones((1, 1), dtype=a.dtype), torch.tensor([65410, 65534])
    bound = _bind(
        _strided_kernel(),
        args,
        index_dtype=torch.uint16,
        cute_segmented_matmul_tiling=True,
    )
    rewritten = compile_reference(bound, reference_host_function(bound), "<uint16>")
    expected = torch.zeros_like(a)
    expected[:2] = 1
    expected[65410:] = 1
    torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), expected)
    assert "cutlass.Uint16(" in bound.to_code(bound.config_spec.default_config())


@pytest.mark.parametrize("width", ["A_packed.size(0) // 2", "65536"])
def test_strided_unsigned_single_interval_keeps_the_worklist(width: str) -> None:
    fn = _strided_kernel(f"BLOCK_M = hl.register_block_size(32, {width})")
    a = torch.ones((64, 64), dtype=torch.bfloat16)
    offsets = torch.tensor([50, 52], dtype=torch.int32)
    args = a, torch.eye(64, dtype=a.dtype), offsets
    bound = _bind(fn, args, index_dtype=torch.uint16, cute_segmented_matmul_tiling=True)
    rewritten = compile_reference(bound, reference_host_function(bound), "<interval>")
    source = bound.to_code(_selected_config(64, source_m_tile=32))
    assert "'shared_rhs': True" in source
    # A complete turn visits every row below the end, even if the
    # unpadded interval has only two rows. Empty groups still do nothing.
    for begin, end in ((50, 52), (52, 52), (54, 52)):
        offsets.copy_(offsets.new_tensor([begin, end]))
        first = 0 if width == "65536" and begin < end else min(begin, end)
        expected = torch.zeros_like(a)
        expected[first:end] = 1
        torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), expected)
        assert device_layout_table(source, "group_offsets", offsets) == [
            (first, end - first)
        ]


def test_strided_wrapping_keeps_saved_grouped_configs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # This source fits a real worklist's operands but its padding can
    # leave a hole at row 49. A table with one interval cannot encode it.
    fn = _strided_kernel("BLOCK_M = hl.register_block_size(32, 65535)")
    a = torch.ones((64, 64), dtype=torch.bfloat16)
    offsets = torch.tensor([50, 52], dtype=torch.int32)
    args = a, torch.eye(64, dtype=a.dtype), offsets
    bound = _bind(fn, args, index_dtype=torch.uint16, cute_segmented_matmul_tiling=True)
    rewritten = compile_reference(bound, reference_host_function(bound), "<partial>")
    expected = torch.zeros_like(a)
    expected[:49] = 1
    expected[50:52] = 1
    torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), expected)
    code = bound.to_code(_selected_config(64, source_m_tile=32))
    assert "cutlass.Uint16(" in code
    assert "'shared_rhs': True" not in code
    assert "Unsigned arange padding can wrap" in caplog.text


@pytest.mark.parametrize("strided", [False, True])
def test_normalized_uint32_worklist_admission(strided: bool) -> None:
    """The worklist cannot represent the masks for the wider offsets."""
    fn = _strided_kernel() if strided else _offset_mm
    a = torch.empty((128, 128), dtype=torch.bfloat16)
    for layout in (torch.int32, torch.int64):
        bound = _bind(
            fn,
            (a, torch.empty_like(a), torch.tensor([0, 1], dtype=layout)),
            index_dtype=torch.uint32,
            cute_segmented_matmul_tiling=True,
            ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
        )
        assert isinstance(_root_loop(bound).target, ast.Tuple)
        assert bound.config_spec.tcgen05.search_enabled == (layout is torch.int32)
        config = _selected_config(64, source_m_tile=32)
        if layout is torch.int64:
            with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_cluster_m"):
                bound.to_code(config)
        else:
            with pytest.raises(
                helion.exc.BackendUnsupported, match="segment scalar scaffold"
            ):
                bound.to_code(config)
        assert "'shared_rhs': True" not in bound.to_code(
            helion.Config(block_sizes=[32, 32, 32])
        )


@pytest.mark.parametrize("index", [torch.uint8, torch.uint16, torch.uint32])
def test_nested_unsigned_tile_clips_after_narrowing(index: torch.dtype) -> None:
    # CuTe uses signed int32 tiles for uint8 and uint16, and unsigned
    # tiles for uint32. All three add the start at a width of 32 bits.
    k = 1 if index is torch.uint8 else 64
    a = torch.arange(1, 129, dtype=torch.bfloat16)[:, None].expand(-1, k).contiguous()
    offsets = torch.tensor([-50, 10])
    args = a, torch.eye(k, dtype=a.dtype), offsets
    bound = _bind(
        _offset_mm,
        args,
        index_dtype=index,
        cute_segmented_matmul_tiling=True,
        ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
    )
    assert isinstance(_root_loop(bound).target, ast.Tuple)
    rewritten = compile_reference(bound, reference_host_function(bound), "<nested>")
    width = 2**32
    for start, end, first, stop in (
        (-50, 10, 0, 10),
        (-50, -10, 0, 0),
        (129, 131, 0, 0),
        (20, 15, 0, 0),
        (65539, 65541, 0, 0),
        (-width, 1 - width, 0, 1),
        (width + 125, width + 140, 125, 128),
        (5, width + 8, 5, 8),
    ):
        offsets.copy_(offsets.new_tensor([start, end]))
        expected = torch.zeros_like(a)
        expected[first:stop] = a[first:stop]
        torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), expected)
    # The narrowed count is -3 for signed tiles. A uint32 tile instead
    # reaches both sides of zero and misses only rows 1 through 3.
    offsets.copy_(offsets.new_tensor([4, width + 1]))
    expected = torch.zeros_like(a)
    if index is torch.uint32:
        expected.copy_(a)
        expected[1:4] = 0
        code = bound.to_code(helion.Config(block_sizes=[32, 32, 32]))
        # A generic store may check only its local lane. Its address must
        # use the bounded physical row even for a start far beyond M.
        assert "out.iterator + cutlass.Uint32(indices_1) *" in code
    torch.testing.assert_close(run_cpu_reference(bound, rewritten, args), expected)


@pytest.mark.parametrize("layout", [torch.int32, torch.int64])
def test_strided_unsigned_tile_mask_never_receives_a_negative_limit(
    layout: torch.dtype,
) -> None:
    fn = _strided_kernel()
    a = torch.ones((128, 128), dtype=torch.bfloat16)
    offsets = torch.tensor([129, 131], dtype=layout)
    args = (a, torch.eye(128, dtype=a.dtype), offsets)
    with cpu_render_target(mma_support=tcgen05_mma_support(), matmul_num_sm=148):
        bound = _bind(
            fn, args, index_dtype=torch.uint32, cute_segmented_matmul_tiling=True
        )
        if layout is torch.int32:
            # Unlike the tcgen05 device table, the register-MMA path
            # supports this pairing. Keep it through the added clamp.
            assert "wm_start_0 =" in bound.to_code(_warp_row_union_config())
    definition = reference_host_function(bound)
    # RefTile.index is signed on CPU. Inspect the limit before its
    # conversion to a Uint32 in the device comparison.
    loop = next(stmt for stmt in definition.body if isinstance(stmt, ast.For))
    position, limit = next(
        (i, stmt.targets[0])
        for i, stmt in enumerate(loop.body)
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "_helion_segment_limit"
    )
    loop.body[position + 1 :] = [ast.Return(ast.Name(limit.id, ast.Load()))]
    read_limit = compile_reference(bound, definition, "<unsigned row limit>")
    assert run_cpu_reference(bound, read_limit, args) == 0
    if layout is torch.int64:
        offsets.copy_(offsets.new_tensor([-(2**32), 1 - 2**32]))
        assert run_cpu_reference(bound, read_limit, args) == 1
        offsets.copy_(offsets.new_tensor([0, 2**31 + 1]))
        assert run_cpu_reference(bound, read_limit, args) == 128
    assert "cutlass.Uint32(" in bound.to_code(helion.Config(block_sizes=[32, 32, 32]))


def _warp_row_union_config() -> helion.Config:
    return helion.Config(
        block_sizes=[32, 32, 64], cute_matmul_family="warp_mma", cute_warp_mma_warps=4
    )


@pytest.mark.parametrize(
    "index,width", [(torch.int16, 128), (torch.uint16, 128), (torch.uint16, 65536)]
)
def test_strided_row_unions_narrow_the_end_after_subtraction(
    index: torch.dtype,
    width: int,
) -> None:
    """Run the interval arithmetic of the three renderers on CPU. The
    cooperative profile's minimum B alone exceeds the int16 input limit,
    so exercise that renderer directly with its paired schedule.
    """
    offsets = torch.tensor([-65536, -65535], dtype=torch.int32)
    with cpu_render_target(mma_support=tcgen05_mma_support(), matmul_num_sm=148):
        bound = _bind(
            _strided_kernel(f"BLOCK_M = hl.register_block_size(32, {width})"),
            (
                torch.empty((128, 128), dtype=torch.bfloat16),
                torch.empty((128, 64), dtype=torch.bfloat16),
                offsets,
            ),
            index_dtype=index,
            cute_segmented_matmul_tiling=True,
        )
        warp = bound.to_code(_warp_row_union_config())
        union = bound.to_code(
            helion.Config.from_dict(
                {**carrier_schedule(), CONFIG_KEY: True, "block_sizes": [128, 64, 128]}
            )
        )
    paired = GroupedRowUnionPlan(
        1,
        128,
        256,
        512,
        0,
        1,
        2,
        "group_offsets",
        "u",
        schedule=PAIRED_CLC,
        arange_rows=ArangeRows(
            "cutlass.Int16" if index.is_signed else "cutlass.Uint16",
            width if width == 65536 else None,
        ),
    ).cooperative_setup(warp="warp", lane="lane")
    for code, prefix, first, last in (
        (warp, "wm_", "wm_ext_0", "wm_end_0"),
        (union, "row_union_", "row_union_extent", "row_union_length"),
        (paired, "u_coop_", "u_coop_extent", "u_coop_end"),
    ):
        lines = [line.strip() for line in code.splitlines()]
        start = next(
            i for i, line in enumerate(lines) if line.startswith(first + " = ")
        )
        end = next(i for i, line in enumerate(lines) if line.startswith(last + " = "))
        arithmetic = compile("\n".join(lines[start : end + 1]), "<row union>", "exec")
        for base, limit, expected in (
            (*offsets, (0, 1)),
            (-65540, -65534, (0, 2)),
            (65541, 65553, (0 if width == 65536 else 5, 17)),
            (65541, 65531, (0, 0) if index.is_signed else (128, 128)),
            (0, 32769, (0, 0 if index.is_signed else 128)),
        ):
            scope = {
                "cutlass": SimpleNamespace(
                    Int32=int,
                    Int16=lambda x: (int(x) + 32768) % 65536 - 32768,
                    Uint16=lambda x: int(x) % 65536,
                ),
                "wm_off_0": int(base),
                "wm_off_1": int(limit),
                prefix + "raw_start": int(base),
                prefix + "raw_end": int(limit),
            }
            exec(arithmetic, scope)
            if prefix == "wm_":
                actual = scope["wm_start_0"], scope["wm_end_0"]
            else:
                begin = scope[prefix + "start"]
                actual = begin, begin + scope[prefix + "length"]
            assert actual == expected


@pytest.mark.cuda
def test_strided_wide_offsets_on_device() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family TCGEN05 required")
    a = torch.ones((64, 64), device=DEVICE, dtype=torch.bfloat16)
    b = torch.eye(64, device=DEVICE, dtype=a.dtype)
    offsets = torch.tensor([-65536, -65535], device=DEVICE, dtype=torch.int32)
    args = (a, b, offsets)
    bound = _bind(
        _strided_kernel(),
        args,
        index_dtype=torch.int16,
        cute_segmented_matmul_tiling=True,
    )
    config = _selected_config(64, source_m_tile=32)
    assert "'shared_rhs': True" in bound.to_code(config)
    expected = torch.zeros_like(a)
    expected[0] = 1
    torch.testing.assert_close(bound.compile_config(config)(*args), expected)
    warp = _warp_row_union_config()
    assert "wm_start_0 =" in bound.to_code(warp)
    torch.testing.assert_close(bound.compile_config(warp)(*args), expected)
