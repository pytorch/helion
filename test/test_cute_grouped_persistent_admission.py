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
from typing import TYPE_CHECKING

from benchmarks.cute.matmul_sweep import _group_rows
import pytest
import torch

from test._cute_grouped_gemm_split_sizes import _selected_config
from test.cute_population_contracts import tcgen05_mma_support
from test.test_cute_shared_rhs_grouped import _plans

import helion
from helion._compiler.cute.cute_mma import analyze_tcgen05_grouped_worklist
from helion._testing import cpu_render_target
from helion._testing import import_example

_examples_grouped_gemm = import_example("grouped_gemm")
grouped_gemm_jagged = _examples_grouped_gemm.grouped_gemm_jagged
grouped_gemm_jagged_persistent = _examples_grouped_gemm.grouped_gemm_jagged_persistent

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

# Every test binds on the modelled B200 (``_cpu_only``) and reads the host
# function or the rendered source; none needs a GPU.
pytestmark = pytest.mark.cpu_only


# (total_M, N, K, groups): the sweep's ``groupedp`` cell and the example's
# own ``main()`` shapes.
SWEEP_CELL = (8192, 4096, 4096, 8)
EXAMPLE = (640, 128, 256, 4)
# Tensors whose element counts an int16 index type reaches.
NARROW = (64, 64, 64, 3)


@pytest.fixture(autouse=True)
def _cpu_only() -> Generator[None, None, None]:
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

# (replacements, source, offsets dtype, index dtype, rewritten): the rewrite
# clamps a group's start and extent in the offsets' type, which differs from
# the source for offsets wider than the row indices (KNOWN_GAPS.md,
# cute-segmented-matmul-clamps-wide-offsets). The worklist's rows are an
# ``hl.arange``, of the kernel's index type: int64 offsets are wider under
# int32, and int32 offsets under int16, where CuTe still counts a tile in
# int32. The strided worklist is rewritten all the same; the forms beyond it
# (the example's stepped grid, L2 order, ``group_m`` tunable and prelude
# counts; ``helion.cdiv``; a count in the prelude) keep the generic lowering
# there. ``index_dtype`` is given so that HELION_INDEX_DTYPE does not decide
# which kernel a case binds.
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
