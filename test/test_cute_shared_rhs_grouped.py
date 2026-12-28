from __future__ import annotations

import ast
from copy import deepcopy
import dataclasses
import inspect
import itertools
import operator
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache

from test._cute_grouped_gemm_split_sizes import _device_offsets_kernel
from test._cute_grouped_gemm_split_sizes import _device_split_sizes_kernel
from test._cute_grouped_gemm_split_sizes import _selected_config
from test.cute_population_contracts import _target

import helion
from helion._compiler.cute.autotune.heuristics import cute as heuristics
from helion._compiler.cute.cute_mma import _grouped_table_holds_the_stored_rows
from helion._compiler.cute.cute_mma import analyze_tcgen05_grouped_worklist
from helion._compiler.cute.grouped_uncovered_rows import GroupedUncoveredRowsPlan
from helion._compiler.cute.grouped_uncovered_rows import uncovered_rows_plan
from helion._compiler.cute.host_zero_fills import kernel_written_zero_fill
from helion._testing import import_example
from helion._testing.cute_codegen import compile_reference
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import marshal_grouped_raw_launch
from helion._testing.cute_codegen import reference_host_function
from helion._testing.cute_codegen import run_cpu_reference
from helion._testing.cute_grouped_gemm import _grouped_offsets_k64
from helion._testing.cute_grouped_gemm import grouped_d_shift_config
from helion._testing.cute_launcher import mock_cute_launcher_runtime
from helion._testing.cute_structural_kernels import _offset_mm
from helion.exc import BackendUnsupported
import helion.language as hl
from helion.language import _tracing_ops
from helion.language import memory_ops
from helion.runtime.cute import launcher
from helion.runtime.cute.launcher import _append_cute_wrapper_plan
from helion.runtime.cute.launcher import _validate_tcgen05_grouped_dynamic_ab_tensormaps

_examples_grouped_gemm = import_example("grouped_gemm")
grouped_gemm_jagged = _examples_grouped_gemm.grouped_gemm_jagged
grouped_gemm_jagged_persistent = _examples_grouped_gemm.grouped_gemm_jagged_persistent

# The B200 model, CUDA hidden and native compilation forbidden.
pytestmark = [pytest.mark.cpu_only, pytest.mark.cpu_render()]
if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from pathlib import Path
    from typing import Any

    from torch.fx import Node

    from helion._compiler.cute.host_zero_fills import ZeroFill
    from helion._compiler.device_ir import GraphInfo
    from helion.runtime.kernel import BoundKernel


def _explicit_offset_mm(
    a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    k2, n = b.shape
    assert k == k2
    out = torch.zeros((m, n), dtype=a.dtype, device=a.device)
    groups = offsets.size(0) - 1
    for group_tile, row, column in hl.tile([groups, m, n], block_size=[1, None, None]):
        group = group_tile.index.sum()
        start = offsets[group]
        count = offsets[group + 1] - start
        row_index = start + row.index
        valid = row.index < count
        acc = hl.zeros([row, column], dtype=torch.float32)
        for reduction in hl.tile(k):
            x = hl.load(a, [row_index, reduction], extra_mask=valid[:, None])
            y = b[reduction, column]
            acc = torch.addmm(acc, x, y)
        hl.store(out, [row_index, column], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


# ``_target`` (the B200 model with tcgen05 MMA support) is the population
# contracts' target; the files importing it from here keep working.


@pytest.fixture(autouse=True)
def _single_thread() -> Generator[None, None, None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _bind(
    function: Callable[..., object],
    args: tuple[torch.Tensor, ...],
    *,
    enabled: bool = True,
) -> BoundKernel[Any]:
    kernel = helion.kernel(
        function,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=enabled,
        # Fixtures like ``_offset_mm`` nest a tile under ``hl.grid`` on
        # purpose; the collapse warning would print on every bind.
        ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
    )
    with _target():
        return kernel._bind_isolated(args)


def _bind_int32(
    function: Callable[..., object],
    args: tuple[torch.Tensor, ...],
    *,
    static_shapes: bool = False,
) -> BoundKernel[Any]:
    """``function`` bound to ``args`` on the module's target with 32-bit row
    indices, for this module's tests of what such a bind is offered: the
    tests hand the kernel int32 offsets, what a worklist's schedule reads
    depends on the type of the row indices
    (``cute_mma.worklist_schedule_reads_layout``), and
    ``HELION_INDEX_DTYPE`` would otherwise decide which kernel the test
    binds."""
    kernel = helion.kernel(
        function,
        backend="cute",
        static_shapes=static_shapes,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
        index_dtype=torch.int32,
        ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
    )
    with _target():
        return kernel._bind_isolated(args)


def _inputs(dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((640, 128), dtype=dtype),
        torch.empty((128, 352), dtype=dtype),
        torch.tensor([0, 0, 1, 129, 640], dtype=torch.int32),
    )


def _plans(source: str) -> list[dict[str, object]]:
    return next(
        ast.literal_eval(statement.value)
        for statement in ast.parse(source).body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Attribute)
        and statement.targets[0].attr == "_helion_cute_wrapper_plans"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("column_major", [False, True])
def test_original_example_emits_shared_rank2_worklist(
    dtype: torch.dtype, column_major: bool
) -> None:
    args = _inputs(dtype)
    if column_major:
        args = (args[0], torch.empty((352, 128), dtype=dtype).T, args[2])
    with _target():
        bound = _bind(grouped_gemm_jagged.fn, args)
        assert bound.host_function is not None
        assert bound.config_spec.tcgen05.search_enabled
        facts = bound.config_spec.matmul_facts
        assert len(facts) == 1
        analysis = analyze_tcgen05_grouped_worklist(
            bound.env, bound.host_function.device_ir, facts[0]
        )
        assert analysis is not None
        assert analysis.seed_facts.groups_hint == 4
        assert analysis.seed_facts.n_hint == 352
        assert analysis.seed_facts.b_major == ("k" if column_major else "n")
        assert any(
            seed.config.get("tcgen05_grouped_mode") == "worklist_nm"
            for seed in bound.config_spec.compiler_seed_configs
        )
        config = _selected_config(64)
        config.config["load_eviction_policies"] = "l2_last"
        source = bound.to_code(config)
        assert {
            ast.unparse(call.args[0])
            for call in ast.walk(ast.parse(source))
            if isinstance(call, ast.Call)
            and ast.unparse(call.func) == "cute.copy"
            and any(
                kw.arg == "cache_policy"
                and ast.unparse(kw.value) == "_cute_tma_l2_evict_last()"
                for kw in call.keywords
            )
        } == {"tma_atom_a", "tma_atom_b"}
    plans = _plans(source)
    grouped = next(
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    ab = next(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    assert grouped["shared_rhs"] is True
    assert grouped["scheduler_mode"] == "device_group_search"
    assert grouped["device_layout_kind"] == "offsets"
    assert ab["shared_rhs"] is True
    # The output: the worklist stores every row of A its offsets name, N
    # columns wide, through a TensorMap over the output it is launched on,
    # which the device builds for each group. The descriptor's validation
    # holds it to the kernel's reach and to a TensorMap's layout, and the
    # launch refuses rows that overlap, with shared weights as without.
    (store,) = [plan for plan in plans if plan["kind"] == "tcgen05_d_tma"]
    assert grouped["dynamic_d_tensormap"] is True
    out = torch.empty((640, 352), dtype=dtype)

    def launch(output: torch.Tensor) -> None:
        operands = {
            grouped["layout_idx"]: args[2],
            grouped["lhs_idx"]: args[0],
            grouped["rhs_idx"]: args[1],
            store["d_idx"]: output,
        }
        marshal_grouped_raw_launch(plans, [operands[index] for index in range(4)])

    launch(out)
    for smaller in (out[:1], out[:, :320]):
        with pytest.raises(BackendUnsupported, match="at least the rows and columns"):
            launch(smaller)
    with pytest.raises(BackendUnsupported, match="16-byte-aligned D base"):
        launch(torch.empty(out.numel() + 4, dtype=dtype)[4:].view(out.shape))
    with pytest.raises(BackendUnsupported, match="rows that overlap"):
        launch(torch.empty((1, 352), dtype=dtype).expand(640, 352))
    assert "lhs_rank3_grouped_nt" not in ab
    assert "B.layout.stride[2]" not in source
    assert "init_tensormap_from_atom(tma_atom_a" not in source
    assert "init_tensormap_from_atom(tma_atom_b" in source
    assert "update_tensormap((tcgen05_grouped_tensormap_real_b,)" in source
    assert "tma_desc_ptr=tcgen05_grouped_tensormap_a_desc_ptr" not in source
    assert "cute.gemm(" in source
    body: list[str] = []
    _append_cute_wrapper_plan(body, [], ab)
    wrapper = "\n".join(body)
    lhs_idx = ab["lhs_idx"]
    assert f"arg{lhs_idx}_shape2" not in wrapper
    assert f"stride=(arg{lhs_idx}_stride1, arg{lhs_idx}_stride0)" in wrapper


def test_shared_rank2_rhs_gets_no_mn_seeds() -> None:
    """The launcher runs a matrix that the groups share on the N,M route
    only. The M,N tile family's seeds render on a column-major one, and the
    host wrapper refuses each, so the family leaves a shared matrix out."""
    args = _inputs()
    args = (args[0], torch.empty((352, 128), dtype=torch.bfloat16).T, args[2])
    with _target():
        bound = _bind_int32(grouped_gemm_jagged.fn, args)
        spec = bound.config_spec
        seeds = spec.compiler_seed_configs
        assert any(seed.get("tcgen05_grouped_mode") == "worklist_nm" for seed in seeds)
        assert not any(
            seed.get("tcgen05_grouped_worklist_orientation") == "mn" for seed in seeds
        )
        # What the family offers a bind with these facts, and what becomes
        # of it.
        offered = heuristics._tcgen05_grouped_mn_device_tile_seeds(
            spec,
            groups=4,
            n=352,
            k=128,
            b_major="k",
            dtype_bytes=2,
            output_dtype_bytes=2,
            capacity_bytes=232448,
            rows=640,
        )
        assert offered
        source = bound.to_code(offered[0])
    ab = next(plan for plan in _plans(source) if plan["kind"] == "tcgen05_ab_tma")
    assert ab["shared_rhs"] is True
    with pytest.raises(BackendUnsupported, match="shared rank-2 RHS requires the N,M"):
        _append_cute_wrapper_plan([], [], ab)


def test_shared_rank2_rhs_gets_no_full_allocation_a_seeds() -> None:
    """Full-allocation A keeps the weights on an immutable descriptor as
    well, which the planner builds over grouped weights alone. The one-CTA
    family offers it to K-major weights of whole column tiles, a
    column-major matrix that the groups share among them: four seeds on
    2,048 columns of reduction and 384 of output, each refused at every
    compile (one is rendered here). With static shapes the heuristic lists
    none of the four and leaves the rest of the list as it was, the eight
    one-CTA worklists on an immutable packed input among it, which compile
    (one is rendered). A row-major matrix has no such seed: its list is
    what it was.

    Without static shapes the reach of the kernel's row indices is not
    proven, and its list is the one it had: the four stay in it, refused
    where they are compiled (one is rendered). The example's own shape
    has no such seed."""

    def binds(
        rows: int,
        reduction: int,
        columns: int,
        column_major: bool,
        static_shapes: bool = True,
    ):
        weights = (
            torch.empty((columns, reduction), dtype=torch.bfloat16).T
            if column_major
            else torch.empty((reduction, columns), dtype=torch.bfloat16)
        )
        args = (
            torch.empty((rows, reduction), dtype=torch.bfloat16),
            weights,
            torch.tensor([0, 0, 1, rows // 4 + 1, rows], dtype=torch.int32),
        )
        bound = _bind_int32(
            grouped_gemm_jagged.fn,
            args,
            static_shapes=static_shapes,
        )
        with patch.object(
            heuristics, "_nm_seeds_on_admitted_inputs", lambda seeds, analysis: seeds
        ):
            unfiltered = _bind_int32(
                grouped_gemm_jagged.fn,
                args,
                static_shapes=static_shapes,
            )
        return bound, unfiltered.config_spec.compiler_seed_configs

    def full_allocation_a(seeds: list[helion.Config]) -> list[helion.Config]:
        return [
            seed
            for seed in seeds
            if seed.get("tcgen05_grouped_full_allocation_a") is True
        ]

    with _target():
        bound, offered = binds(2048, 2048, 384, True)
        seeds = bound.config_spec.compiler_seed_configs
        refused = full_allocation_a(offered)
        assert len(refused) == 4
        assert seeds == [seed for seed in offered if seed not in refused]
        with pytest.raises(BackendUnsupported, match="full-allocation physical A"):
            bound.to_code(refused[0])
        immutable_input = [
            seed
            for seed in seeds
            if heuristics._nm_seed_immutable_input_tile(seed) is not None
        ]
        assert len(immutable_input) == 8
        assert any(
            plan["kind"] == "tcgen05_grouped_static_persistent"
            for plan in _plans(bound.to_code(immutable_input[0]))
        )
        bound, offered = binds(2048, 2048, 384, False)
        assert full_allocation_a(offered) == []
        assert bound.config_spec.compiler_seed_configs == offered

        bound, offered = binds(640, 128, 352, True, static_shapes=False)
        assert full_allocation_a(offered) == []
        assert bound.config_spec.compiler_seed_configs == offered
        bound, offered = binds(2048, 2048, 384, True, static_shapes=False)
        kept = full_allocation_a(bound.config_spec.compiler_seed_configs)
        assert len(kept) == 4
        assert bound.config_spec.compiler_seed_configs == offered
        with pytest.raises(BackendUnsupported, match="full-allocation physical A"):
            bound.to_code(kept[0])


def _run_reference(
    bound: BoundKernel[Any], args: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    definition = reference_host_function(bound)
    for node in ast.walk(definition):
        if isinstance(node, ast.For):
            assert isinstance(node.iter, ast.Call)
            node.iter.keywords = [
                keyword for keyword in node.iter.keywords if keyword.arg != "block_size"
            ]
            value = ast.parse(
                "[1, 8, 16]" if isinstance(node.target, ast.Tuple) else "8", mode="eval"
            ).body
            node.iter.keywords.append(ast.keyword(arg="block_size", value=value))
    reference = compile_reference(bound, definition, "<segmented-reference>")
    result = run_cpu_reference(bound, reference, args)
    assert isinstance(result, torch.Tensor)
    return result


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "offsets",
    [
        [0, 0, 1, 13, 37],
        [4, 17, 17, 7, 21],
        [9, 9, 9, 9, 9],
        [-10, 45, 60, 65, 100],
        [-200, -1, 20, 100, 105],
    ],
)
def test_normalization_preserves_offsets_empty_groups_and_untouched_rows(
    dtype: torch.dtype, offsets: list[int]
) -> None:
    generator = torch.Generator().manual_seed(691)
    a = torch.randint(-7, 8, (37, 16), generator=generator).to(dtype) / 8
    b = torch.randint(-7, 8, (16, 24), generator=generator).to(dtype) / 8
    args = (a, b, torch.tensor(offsets, dtype=torch.int64))
    bound = _bind(_offset_mm, args)
    assert bound.host_function is not None
    assert len(bound.host_function.device_ir.grid_block_ids[0]) == 3
    expected = torch.zeros((37, 24), dtype=dtype)
    for start, end in itertools.pairwise(offsets):
        first, last = max(0, start), min(37, end)
        if last > first:
            expected[first:last] = (a[first:last].float() @ b.float()).to(dtype)
    torch.testing.assert_close(_run_reference(bound, args), expected, atol=0, rtol=0)


def test_rewrite_clamps_a_wide_start_that_the_source_narrows() -> None:
    """The source adds a group's start to the indices of its row tile, in the
    indices' type: under 32-bit row indices a 64-bit start meets them as its
    low 32 bits.  With the offsets below the first group is one row, row 0,
    and reference mode stores it.  The normalization clamps the start and
    the extent in the offsets' type before either meets a row index, so the
    function it writes stores no row, and every CuTe config of the kernel
    compiles that function (KNOWN_GAPS.md,
    cute-segmented-matmul-clamps-wide-offsets).  For offsets inside the row
    indices' type the two name the same rows
    (``test_normalization_preserves_offsets_empty_groups_and_untouched_rows``)."""
    dtype = torch.bfloat16
    generator = torch.Generator().manual_seed(691)
    a = torch.randint(-7, 8, (37, 16), generator=generator).to(dtype) / 8
    b = torch.randint(-7, 8, (16, 24), generator=generator).to(dtype) / 8
    wide = -(2**32)
    args = (a, b, torch.tensor([wide, wide + 1, wide + 1, wide + 1, wide + 1]))
    kernel = helion.kernel(
        _offset_mm,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
        index_dtype=torch.int32,
        ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
    )
    with _target():
        bound = kernel._bind_isolated(args)
    assert bound.host_function is not None
    assert len(bound.host_function.device_ir.grid_block_ids[0]) == 3
    first_row = (a[:1].float() @ b.float()).to(dtype)
    assert first_row.count_nonzero() > 0
    by_source = torch.zeros((37, 24), dtype=dtype)
    by_source[:1] = first_row
    source = run_cpu_reference(bound, _offset_mm, args)
    assert isinstance(source, torch.Tensor)
    torch.testing.assert_close(source, by_source, atol=0, rtol=0)
    rewritten = _run_reference(bound, args)
    torch.testing.assert_close(rewritten, torch.zeros_like(by_source), atol=0, rtol=0)


@pytest.mark.parametrize(
    "before,after",
    [
        ("offsets[group + 1]", "offsets[group + 2]"),
        ("y = b[reduction, column]", "y = b[reduction, column] * 2"),
        (
            "acc = hl.zeros([row, column], dtype=torch.float32)",
            "acc = hl.full([row, column], 1.0, dtype=torch.float32)",
        ),
        (
            "end = offsets[group + 1]",
            "a[group, 0] = 0\n        end = offsets[group + 1]",
        ),
    ],
)
def test_normalization_rejects_unproven_programs(before: str, after: str) -> None:
    source = inspect.getsource(_offset_mm)
    assert source.count(before) == 1
    module = PyCodeCache.load(
        "import torch\nimport helion.language as hl\n" + source.replace(before, after)
    )
    args = _inputs()
    bound = _bind(module._offset_mm, args)
    unchanged = _bind(module._offset_mm, args, enabled=False)
    assert bound.host_function is not None
    assert unchanged.host_function is not None
    root = next(node for node in bound.host_function.body if isinstance(node, ast.For))
    original = next(
        node for node in unchanged.host_function.body if isinstance(node, ast.For)
    )
    assert ast.dump(root) == ast.dump(original)


@pytest.mark.parametrize(
    "index_dtype,offsets_dtype,rewritten",
    [
        (torch.int32, torch.int64, False),
        (torch.int64, torch.int64, True),
        (torch.int16, torch.int32, True),
    ],
)
def test_prelude_cdiv_is_rewritten_where_offsets_are_no_wider_than_rows(
    index_dtype: torch.dtype, offsets_dtype: torch.dtype, rewritten: bool
) -> None:
    """A prelude that calls ``helion.cdiv`` compiles through the generic
    lowering unless the normalization takes it, so the normalization takes
    it only where its clamps name the rows the source names: not for int64
    offsets under 32-bit row indices (KNOWN_GAPS.md,
    cute-segmented-matmul-clamps-wide-offsets, which
    ``test_rewrite_clamps_a_wide_start_that_the_source_narrows`` pins for a
    prelude without the call).  The rows of this shape are a tile's index,
    which CuTe counts in int32 under ``index_dtype=torch.int16``, so int32
    offsets are no wider than they are there."""
    source = inspect.getsource(_offset_mm)
    before = "    groups = offsets.size(0) - 1\n"
    assert source.count(before) == 1
    module = PyCodeCache.load(
        "import torch\nimport helion\nimport helion.language as hl\n"
        + source.replace(before, before + "    halves = helion.cdiv(n, 2)\n")
    )
    kernel = helion.kernel(
        module._offset_mm,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
        index_dtype=index_dtype,
        ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
    )
    # Small enough for the int16 index type to reach every element.
    args = (
        torch.empty((37, 16), dtype=torch.bfloat16),
        torch.empty((16, 24), dtype=torch.bfloat16),
        torch.tensor([0, 0, 1, 13, 37], dtype=offsets_dtype),
    )
    with _target():
        bound = kernel._bind_isolated(args)
    assert bound.host_function is not None
    root = next(node for node in bound.host_function.body if isinstance(node, ast.For))
    assert isinstance(root.target, ast.Tuple) == rewritten


def test_normalization_is_opt_in() -> None:
    bound = _bind(_offset_mm, _inputs(), enabled=False)
    assert bound.host_function is not None
    root = next(node for node in bound.host_function.body if isinstance(node, ast.For))
    assert isinstance(root.iter, ast.Call)
    assert ast.unparse(root.iter.func) == "hl.grid"


@pytest.mark.parametrize(
    "effect", ["b[0, 0] = 0", "hl.atomic_add(b, [0, 0], 1.0)", "offsets[0] = 0"]
)
def test_shared_rhs_worklist_rejects_other_device_writes(effect: str) -> None:
    source = inspect.getsource(_explicit_offset_mm)
    anchor = "        group = group_tile.index.sum()"
    module = PyCodeCache.load(
        "import torch\nimport helion.language as hl\n"
        + source.replace(anchor, "        " + effect + "\n" + anchor)
    )
    args = _inputs()
    bound = _bind(module._explicit_offset_mm, args)
    host = bound.host_function
    assert host is not None
    fact = bound.config_spec.matmul_facts[0]
    assert analyze_tcgen05_grouped_worklist(bound.env, host.device_ir, fact) is None
    # This mutation is independent of the offset/MMA dataflow. Prove that
    # operand/scaffold use counts alone would otherwise admit it: each of two
    # checks declines it alone. The region of a shared right operand has no
    # other effect, and no worklist stores into a tensor that its tile
    # loads (the weights and the offsets here). Without those two, an atomic
    # update is declined again, by the line that plans no worklist for a
    # kernel with one, and a store into the offsets by the proof's line for
    # a kernel that writes its worklist's records: the control takes both
    # lines out as well.
    with patch(
        "helion._compiler.cute.cute_mma._shared_rhs_region_is_exclusive",
        return_value=True,
    ):
        assert analyze_tcgen05_grouped_worklist(bound.env, host.device_ir, fact) is None
        with patch(
            "helion._compiler.cute.cute_mma._worklist_stores_into_a_loaded_tensor",
            return_value=False,
        ):
            admitted = analyze_tcgen05_grouped_worklist(bound.env, host.device_ir, fact)
            with (
                patch.object(
                    type(host.device_ir), "has_atomic_ops", return_value=False
                ),
                patch(
                    "helion._compiler.cute.cute_mma._kernel_writes_tensor",
                    return_value=False,
                ),
            ):
                without_the_atomic_line = analyze_tcgen05_grouped_worklist(
                    bound.env, host.device_ir, fact
                )
    with patch(
        "helion._compiler.cute.cute_mma._worklist_stores_into_a_loaded_tensor",
        return_value=False,
    ):
        assert analyze_tcgen05_grouped_worklist(bound.env, host.device_ir, fact) is None
    assert (admitted is None) == ("hl.atomic_add" in effect or "offsets" in effect)
    assert without_the_atomic_line is not None


def test_shared_rhs_worklist_rejects_input_alias_output() -> None:
    source = inspect.getsource(_explicit_offset_mm).replace(
        "out = torch.zeros((m, n), dtype=a.dtype, device=a.device)", "out = a"
    )
    module = PyCodeCache.load("import torch\nimport helion.language as hl\n" + source)
    args = (
        torch.empty((640, 128), dtype=torch.bfloat16),
        torch.empty((128, 128), dtype=torch.bfloat16),
        torch.tensor([0, 0, 1, 129, 640], dtype=torch.int32),
    )
    bound = _bind(module._explicit_offset_mm, args)
    assert bound.host_function is not None
    assert (
        analyze_tcgen05_grouped_worklist(
            bound.env, bound.host_function.device_ir, bound.config_spec.matmul_facts[0]
        )
        is None
    )


@pytest.mark.parametrize("output", ["selection", "view", "scope"])
def test_shared_rhs_worklist_into_a_selected_output_is_judged_where_it_is_compiled(
    output: str,
) -> None:
    """The worklist of a matrix that the groups share reschedules the
    contraction, which is sound only while the output is none of the
    kernel's reads. An output that the kernel picks on the host, an
    allocation of its own or the packed input, is no such output, and
    neither is a view of one. No key holds host code that selects, so the
    bind is not held, with static shapes or without, and the kernel keeps
    the worklist plan it had: the analysis and its worklist seeds (22
    without static shapes, none with them) beside a default that is none of
    them. The planner refuses a worklist config of it where it is compiled,
    for an output that can be an input: a view of the selection shares the
    storages of what the selection can return.

    A selection that can return a tensor of the module's scope is judged as
    one that can return an argument: the trace takes both from real tensors.
    Under 32-bit row indices no bind that reads such a tensor is proven, so
    with static shapes on a 256-row buffer the kernel keeps the worklist
    plan it had and its 22 worklist seeds, each of which the planner
    refuses where it is compiled. No worklist is promoted for a bind that
    refuses each: its default is the one it has without the worklist, and
    compiles. The generated code reads the module's tensor at whatever
    strides it has at a launch (``_SCOPE`` at a row stride of ``1 << 24``
    puts row 128 past 32-bit row indices), so the kernel states the reach
    of its row indices and the launcher holds a launch's tensors to it
    (``_helion_cute_index_reach``). Under 64-bit row
    indices, which reach every element, the kernel is no worklist, and the
    default it has without one compiles."""
    source = inspect.getsource(_explicit_offset_mm)
    signature = "a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor\n"
    own = "out = torch.zeros((m, n), dtype=a.dtype, device=a.device)"
    assert source.count(signature) == 1
    assert source.count(own) == 1
    other = "_SCOPE" if output == "scope" else "a"
    selection = f"if select > 0:\n        {own}\n    else:\n        out = {other}"
    if output == "view":
        selection += "\n    out = out[:m]"
    rows = 256 if output == "scope" else 640
    module = PyCodeCache.load(
        "import torch\nimport helion.language as hl\n"
        + (
            f"\n_SCOPE = torch.empty(({rows}, 128), dtype=torch.bfloat16)\n\n\n"
            if output == "scope"
            else ""
        )
        + source.replace(
            signature,
            "a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, select: int\n",
        ).replace(own, selection)
    )
    args = (
        torch.empty((rows, 128), dtype=torch.bfloat16),
        torch.empty((128, 128), dtype=torch.bfloat16),
        torch.tensor([0, 0, 1, 129, rows], dtype=torch.int32),
        1,
    )

    def analysis_and_worklist_seeds(bound: BoundKernel[Any]):
        assert bound.host_function is not None
        analysis = analyze_tcgen05_grouped_worklist(
            bound.env, bound.host_function.device_ir, bound.config_spec.matmul_facts[0]
        )
        seeds = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.get("tcgen05_grouped_mode") == "worklist_nm"
        ]
        return analysis, seeds

    with _target():
        if output == "scope":
            bound = _bind_int32(
                module._explicit_offset_mm,
                args,
                static_shapes=True,
            )
            analysis, seeds = analysis_and_worklist_seeds(bound)
            assert analysis is not None
            assert not analysis.index_reach_proven
            assert len(seeds) == 22
            assert analysis.sink_can_be_read
            assert bound.config_spec.tcgen05.grouped_worklist_default_refused
            default = bound.config_spec.default_config()
            assert default.get("tcgen05_grouped_mode") is None
            assert default.block_sizes == [128, 16, 16]
            code = bound.to_code(default)
            assert "tcgen05_grouped_static_persistent" not in code
            assert f"._helion_cute_index_reach = ({2**31 - 1}, [" in code
            with pytest.raises(
                BackendUnsupported,
                match="needs an output that is none of the kernel's reads",
            ):
                bound.to_code(seeds[0])
            wide = helion.kernel(
                module._explicit_offset_mm,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
                cute_segmented_matmul_tiling=True,
                index_dtype=torch.int64,
            )._bind_isolated(args)
            analysis, seeds = analysis_and_worklist_seeds(wide)
            assert analysis is None
            assert seeds == []
            default = wide.config_spec.default_config()
            assert default.get("tcgen05_grouped_mode") is None
            assert default.block_sizes == [128, 16, 16]
            code = wide.to_code(default)
            assert "tcgen05_grouped_static_persistent" not in code
            # (64-bit row indices reach every element: no limit is stated)
            assert "_helion_cute_index_reach" not in code
            return

        for static_shapes, listed in ((True, 0), (False, 22)):
            bound = _bind_int32(
                module._explicit_offset_mm,
                args,
                static_shapes=static_shapes,
            )
            analysis, seeds = analysis_and_worklist_seeds(bound)
            assert analysis is not None
            assert not analysis.index_reach_proven
            assert len(seeds) == listed
            default = bound.config_spec.default_config()
            assert default.get("tcgen05_grouped_mode") is None
            assert default.block_sizes == [128, 16, 16]
            with pytest.raises(
                BackendUnsupported,
                match="needs an output that is none of the kernel's reads",
            ):
                bound.to_code(_selected_config(64))


@pytest.mark.parametrize("output", ["own", "selected", "view"])
def test_shared_rhs_worklist_behind_a_host_call_is_judged_by_what_is_known(
    output: str,
) -> None:
    """A call of the host code that the compiler does not know may restride
    what it reaches, so the reach of the row indices is not proven behind it
    and the kernel is the worklist that the storage of its output makes it,
    the default of a 256-row buffer. The bind no longer records an
    allocation of the kernel's own ahead of the call, so its output is not
    proved fresh, and nothing is known against it: the worklist compiles. A
    selection of that allocation or the packed input can return an input,
    and so can a view of the selection: the worklist is refused where it is
    compiled, by the storages that the bind keeps of what the selection can
    return, and no worklist is promoted for such a bind: its default is the
    one it has without the worklist, and compiles.

    An immutable descriptor of the packed input needs the proof at every
    bind, so the allocation ahead of the call gets none: a one-CTA worklist,
    which needs one, is refused, and the CTA pair that keeps one where the
    output is proved fresh compiles on the descriptor that the device
    rewrites for each group."""
    source = inspect.getsource(_explicit_offset_mm)
    signature = "a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor\n"
    own = "out = torch.zeros((m, n), dtype=a.dtype, device=a.device)"
    assert source.count(signature) == 1
    assert source.count(own) == 1
    allocation = {
        "own": own,
        "selected": f"if select > 0:\n        {own}\n    else:\n        out = a",
        "view": (
            f"if select > 0:\n        {own}\n    else:\n        out = a\n"
            "    out = out[:m]"
        ),
    }[output]
    module = PyCodeCache.load(
        "import torch\nimport helion.language as hl\n\n\n"
        "def _unknown() -> None:\n"
        '    """A function of the host code that the compiler does not know."""\n\n\n'
        + source.replace(
            signature,
            "a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, select: int\n",
        ).replace(own, f"{allocation}\n    _unknown()")
    )
    args = (
        torch.empty((256, 128), dtype=torch.bfloat16),
        torch.empty((128, 128), dtype=torch.bfloat16),
        torch.tensor([0, 0, 1, 129, 256], dtype=torch.int32),
        1,
    )
    with _target():
        bound = _bind_int32(
            module._explicit_offset_mm,
            args,
            static_shapes=True,
        )
        assert bound.host_function is not None
        analysis = analyze_tcgen05_grouped_worklist(
            bound.env, bound.host_function.device_ir, bound.config_spec.matmul_facts[0]
        )
        assert analysis is not None
        assert not analysis.index_reach_proven
        default = bound.config_spec.default_config()
        if output != "own":
            assert default.get("tcgen05_grouped_mode") is None
            assert default.block_sizes == [128, 16, 16]
            assert "tcgen05_grouped_static_persistent" not in bound.to_code(default)
            with pytest.raises(
                BackendUnsupported,
                match="needs an output that is none of the kernel's reads",
            ):
                bound.to_code(_selected_config(64))
            return
        assert default.block_sizes == [256, 128, 64]
        assert default["tcgen05_grouped_mode"] == "worklist_nm"
        assert any(
            plan["kind"] == "tcgen05_grouped_static_persistent"
            for plan in _plans(bound.to_code(default))
        )

        def worklists(bound: BoundKernel[Any]) -> tuple[helion.Config, helion.Config]:
            """A one-CTA worklist seed, and the seed of the CTA pair whose
            packed input the planner keeps on an immutable descriptor."""
            seeds = [
                seed
                for seed in bound.config_spec.compiler_seed_configs
                if seed.get("tcgen05_grouped_mode") == "worklist_nm"
            ]
            one_cta = next(seed for seed in seeds if seed["tcgen05_cluster_m"] == 1)
            pair = next(
                seed
                for seed in seeds
                if seed["tcgen05_cluster_m"] == 2
                and seed.block_sizes == [256, 128, 128]
                and seed["tcgen05_ab_stages"] == 3
            )
            return one_cta, pair

        # (the view of the packed input that the device rewrites a descriptor for)
        rewritten = "tcgen05_grouped_tensormap_real_b"
        one_cta, pair = worklists(bound)
        with pytest.raises(
            BackendUnsupported, match="one-CTA device worklists require an immutable"
        ):
            bound.to_code(one_cta)
        assert rewritten in bound.to_code(pair)
        # Without the call the allocation is recorded and the output proved
        # fresh: the same two seeds keep the packed input's descriptor.
        proven = _bind_int32(
            PyCodeCache.load(
                "import torch\nimport helion.language as hl\n"
                + source.replace(
                    signature,
                    "a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, select: int\n",
                )
            )._explicit_offset_mm,
            args,
            static_shapes=True,
        )
        one_cta, pair = worklists(proven)
        assert rewritten not in proven.to_code(one_cta)
        assert rewritten not in proven.to_code(pair)


def test_shared_rhs_worklist_rejects_unknown_device_call() -> None:
    args = _inputs()
    bound = _bind(_explicit_offset_mm, args)
    host = bound.host_function
    assert host is not None
    fact = bound.config_spec.matmul_facts[0]
    assert analyze_tcgen05_grouped_worklist(bound.env, host.device_ir, fact) is not None
    root = host.device_ir.graphs[host.device_ir.root_ids[0]].graph

    def opaque() -> None:
        raise AssertionError("analysis must not execute the opaque call")

    with root.inserting_before(next(iter(root.nodes))):
        root.call_function(opaque)
    assert analyze_tcgen05_grouped_worklist(bound.env, host.device_ir, fact) is None


def test_shared_rhs_worklist_rejects_unaligned_input_pointer() -> None:
    a, b, offsets = _inputs()
    b = torch.empty(b.numel() + 1, dtype=b.dtype)[1:].view(b.shape)
    args = (a, b, offsets)
    with _target():
        bound = _bind(grouped_gemm_jagged.fn, args)
        with pytest.raises(
            BackendUnsupported,
            match="aligned_shared_rhs_bases|RHS TMA pipeline was disabled",
        ):
            bound.to_code(_selected_config(64))


@dataclasses.dataclass
class _OffsetPointer:
    values: torch.Tensor
    offset: int = 0

    def __add__(self, offset: object) -> _OffsetPointer:
        return _OffsetPointer(self.values, self.offset + int(cast("Any", offset)))

    def load(self) -> torch.Tensor:
        return self.values[self.offset]


_METADATA_THREAD_NAMES = {
    "tcgen05_grouped_metadata_thread_idx": "cute.arch.thread_idx()",
    "tcgen05_grouped_metadata_block_dim": "cute.arch.block_dim()",
}


def _offset_initializer_statements(tree: ast.Module) -> list[ast.stmt]:
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    setup = next(
        node
        for node in function.body
        if isinstance(node, (ast.If, ast.For))
        and any(
            isinstance(child, ast.Assign)
            and ast.unparse(child.targets[0]) == "tcgen05_grouped_raw_start"
            for child in node.body
        )
    )
    if isinstance(setup, ast.If):
        return [setup]
    assert isinstance(setup.target, ast.Name)
    assert setup.target.id == "tcgen05_grouped_metadata_group"
    assert isinstance(setup.iter, ast.Call)
    assert ast.unparse(setup.iter.func) == "cutlass.range"
    assert len(setup.iter.args) == 3
    assert ast.unparse(setup.iter.args[0]) == (
        "tcgen05_grouped_metadata_thread_idx[0] + "
        "tcgen05_grouped_metadata_block_dim[0] * "
        "(tcgen05_grouped_metadata_thread_idx[1] + "
        "tcgen05_grouped_metadata_block_dim[1] * "
        "tcgen05_grouped_metadata_thread_idx[2])"
    )
    assert ast.unparse(setup.iter.args[2]) == (
        "tcgen05_grouped_metadata_block_dim[0] * "
        "tcgen05_grouped_metadata_block_dim[1] * "
        "tcgen05_grouped_metadata_block_dim[2]"
    )
    assert [
        (keyword.arg, ast.literal_eval(keyword.value))
        for keyword in setup.iter.keywords
    ] == [("unroll", 1)]
    assert not any(
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cute.arch.sync_threads"
        for statement in setup.body
        for node in ast.walk(statement)
    )
    assert (
        ast.unparse(function.body[function.body.index(setup) + 1])
        == "cute.arch.sync_threads()"
    )
    prologue = [
        node
        for node in function.body[: function.body.index(setup)]
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) in _METADATA_THREAD_NAMES
    ]
    assert len(prologue) == 2
    for node in prologue:
        assert (
            ast.unparse(node.value)
            == _METADATA_THREAD_NAMES[ast.unparse(node.targets[0])]
        )
    return [*prologue, setup]


def _run_offset_initializer(
    statements: list[ast.stmt], namespace: dict[str, Any]
) -> None:
    """Execute the real initializer across a physical 3D block and check owners."""
    observed: list[int] = []

    class Observe(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.Assign | list[ast.stmt]:
            target = node.targets[0]
            if (
                isinstance(target, ast.Subscript)
                and ast.unparse(target.value) == "tcgen05_grouped_starts"
                and isinstance(node.value, ast.Call)
                and ast.unparse(node.value)
                == "cutlass.Int32(tcgen05_grouped_visible_start)"
            ):
                record = ast.Expr(
                    ast.Call(
                        ast.Name("_observe_group", ast.Load()),
                        [deepcopy(target.slice)],
                        [],
                    )
                )
                return [node, record]
            return node

    tree = Observe().visit(ast.Module(body=deepcopy(statements), type_ignores=[]))
    code = compile(ast.fix_missing_locations(tree), "<device-offsets>", "exec")
    namespace["_observe_group"] = lambda group: observed.append(int(group))
    namespace["cutlass"].range = lambda *args, **kwargs: range(
        *(int(arg) for arg in args)
    )
    shape = (2, 2, 2)
    namespace["cute"].arch.block_dim = lambda: shape
    for coordinate in itertools.product(*(range(size) for size in shape)):
        namespace["cute"].arch.thread_idx = lambda coordinate=coordinate: coordinate
        exec(code, namespace)
    assert sorted(observed) == list(range(namespace["tcgen05_grouped_starts"].numel()))


def _serial_offset_initializer(tree: ast.Module) -> ast.Module:
    """Expand only independent parallel metadata owners into the old leader form.

    This retains every typed load, signed clipping operation, and record store.
    All other generated code still participates in the exact AST comparison.
    """
    result = deepcopy(tree)
    statements = _offset_initializer_statements(result)
    setup = statements[-1]
    if not isinstance(setup, ast.For):
        return result
    assert isinstance(setup.iter, ast.Call) and isinstance(setup.target, ast.Name)
    groups = ast.literal_eval(setup.iter.args[1])
    assert type(groups) is int and groups > 0
    group_name = setup.target.id
    body: list[ast.stmt] = []
    for group in range(groups):

        class Group(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name, *, group: int = group) -> ast.expr:
                return ast.Constant(group) if node.id == group_name else node

            def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
                updated = self.generic_visit(node)
                assert isinstance(updated, ast.BinOp)
                node = updated
                if isinstance(node.left, ast.Constant) and isinstance(
                    node.right, ast.Constant
                ):
                    if (
                        type(node.left.value) is int
                        and type(node.right.value) is int
                        and isinstance(node.op, ast.Add)
                    ):
                        return ast.Constant(node.left.value + node.right.value)
                return node

        body.extend(Group().visit(deepcopy(node)) for node in setup.body)
    leader = ast.parse(
        "if cute.arch.thread_idx()[0] == 0 and cute.arch.thread_idx()[1] == 0 and cute.arch.thread_idx()[2] == 0:\n    pass"
    ).body[0]
    assert isinstance(leader, ast.If)
    leader.body = body
    function = next(
        node
        for node in result.body
        if isinstance(node, ast.FunctionDef) and setup in node.body
    )
    remainder = [node for node in function.body if node not in statements]
    assert not any(
        isinstance(node, ast.Name) and node.id in _METADATA_THREAD_NAMES
        for statement in remainder
        for node in ast.walk(statement)
    )
    function.body = [
        leader if node is setup else node
        for node in function.body
        if node not in statements[:-1]
    ]
    return result


@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
def test_emitted_device_metadata_preserves_clipped_signed_ranges(
    offset_dtype: torch.dtype,
) -> None:
    """The worklist's table for the function that the segmented-matmul
    normalization writes: the clamps of a group's start and extent in the
    offsets' type, then the narrowing to the row indices' type.  That is the
    rewritten function's result, which every config of the kernel compiles,
    and not in every case the source's: the source's 64-bit start meets
    32-bit row indices as its low 32 bits, with no clamp in front (KNOWN_GAPS.md,
    cute-segmented-matmul-clamps-wide-offsets;
    ``test_rewrite_clamps_a_wide_start_that_the_source_narrows`` holds the two
    results side by side)."""
    a, b, offsets = _inputs()
    args = (a, b, offsets.to(offset_dtype))
    with _target():
        bound = _bind(_offset_mm, args)
        source = bound.to_code(_selected_config(64))
    statements = _offset_initializer_statements(ast.parse(source))

    def convert(value: object, dtype: torch.dtype) -> torch.Tensor:
        return (
            value.to(dtype)
            if isinstance(value, torch.Tensor)
            else torch.tensor(value, dtype=dtype)
        )

    limits = torch.iinfo(offset_dtype)
    routings = [
        [-50, 700, 1000, 1000, 1001],
        [4, 131, 131, 7, 617],
        [limits.min, -1, 640, limits.max, 0],
        [31, limits.min + 8, limits.max, limits.max, 0],
    ]
    # The entry's offsets: the source's first group is row 0, and the table
    # holds no row of it.
    wide = -(2**32)
    entry_routing = [wide, wide + 1, wide + 1, wide + 1, wide + 1]
    if offset_dtype == torch.int64:
        routings.append(entry_routing)
    for routing in routings:
        values = torch.tensor(routing, dtype=offset_dtype)
        starts = torch.zeros(4, dtype=torch.int32)
        sizes = torch.zeros((4, 4), dtype=torch.int32)
        namespace = {
            "cutlass": SimpleNamespace(
                Int32=lambda value: convert(value, torch.int32),
                Int64=lambda value: convert(value, torch.int64),
            ),
            "cute": SimpleNamespace(arch=SimpleNamespace(thread_idx=lambda: (0, 0, 0))),
            "offsets": SimpleNamespace(
                iterator=_OffsetPointer(values), layout=SimpleNamespace(stride=(1,))
            ),
            "tcgen05_grouped_starts": starts,
            "tcgen05_grouped_problem_sizes": sizes,
        }
        _run_offset_initializer(statements, namespace)
        # Subtraction has the input integer dtype. The segment loop's rows in
        # front of row 0 are dropped by the rewritten function's clamps of the
        # start and the length in that dtype, and the clamped values meet its
        # row indices in the indices' type, where 64-bit values narrow; the
        # row loop visits 640 rows. Python's wider sum below enumerates the
        # logical signed range without overflowing its endpoint.
        row_dtype = bound.env.index_dtype
        raw_starts = values[:-1]
        lengths = (values[1:] - raw_starts).clamp_min(0)
        row_starts = raw_starts.clamp_min(0).to(row_dtype).tolist()
        row_lengths = (
            (lengths + raw_starts.clamp_max(0)).clamp_min(0).to(row_dtype).tolist()
        )
        for group, (start, length) in enumerate(
            zip(row_starts, row_lengths, strict=True)
        ):
            first = min(max(start, 0), 640)
            count = sum(
                start <= row < start + min(max(length, 0), 640) for row in range(640)
            )
            assert int(starts[group]) == first
            assert sizes[group].tolist() == [352, count, 128, 1]
        if routing is entry_routing:
            assert sizes[0].tolist() == [352, 0, 128, 1]


def _kernel_function(tree: ast.Module) -> ast.FunctionDef:
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )


def _merge_statements(function: ast.FunctionDef) -> list[ast.If]:
    return [
        node
        for node in function.body
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Assign)
            and ast.unparse(child.targets[0]) == "tcgen05_grouped_merge_head"
            for child in node.body
        )
    ]


@pytest.mark.parametrize("kernel", ["offsets", "persistent"])
def test_adjacent_segments_merge_in_the_device_table(kernel: str) -> None:
    # A group whose rows start where the previous group's end is the same
    # interval of the packed rows (shared weights, identity store): one
    # thread folds it into the head of its run after the table is built, so
    # the scheduler tiles the run once and pads only its end.  Run on the
    # emitted statements: the rows covered, and how often, stay the same,
    # the starts stay, and no tile is added.
    function = _offset_mm if kernel == "offsets" else grouped_gemm_jagged_persistent.fn
    with _target():
        bound = _bind(function, _inputs())
        source = bound.to_code(_selected_config(64))
    assert _plans(source)[0]["merge_adjacent_rows"] is True
    body = _kernel_function(ast.parse(source)).body
    (merge,) = _merge_statements(_kernel_function(ast.parse(source)))
    position = next(
        index for index, node in enumerate(body) if ast.dump(node) == ast.dump(merge)
    )
    # Behind the barrier of the table's writers, ahead of one of its own.
    assert ast.unparse(body[position - 1]) == "cute.arch.sync_threads()"
    assert ast.unparse(body[position + 1]) == "cute.arch.sync_threads()"
    code = compile(
        ast.fix_missing_locations(ast.Module(body=[deepcopy(merge)], type_ignores=[])),
        "<device-merge>",
        "exec",
    )

    def as_int32(value: object) -> torch.Tensor:
        # A load is a value: no view of the table it was read from.
        return torch.as_tensor(value).to(torch.int32).clone()

    def run(table: list[tuple[int, int]], thread: tuple[int, int, int]) -> list[int]:
        starts = torch.tensor([start for start, _rows in table], dtype=torch.int32)
        sizes = torch.tensor(
            [[352, rows, 128, 1] for _start, rows in table], dtype=torch.int32
        )
        namespace = {
            "cutlass": SimpleNamespace(
                Int32=as_int32,
                range=lambda first, last, unroll: range(int(first), int(last)),
            ),
            "cute": SimpleNamespace(arch=SimpleNamespace(thread_idx=lambda: thread)),
            "tcgen05_grouped_starts": starts,
            "tcgen05_grouped_problem_sizes": sizes,
        }
        exec(code, namespace)
        assert starts.tolist() == [start for start, _rows in table]
        assert sizes[:, [0, 2, 3]].tolist() == [[352, 128, 1]] * len(table)
        return sizes[:, 1].tolist()

    def cover(table: list[tuple[int, int]]) -> list[int]:
        counts = [0] * 640
        for start, rows in table:
            for row in range(start, start + rows):
                counts[row] += 1
        return counts

    def tiles(table: list[tuple[int, int]], tile: int) -> int:
        return sum(-(-rows // tile) for _start, rows in table)

    for table, merged in (
        # A prefix sum with an empty group: one interval.
        ([(0, 0), (0, 1), (1, 128), (129, 511)], [640, 0, 0, 0]),
        # A gap, then an adjacent pair.
        ([(0, 100), (120, 80), (200, 0), (200, 440)], [100, 520, 0, 0]),
        # An overlap and a group behind its predecessor keep their tiles.
        ([(5, 166), (171, 0), (9, 278), (287, 300)], [166, 0, 578, 0]),
        ([(0, 200), (150, 100), (250, 50), (0, 0)], [200, 150, 0, 0]),
        # Nothing to do.
        ([(7, 0), (7, 0), (7, 0), (7, 0)], [0, 0, 0, 0]),
        ([(0, 64), (128, 64), (256, 64), (384, 64)], [64, 64, 64, 64]),
    ):
        rows = run(table, (0, 0, 0))
        assert rows == merged, table
        after = [
            (start, count) for (start, _rows), count in zip(table, rows, strict=True)
        ]
        assert cover(after) == cover(table)
        for tile in (64, 128, 256):
            assert tiles(after, tile) <= tiles(table, tile)
        # Only one thread of the block merges.
        for thread in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            assert run(table, thread) == [count for _start, count in table]


def test_per_group_weights_keep_their_segments() -> None:
    # A row's product depends on its group's weight: adjacent groups are not
    # one interval.
    args = (
        torch.empty((640, 128), dtype=torch.bfloat16),
        torch.empty((8, 352, 128), dtype=torch.bfloat16),
        torch.full((8,), 80, dtype=torch.int32),
    )
    with _target():
        bound = _device_split_sizes_kernel._bind_isolated(args)
        source = bound.to_code(_selected_config(64))
    assert "tcgen05_grouped_starts" in source
    assert "merge_adjacent_rows" not in _plans(source)[0]
    assert not _merge_statements(_kernel_function(ast.parse(source)))


def test_only_the_plain_device_worklist_rewrites_its_table() -> None:
    # The merge of adjacent intervals and the kernel's zeros over the rows
    # no group covers rewrite and read the device table of the plain
    # worklist. The worklist forms that read the table another way keep it
    # as their prologue builds it, and under the hardware CLC a cluster
    # whose work another one takes is cancelled before it starts: its share
    # of the uncovered rows would keep what ``torch.empty`` left.
    def holds(
        *,
        grouped: dict[str, object] | None = None,
        store: dict[str, object] | None = None,
        proof: dict[str, object] | None = None,
    ) -> bool:
        plan = SimpleNamespace(
            a_producer_plan=None,
            source_starts=None,
            offsets_implicit_zero=False,
            mailbox_clc=False,
        )
        vars(plan).update(grouped or {})
        worklist_store = SimpleNamespace(
            row_placement=None, program=None, grouped_epilogue=None
        )
        vars(worklist_store).update(store or {})
        grouped_proof = SimpleNamespace(
            worklist_store=worklist_store,
            dual_b=None,
            worklist_lhs=SimpleNamespace(a_producer=None),
        )
        vars(grouped_proof).update(proof or {})
        return _grouped_table_holds_the_stored_rows(
            cast("Any", plan), cast("Any", grouped_proof)
        )

    assert holds()
    assert holds(proof={"worklist_lhs": None})
    for form in (
        {"mailbox_clc": True},
        {"offsets_implicit_zero": True},
        {"source_starts": "tcgen05_grouped_source_starts"},
        {"a_producer_plan": object()},
    ):
        assert not holds(grouped=form), form
    for form in (
        {"row_placement": object()},
        {"program": object()},
        {"grouped_epilogue": object()},
    ):
        assert not holds(store=form), form
    for form in (
        {"dual_b": object()},
        {"worklist_lhs": SimpleNamespace(a_producer=object())},
        {"worklist_store": None},
    ):
        assert not holds(proof=form), form


def _zero_statements(function: ast.FunctionDef) -> list[ast.stmt]:
    """The statements by which the kernel zeroes the rows no group covers."""
    prefix = "tcgen05_grouped_zero_"
    return [
        node
        for node in function.body
        if (
            isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]).startswith(prefix)
        )
        or (isinstance(node, ast.If) and prefix in ast.unparse(node.test))
    ]


def _host_function_source(source: str) -> str:
    return ast.unparse(
        next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef)
            and not node.name.startswith("_helion_")
        )
    )


@pytest.mark.parametrize("kernel", ["offsets", "persistent"])
def test_the_kernel_zeroes_the_rows_no_group_covers(kernel: str) -> None:
    # ``out = torch.zeros(...)`` keeps the rows outside every group at zero.
    # The worklist stores every row a group covers, so the kernel zeroes the
    # others itself and the host fill (a fill kernel over the whole output
    # ahead of the product) becomes ``empty``.  Run on the emitted
    # statements, for every CTA and thread of a launch: each element of an
    # uncovered row is zeroed once, in whole aligned packets, and no covered
    # row is touched.
    function = _offset_mm if kernel == "offsets" else grouped_gemm_jagged_persistent.fn
    with _target():
        bound = _bind(function, _inputs())
        source = bound.to_code(_selected_config(64))
    assert _plans(source)[0]["zero_uncovered_rows"] is True
    host = _host_function_source(source)
    assert "torch.zeros" not in host and "torch.empty(" in host
    assert "_helion_zero_fill" not in source
    body = _kernel_function(ast.parse(source)).body
    statements = _zero_statements(_kernel_function(ast.parse(source)))
    (merge,) = _merge_statements(_kernel_function(ast.parse(source)))
    position = next(
        index for index, node in enumerate(body) if ast.dump(node) == ast.dump(merge)
    )
    # Behind the merge's barrier: the walk reads the final table.
    assert ast.unparse(body[position + 1]) == "cute.arch.sync_threads()"
    assert [ast.dump(node) for node in body[position + 2 :][: len(statements)]] == [
        ast.dump(node) for node in statements
    ]
    code = compile(
        ast.fix_missing_locations(
            ast.Module(body=deepcopy(statements), type_ignores=[])
        ),
        "<device-zero-uncovered>",
        "exec",
    )
    rows, columns, width = 640, 352, 8

    class Pointer:
        def __init__(self, offset: int) -> None:
            self.offset = offset

        def __add__(self, offset: object) -> Pointer:
            return Pointer(self.offset + int(cast("int", offset)))

    def run(
        table: list[tuple[int, int]],
        grid: tuple[int, int, int],
        dim: tuple[int, int, int],
    ) -> torch.Tensor:
        written = torch.zeros(rows * columns, dtype=torch.int32)

        def assume(value: int, divby: int) -> int:
            assert value % divby == 0 and divby == width
            return value

        def copy(atom: object, packet: object, target: tuple[Pointer, int]) -> None:
            pointer, count = target
            assert count == width
            written[pointer.offset : pointer.offset + count] += 1

        namespace = {
            "tcgen05_grouped_starts": torch.tensor(
                [start for start, _rows in table], dtype=torch.int32
            ),
            "tcgen05_grouped_problem_sizes": torch.tensor(
                [[columns, count, 128, 1] for _start, count in table],
                dtype=torch.int32,
            ),
            "out": SimpleNamespace(
                iterator=Pointer(0), layout=SimpleNamespace(stride=(columns, 1))
            ),
        }
        blocks = itertools.product(*(range(extent) for extent in reversed(grid)))
        for block in blocks:
            threads = itertools.product(*(range(extent) for extent in reversed(dim)))
            for thread in threads:
                arch = SimpleNamespace(
                    grid_dim=lambda: grid,
                    block_dim=lambda: dim,
                    block_idx=lambda block=block: block[::-1],
                    thread_idx=lambda thread=thread: thread[::-1],
                )
                cute = SimpleNamespace(
                    arch=arch,
                    assume=assume,
                    copy=copy,
                    make_tensor=lambda pointer, layout: (pointer, layout),
                    make_layout=lambda shape, stride: shape[0],
                    make_rmem_tensor=lambda shape, element: SimpleNamespace(
                        fill=lambda value: None
                    ),
                    make_copy_atom=lambda *args, **kwargs: None,
                    nvgpu=SimpleNamespace(CopyUniversalOp=lambda: None),
                )
                cutlass = SimpleNamespace(
                    Int32=int,
                    Boolean=bool,
                    BFloat16=float,
                    range=lambda first, last, step=1, unroll=1: range(
                        first, last, step
                    ),
                )
                exec(code, {**namespace, "cute": cute, "cutlass": cutlass})
        return written.view(rows, columns)

    for table in (
        # Merged tables.  One interval over every row: nothing to zero.
        [(0, 640), (0, 0), (1, 0), (129, 0)],
        # Uncovered rows ahead of, between and behind the intervals.
        [(5, 95), (120, 400), (200, 0), (200, 0)],
        # Another order, an overlap, an interval that is not the head.
        [(300, 340), (0, 100), (50, 150), (0, 0)],
        # No group has a row: every row is zeroed.
        [(7, 0), (7, 0), (7, 0), (7, 0)],
    ):
        covered = torch.zeros(rows, dtype=torch.bool)
        for start, count in table:
            covered[start : start + count] = True
        expected = (~covered).to(torch.int32)[:, None].expand(rows, columns)
        # CTA pairs of 8-warp blocks, one CTA whose second warp is half a
        # warp, and more CTAs than rows on blocks narrower than a warp.
        for grid, dim in (
            ((2, 1, 3), (32, 8, 1)),
            ((1, 1, 1), (48, 1, 1)),
            ((2, 1, 400), (4, 2, 1)),
        ):
            assert torch.equal(run(table, grid, dim), expected), (table, grid)


def test_an_output_the_kernel_does_not_own_keeps_its_fill() -> None:
    # No zeros to write (``torch.empty``) and rows that depend on their group
    # (per-group weights): the kernel leaves the output's other rows alone.
    with _target():
        source = _bind(grouped_gemm_jagged.fn, _inputs()).to_code(_selected_config(64))
    assert "zero_uncovered_rows" not in _plans(source)[0]
    assert not _zero_statements(_kernel_function(ast.parse(source)))

    args = (
        torch.empty((640, 128), dtype=torch.bfloat16),
        torch.empty((8, 352, 128), dtype=torch.bfloat16),
        torch.full((8,), 80, dtype=torch.int32),
    )
    with _target():
        source = _device_split_sizes_kernel._bind_isolated(args).to_code(
            _selected_config(64)
        )
    assert "zero_uncovered_rows" not in _plans(source)[0]
    assert not _zero_statements(_kernel_function(ast.parse(source)))


def test_a_kernel_written_fill_is_touched_by_the_worklist_store_alone() -> None:
    # The kernel's zeros replace the host fill only where the worklist store
    # is the device's one access to the filled storage: a second reader, or
    # another name for the storage, could see the rows before they are
    # written.  (The host side, a fill bound once that no host statement
    # reads ahead of the kernel, is ``prove_host_zero_fills``'s own rule.)
    bound = _bind(_offset_mm, _inputs())
    host = bound.host_function
    assert host is not None
    config = bound.config_spec.default_config()

    def proof(graphs: list[GraphInfo], store: Node) -> ZeroFill | None:
        output = cast("Node", store.args[0]).meta["val"]
        return kernel_written_zero_fill(host, bound.env, config, output, graphs, store)

    def copies() -> tuple[list[GraphInfo], Node]:
        graphs = [info.copy() for info in host.device_ir.graphs]
        (store,) = (
            node
            for info in graphs
            for node in info.graph.nodes
            if node.target is memory_ops.store
        )
        return graphs, store

    graphs, store = copies()
    fill = proof(graphs, store)
    assert fill is not None
    assert (fill.target, fill.factory) == ("out", "zeros")
    assert fill.statement.startswith("out = torch.zeros(")
    tensor = cast("Node", store.args[0])

    # Another device user of the filled tensor.
    graphs, store = copies()
    tensor = cast("Node", store.args[0])
    with tensor.graph.inserting_after(tensor):
        tensor.graph.call_function(torch.sum, (tensor,))
    assert proof(graphs, store) is None

    # Another name for the storage.
    graphs, store = copies()
    tensor = cast("Node", store.args[0])
    with tensor.graph.inserting_after(tensor):
        alias = tensor.graph.call_function(_tracing_ops._host_tensor, ("alias",))
    alias.meta["val"] = tensor.meta["val"].view(-1)
    assert proof(graphs, store) is None

    # The store is not in the graphs being generated.
    graphs, _store = copies()
    _other, store = copies()
    assert proof(graphs, store) is None

    # A tensor the host does not fill: an operand.
    graphs, store = copies()
    operand = next(
        node
        for info in graphs
        for node in info.graph.nodes
        if node.target is _tracing_ops._host_tensor and node is not store.args[0]
    )
    assert (
        kernel_written_zero_fill(
            host, bound.env, config, operand.meta["val"], graphs, store
        )
        is None
    )


def test_the_uncovered_rows_walk_needs_whole_aligned_packets() -> None:
    env = cast(
        "Any", SimpleNamespace(device=torch.device("cpu"), known_equal=operator.eq)
    )
    fill = cast("Any", object())

    def plan(
        output: torch.Tensor, rows: int = 640, columns: int = 352
    ) -> GroupedUncoveredRowsPlan | None:
        return uncovered_rows_plan(
            output, "out", fill, rows=rows, columns=columns, env=env
        )

    found = plan(torch.empty((640, 352), dtype=torch.bfloat16))
    assert found is not None
    assert (found.element, found.width) == ("cutlass.BFloat16", 8)
    wide = plan(torch.empty((640, 352), dtype=torch.float32))
    assert wide is not None and wide.width == 4
    # A row that is not a whole number of 16-byte stores.
    assert plan(torch.empty((640, 356), dtype=torch.bfloat16), columns=356) is None
    assert plan(torch.empty((640, 354), dtype=torch.float32), columns=354) is None
    # Another shape than the product's, a view, a dtype without a packet.
    assert plan(torch.empty((640, 704), dtype=torch.bfloat16)) is None
    assert plan(torch.empty((640, 704), dtype=torch.bfloat16)[:, ::2]) is None
    assert plan(torch.empty((641, 352), dtype=torch.bfloat16)[1:]) is None
    assert plan(torch.empty((640, 352), dtype=torch.int8)) is None
    # Int32 counts the elements.
    big = SimpleNamespace(
        dtype=torch.bfloat16,
        ndim=2,
        layout=torch.strided,
        device=torch.device("cpu"),
        is_contiguous=lambda: True,
        storage_offset=lambda: 0,
        shape=(1 << 16, 1 << 15),
    )
    assert plan(cast("Any", big), rows=1 << 16, columns=1 << 15) is None
    assert plan(cast("Any", big), rows=(1 << 16) - 8, columns=1 << 15) is None


@pytest.mark.parametrize("column_major", [False, True])
def test_shared_rhs_runtime_validation_checks_rank_stride_and_alignment(
    column_major: bool,
) -> None:
    a = torch.empty((640, 128), dtype=torch.bfloat16)
    b = (
        torch.empty((352, 128), dtype=torch.bfloat16).T
        if column_major
        else torch.empty((128, 352), dtype=torch.bfloat16)
    )
    plan: dict[str, object] = {
        "lhs_idx": 0,
        "rhs_idx": 1,
        "shared_rhs": True,
        "orientation": "nm",
        "dynamic_ab_tensormaps": True,
        "dynamic_ab_tensormap_rank": 2,
        "m_size": 640,
        "n_size": 352,
        "k_total_size": 128,
    }

    def tensor_arg(
        plan: dict[str, object], args: tuple[object, ...], key: str, operand: str
    ) -> torch.Tensor:
        return cast("torch.Tensor", args[cast("int", plan[key])])

    with patch(
        "helion.runtime.cute.launcher._tcgen05_grouped_dynamic_ab_tensor_arg",
        tensor_arg,
    ):
        _validate_tcgen05_grouped_dynamic_ab_tensormaps(plan, (a, b))
        bad = torch.as_strided(
            torch.empty(b.numel() + 1, dtype=b.dtype)[1:], b.shape, b.stride()
        )
        with pytest.raises(BackendUnsupported, match="16-byte-aligned"):
            _validate_tcgen05_grouped_dynamic_ab_tensormaps(plan, (a, bad))
        with pytest.raises(BackendUnsupported, match="matching rank-2"):
            _validate_tcgen05_grouped_dynamic_ab_tensormaps(plan, (a, b.unsqueeze(0)))


def _host_worklist(
    a_packed: torch.Tensor, b_grouped: torch.Tensor, work_tile_metadata: torch.Tensor
) -> torch.Tensor:
    """A grouped GEMM over a worklist that the host hands in: a row of
    ``work_tile_metadata`` is a group, the first of its rows in ``a_packed``,
    their number, and the number of rows stored."""
    m_total_aligned, k = a_packed.shape
    _g, n, k2 = b_grouped.shape
    assert k == k2
    assert work_tile_metadata.size(1) >= 4
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty(m_total_aligned, n, dtype=a_packed.dtype, device=a_packed.device)
    for work_tile, tile_m, tile_n in hl.tile(
        [work_tile_metadata.size(0), 256, n], block_size=[1, block_m, block_n]
    ):
        work_id = work_tile.begin
        group_id = work_tile_metadata[work_id, 0]
        global_m_start = work_tile_metadata[work_id, 1]
        valid_m = work_tile_metadata[work_id, 2]
        store_m = work_tile_metadata[work_id, 3]
        local_m = tile_m.index
        row_index = global_m_start + local_m
        valid_rows = local_m < valid_m
        store_rows = local_m < store_m
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            a_blk = hl.load(
                a_packed, [row_index, tile_k], extra_mask=valid_rows[:, None]
            )
            acc = torch.addmm(acc, a_blk, b_grouped[group_id, tile_n, tile_k].T)
        hl.store(
            out, [row_index, tile_n], acc.to(out.dtype), extra_mask=store_rows[:, None]
        )
    return out


# The worklists of the N,M orientation by the place where the launcher
# validates their A and B, which the grouped plan's key names: the dynamic
# TensorMaps of a shared (K, N) matrix and of a grouped (G, N, K) tensor
# under device offsets, the fixed TensorMaps of a host's worklist, the
# dynamic ones of a host's worklist whose kernel rewrites its maps, and the
# dynamic ones under the bounded output shift. Each is its kernel's function
# and settings, its config and the storage orders of B that the config plans
# a kernel for.
_WORKLIST_ROUTES: dict[
    str,
    tuple[str, Callable[..., Any], dict[str, bool], Callable[[], helion.Config], str],
] = {
    "shared": (
        "ab_tensormaps_arg",
        grouped_gemm_jagged.fn,
        {"static_shapes": False, "cute_segmented_matmul_tiling": True},
        lambda: _selected_config(64),
        "KN",
    ),
    "grouped": (
        "ab_tensormaps_arg",
        _device_offsets_kernel.fn,
        {"static_shapes": True},
        lambda: _selected_config(64),
        "KN",
    ),
    "fixed": (
        "fixed_tensormaps",
        _host_worklist,
        {"static_shapes": False},
        lambda: _selected_config(64, source_m_tile=224),
        "KN",
    ),
    # The same kernel on weights of an N that the two-CTA tile does not
    # divide: no fixed TensorMaps, the kernel rewrites its maps.
    "rewritten": (
        "ab_tensormaps_arg",
        _host_worklist,
        {"static_shapes": False},
        lambda: _selected_config(64, source_m_tile=224),
        "KN",
    ),
    # The bounded shift's full-allocation A takes a B stored along K alone.
    "bounded": (
        "bounded_output_shift",
        _grouped_offsets_k64.fn,
        {"static_shapes": True},
        lambda: grouped_d_shift_config("nm"),
        "K",
    ),
}


def _worklist_operands(
    route: str, along: str, *, wider: int = 0
) -> tuple[torch.Tensor, ...]:
    """The operands of a worklist whose B -- the one shared (K, N) matrix, or
    a grouped (G, N, K) tensor -- is stored along K or along N. One of the
    two is an allocation and the other the transpose of an allocation with N
    and K exchanged: both have the same sizes. ``wider`` adds columns to B's
    N."""

    def bf16(*sizes: int) -> torch.Tensor:
        return torch.empty(sizes, dtype=torch.bfloat16)

    if route == "shared":
        n = 352 + wider
        b = bf16(128, n) if along == "N" else bf16(n, 128).T
        return bf16(640, 128), b, torch.tensor([0, 0, 1, 129, 640], dtype=torch.int32)
    rows, groups, n, k, layout = {
        "grouped": (1024, 8, 256, 128, torch.arange(9, dtype=torch.int32) * 128),
        "fixed": (448, 2, 256, 128, [[0, 0, 224, 224], [1, 224, 200, 224]]),
        "rewritten": (448, 2, 384, 128, [[0, 0, 224, 224], [1, 224, 200, 224]]),
        "bounded": (640, 8, 512, 256, [0, 0, 1, 129, 257, 385, 513, 639, 640]),
    }[route]
    n += wider
    b = bf16(groups, n, k) if along == "K" else bf16(groups, k, n).transpose(1, 2)
    return bf16(rows, k), b, torch.as_tensor(layout, dtype=torch.int32)


@pytest.mark.parametrize("route", list(_WORKLIST_ROUTES))
def test_the_worklists_b_is_held_to_the_axis_its_bind_stages(
    route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the N,M orientation the worklist's B is the MMA's A. The bind
    takes it stored along K or along N, stages its tiles along that axis and
    records the axis in the A/B plan (``a_k_major``), and the wrapper stages
    the plan's axis whatever tensor a launch brings. A tensor of the same
    sizes stored along the other axis is another layout. A call of the kernel
    binds it anew; the host function of the first bind, handed it, is refused
    by the launcher's validator, which reads the axis from the kernel's
    plans, at each of the three places where the launcher calls it. A kernel
    that rewrites its maps under a host's worklist is held to the N and K it
    was compiled for before its axis is asked: weights of another N stored
    along the other axis fail both checks and are refused for their sizes.
    Nothing is launched: the launch is marshalled on a CPU, with host
    pointers for device ones and the launcher's device checks replaced."""
    site, function, settings, make_config, planned = _WORKLIST_ROUTES[route]
    # A worklist's row indices are spelled in its offsets' type, int32: the
    # kernel names it, whatever HELION_INDEX_DTYPE says.
    kernel = helion.kernel(
        function,
        backend="cute",
        autotune_effort="none",
        index_dtype=torch.int32,
        **settings,
    )
    with _target():
        bound = {along: kernel.bind(_worklist_operands(route, along)) for along in "KN"}
        assert bound["K"] is not bound["N"]
        sources = {}
        for along in "KN":
            assert kernel.bind(_worklist_operands(route, along)) is bound[along]
            if along in planned:
                sources[along] = bound[along].to_code(make_config())
            else:
                with pytest.raises(
                    BackendUnsupported,
                    match="full-allocation physical A requires contiguous grouped weights",
                ):
                    bound[along].to_code(make_config())
    mock_cute_launcher_runtime(
        monkeypatch, lambda dtype, address, space, *, assumed_align: address
    )
    monkeypatch.setattr(
        launcher,
        "_tcgen05_grouped_static_layout_arg",
        lambda plan, args: args[plan["layout_idx"]],
    )
    monkeypatch.setattr(
        launcher,
        "_tcgen05_grouped_dynamic_ab_tensor_arg",
        lambda plan, args, key, operand: args[plan[key]],
    )
    # A host's worklist is read before the A and B of a kernel that rewrites
    # its maps are validated, and no CUDA graph is being captured.
    monkeypatch.setattr(
        launcher, "_cuda_stream_capture_context", lambda device: (None, None)
    )

    # The launches that a host function issues: the device kernel, its
    # arguments and the grid.
    launches: list[tuple[Any, tuple[Any, ...], tuple[int, ...]]] = []

    def record(device_kernel: Any, grid: Any, *args: Any, **_: object) -> None:
        launches.append((device_kernel, args, (*grid, *(1,) * (3 - len(grid)))))

    for along in planned:
        other = "N" if along == "K" else "K"
        path = tmp_path / f"stored_along_{along}.py"
        path.write_text(sources[along])
        host = getattr(load_generated_module(path), kernel.fn.__name__)
        with _target():
            for order in (along, other):
                host(*_worklist_operands(route, order), _launcher=record)
        (device_kernel, as_bound, _), (_, the_other_way, grid) = launches[-2:]
        plans = device_kernel._helion_cute_wrapper_plans
        grouped = next(
            plan
            for plan in plans
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        ab = next(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
        assert grouped["orientation"] == ab["orientation"] == "nm"
        assert grouped.get("shared_rhs", False) is (route == "shared")
        sites = ("ab_tensormaps_arg", "fixed_tensormaps", "bounded_output_shift")
        assert [key for key in sites if grouped.get(key)] == [site]
        # The worklist's B is the A of the A/B plan, staged along K unless
        # the plan says otherwise.
        assert ab["lhs_idx"] == grouped["rhs_idx"]
        assert ab.get("a_k_major", True) is (along == "K")
        refusal = f"stored along {along}, the axis its binding stages"
        _validate_tcgen05_grouped_dynamic_ab_tensormaps(grouped, as_bound, plans)
        if route == "bounded":
            # The one route whose marshalling ends on a CPU: behind their
            # validations the others ask the device, for its SM count or for
            # an output that lies on it.
            launcher._build_cute_schema_and_args(device_kernel, as_bound, grid)
        with pytest.raises(BackendUnsupported, match=refusal):
            _validate_tcgen05_grouped_dynamic_ab_tensormaps(
                grouped, the_other_way, plans
            )
        with pytest.raises(BackendUnsupported, match=refusal):
            launcher._build_cute_schema_and_args(device_kernel, the_other_way, grid)
        if route == "fixed":
            # Weights of another N under fixed TensorMaps: that route compares
            # B's N itself, behind the validator. Along the bind's axis they
            # are refused for their sizes; along the other axis the axis is
            # asked first. (The text is the one of A and B: on a CPU the
            # route refuses the output of every launch behind them.)
            sizes = r"contiguous FP16/BF16 A\[Mtotal,K\] and B\[G,N,K\]"
            for order, text in ((along, sizes), (other, refusal)):
                weights = _worklist_operands(route, order, wider=256)[1]
                wider = list(as_bound)
                wider[grouped["rhs_idx"]] = weights
                with pytest.raises(BackendUnsupported, match=text):
                    launcher._build_cute_schema_and_args(
                        device_kernel, tuple(wider), grid
                    )
        if route != "rewritten":
            continue
        # Weights of another N: refused for their sizes along the bind's
        # axis, and along the other axis too, where the launch fails both
        # checks.
        other_n = "of the N and K the kernel was compiled for"
        for order in (along, other):
            wider = list(as_bound)
            wider[grouped["rhs_idx"]] = _worklist_operands(route, order, wider=128)[1]
            with pytest.raises(BackendUnsupported, match=other_n):
                _validate_tcgen05_grouped_dynamic_ab_tensormaps(
                    grouped, tuple(wider), plans
                )
            with pytest.raises(BackendUnsupported, match=other_n):
                launcher._build_cute_schema_and_args(device_kernel, tuple(wider), grid)


# GPU numerics of the shared-RHS grouped GEMM: device offsets and graph
# replay (sm_100 family).


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("column_major", [False, True])
def test_shared_rhs_device_offsets_and_graph_replay(
    dtype: torch.dtype, offset_dtype: torch.dtype, column_major: bool
) -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100-family TCGEN05 required")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(731)
    a = torch.randn((313, 128), device=device, dtype=dtype, generator=generator)
    b = torch.randn(
        (352, 128) if column_major else (128, 352),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    if column_major:
        b = b.T
    offsets = torch.tensor([0, 0, 1, 129, 313], device=device, dtype=offset_dtype)
    args = (a, b, offsets)
    kernel = helion.kernel(
        _offset_mm,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    )
    bound = kernel.bind(args)
    config = _selected_config(64)
    config.config["tcgen05_ab_stages"] = 6
    source = bound.to_code(config)
    assert "'shared_rhs': True" in source
    assert "'merge_adjacent_rows': True" in source
    # ``out = torch.zeros(...)``: the kernel zeroes the rows no group covers
    # (the replays below leave other rows uncovered each time, over the
    # products of the replay before).
    assert "'zero_uncovered_rows': True" in source
    assert "_helion_zero_fill" not in source
    assert "cute.gemm(" in source
    bound.set_config(config)

    def expected(routing: list[int]) -> torch.Tensor:
        result = torch.zeros((313, 352), device=device, dtype=dtype)
        product = (a.float() @ b.float()).to(dtype)
        for start, end in itertools.pairwise(routing):
            first, last = max(0, start), min(313, end)
            if last > first:
                result[first:last] = product[first:last]
        return result

    torch.testing.assert_close(
        bound(*args), expected([0, 0, 1, 129, 313]), rtol=3e-2, atol=3e-2
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = bound(*args)
    for routing in (
        [5, 171, 171, 9, 287],  # Empty, overlapping, and uncovered intervals.
        [-50, 363, 380, 380, 400],  # Negative prefix and an extent larger than M.
        [7, 7, 7, 7, 7],  # No work remains, including the final epilogue.
        # Adjacent groups merge into one interval: a run whose members end
        # inside a tile, one that starts behind uncovered rows, and one that
        # an offset out of order splits in two (rows 100 to 139 stored twice).
        [0, 100, 100, 201, 313],
        [13, 50, 120, 120, 300],
        [0, 70, 140, 100, 313],
    ):
        a.normal_(generator=generator)
        b.normal_(generator=generator)
        offsets.copy_(offsets.new_tensor(routing))
        graph.replay()
        torch.testing.assert_close(captured, expected(routing), rtol=3e-2, atol=3e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_persistent_example_takes_the_shared_rhs_worklist() -> None:
    # The hand-rolled worklist of the persistent example normalizes to the
    # same segment tile space as ``_offset_mm``; its grouped tcgen05 render
    # computes the product over the covered rows (an empty group included).
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100-family TCGEN05 required")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(733)
    a = torch.randn(
        (313, 128), device=device, dtype=torch.bfloat16, generator=generator
    )
    b = torch.randn(
        (128, 352), device=device, dtype=torch.bfloat16, generator=generator
    )
    offsets = torch.tensor([0, 0, 1, 129, 313], device=device, dtype=torch.int32)
    args = (a, b, offsets)
    kernel = helion.kernel(
        grouped_gemm_jagged_persistent.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
    )
    bound = kernel.bind(args)
    config = _selected_config(64)
    source = bound.to_code(config)
    assert "'shared_rhs': True" in source
    assert "'zero_uncovered_rows': True" in source
    assert "_helion_zero_fill" not in source
    assert "cute.gemm(" in source
    bound.set_config(config)
    product = (a.float() @ b.float()).to(torch.bfloat16)
    torch.testing.assert_close(bound(*args), product, rtol=3e-2, atol=3e-2)
    # Its output is ``torch.zeros``: rows that a later call leaves uncovered
    # read zero over the products an earlier replay stored there.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = bound(*args)
    for routing in ([0, 0, 1, 129, 313], [9, 40, 40, 200, 250], [7, 7, 7, 7, 7]):
        offsets.copy_(offsets.new_tensor(routing))
        graph.replay()
        expected = torch.zeros_like(product)
        for start, end in itertools.pairwise(routing):
            expected[start:end] = product[start:end]
        torch.testing.assert_close(captured, expected, rtol=3e-2, atol=3e-2)
