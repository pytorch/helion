"""CPU tests: ``cute_staged_load`` reads a CTA's loads of one tensor from a
shared-memory image its threads fill with coalesced packets or padded scalars,
declining wherever the generated kernel is not proved to read a box of rows of
each staged tensor; the autotuner offers the knob on a transposing kernel's
structure."""

from __future__ import annotations

import ast
import functools
import itertools
import re
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import staged_loads
from helion._compiler.cute._ast_pass_utils import deep_clone
from helion._compiler.cute.autotune.heuristics.cute_transposed_store_seeds import (
    CuteTransposedStoreSeedsHeuristic,
)
from helion._compiler.cute.staged_loads import _thread_index_subscripted_only
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def copy3d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled_copy3d(x: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = x[tile_z, tile_y, tile_x] * 2.0 + b[tile_x]


# A store-side config of a [z, 64, 64] tile: x vectors of 8 bf16 per thread
# (16-byte stores), 4 y values per thread, 16 x 8 threads.
_STORE_SIDE = {
    "block_sizes": [1, 64, 64],
    "num_threads": [1, 16, 8],
    "cute_vector_widths": [1, 1, 8],
}


def _transposed(
    z: int = 2, y: int = 128, x: int = 192, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` of stride 1 along y (a transposed view), ``out`` contiguous."""
    return (
        torch.empty(z, x, y, dtype=dtype).transpose(1, 2),
        torch.empty(z, y, x, dtype=dtype),
    )


def _bound(kernel: Any, args: tuple[object, ...]) -> BoundKernel[Any]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return cpu_bind(kernel, args)


def _code(kernel: Any, args: tuple[object, ...], config: dict[str, object]) -> str:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config.from_dict(config))
        )


def test_a_transposing_copy_reads_its_footprint_through_a_swizzled_image() -> None:
    code = _code(copy3d, _transposed(), {**_STORE_SIDE, "cute_staged_load": True})
    # 64 rows of x by 64 contiguous y: the image of a CTA's footprint, filled
    # by 4 rounds of 16-byte packets of its 128 threads, read after one
    # barrier.
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 4096, alignment=16)" in code
    assert code.count("cute.arch.sync_threads()") == 1
    assert code.count("cute.arch.load(x.iterator + (") == 4
    # The load reads the image, its 16-byte chunk swizzled by the row's bits
    # 3-5 (the shift under which the warp's reads take the fewest wavefronts,
    # the larger of two that tie; the fill's 4 rounds swizzle the same way);
    # no load reads x directly.
    loads = re.findall(r"load = (.*)\.load\(\)", code)
    assert len(loads) == 1
    assert loads[0].startswith("(_cta_image + (")
    # The swizzle of a thread's loads is its x coordinate's low bits (rows
    # 8 apart: the row's bits 3-5), computed once per thread.
    assert "_cta_image_swizzle = _cta_thread_1 >> 0 & 7" in code
    assert "^ _cta_image_swizzle" in loads[0]
    assert code.count(">> 3 & 7") == 4
    assert code.count("x.iterator") == 4
    # The threads relabeled so that each warp's 16-byte stores run along x
    # (8 threads on a row), and the CTAs ordered x-block first (3 of them).
    assert "_cta_thread_1 = _cta_image_thread // 1 % 8" in code
    assert "_cta_order_digit_2 = _cta_order_block % 3" in code


def test_the_staged_load_keeps_the_rest_of_the_body() -> None:
    # Another load (b, contiguous along x) stays direct; only x is staged.
    b = torch.empty(192, dtype=torch.bfloat16)
    x, out = _transposed()
    code = _code(scaled_copy3d, (x, b, out), {**_STORE_SIDE, "cute_staged_load": True})
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 4096, alignment=16)" in code
    assert "(b.iterator + " in code
    assert code.count("cute.arch.load(x.iterator + (") == 4


def test_fp32_stages_32_wide_rows() -> None:
    x, out = _transposed(dtype=torch.float32)
    config = {
        "block_sizes": [1, 32, 32],
        "num_threads": [1, 8, 8],
        "cute_vector_widths": [1, 1, 4],
        "cute_staged_load": True,
    }
    code = _code(copy3d, (x, out), config)
    # 32 rows of 32 fp32: 4 KB of image in 16-byte chunks of 4 elements.
    assert "cute.arch.alloc_smem(cutlass.Float32, 1024, alignment=16)" in code
    assert code.count("cute.arch.sync_threads()") == 1


def test_declines_leave_the_loads_direct() -> None:
    # With the knob off, loads stay direct.
    args, config = _transposed(), dict(_STORE_SIDE)
    code = _code(copy3d, args, config)
    assert "_cta_image" not in code
    assert "cute.arch.sync_threads()" not in code


def test_partial_tile_stages_with_predicated_fill_and_warp_relabeling() -> None:
    # A partial tile (y=100, bf16 -> 8B aligned) stages through SMEM using
    # predicated 8B loads (_cute_load_v8b_if), keeping each load's original
    # mask and relabeling threads for coalesced stores.
    args, config = _transposed(y=100), {**_STORE_SIDE, "cute_staged_load": True}
    code = _code(copy3d, args, config)
    assert "cute.arch.alloc_smem(cutlass.BFloat16, 4096, alignment=16)" in code
    assert "_cute_load_v8b_if(x.iterator +" in code
    assert "_cta_thread_1 =" in code
    assert code.count("cute.arch.sync_threads()") == 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def add_transposed3d(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile(out.size()):
        out[tile_z, tile_y, tile_x] = (
            x[tile_z, tile_y, tile_x] + y[tile_z, tile_y, tile_x]
        )


def test_multi_tensor_and_outer_batch_loop_stage_together() -> None:
    # Two transposed inputs inside an outer batch loop (block_sizes[0] = 4)
    # both stage into SMEM allocated once above the loop, sharing one barrier
    # after both fills and one barrier at the end of each batch iteration.
    x = torch.empty(8, 192, 58, dtype=torch.bfloat16).transpose(1, 2)
    y = torch.empty(8, 192, 58, dtype=torch.bfloat16).transpose(1, 2)
    out = torch.empty(8, 58, 192, dtype=torch.bfloat16)
    config = {
        "block_sizes": [4, 32, 64],
        "num_threads": [1, 16, 8],
        "cute_vector_widths": [1, 1, 8],
        "cute_staged_load": True,
    }
    code = _code(add_transposed3d, (x, y, out), config)
    assert code.count("cute.arch.alloc_smem(cutlass.BFloat16, 2048, alignment=16)") == 2
    assert "_cute_load_v4b_if(x.iterator +" in code
    assert "_cute_load_v4b_if(y.iterator +" in code
    assert code.count("cute.arch.sync_threads()") == 2
    assert "_cta_thread_1 =" in code


def test_the_knob_is_offered_on_transposing_loads_only() -> None:
    assert _bound(copy3d, _transposed()).config_spec.cute_transposed_load_sites
    contiguous = (
        torch.empty(2, 128, 192, dtype=torch.bfloat16),
        torch.empty(2, 128, 192, dtype=torch.bfloat16),
    )
    assert not _bound(copy3d, contiguous).config_spec.cute_transposed_load_sites


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def copy2d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile(out.size()):
        out[tile_y, tile_x] = x[tile_y, tile_x]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def copy4d(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_n, tile_h, tile_w, tile_c in hl.tile(out.size()):
        out[tile_n, tile_h, tile_w, tile_c] = x[tile_n, tile_h, tile_w, tile_c]


@pytest.mark.parametrize(
    "case",
    # A rank-2 transpose in int32; NCHW to channels-last (rank 4, a box of
    # 64 channels by 64 positions of W per CTA; its four grid digits keep
    # the CTA order).
    ["rank2_int32", "nchw_to_nhwc"],
)
def test_other_ranks_and_dtypes_stage(case: str) -> None:
    if case == "rank2_int32":
        kernel = copy2d
        args = (
            torch.empty(256, 256, dtype=torch.int32).t(),
            torch.empty(256, 256, dtype=torch.int32),
        )
        config = {
            "block_sizes": [32, 32],
            "num_threads": [8, 8],
            "cute_vector_widths": [1, 4],
        }
    else:
        kernel = copy4d
        args = (
            torch.empty(4, 128, 16, 64, dtype=torch.bfloat16).permute(0, 2, 3, 1),
            torch.empty(4, 16, 64, 128, dtype=torch.bfloat16),
        )
        config = {
            "block_sizes": [1, 1, 64, 64],
            "num_threads": [1, 1, 16, 8],
            "cute_vector_widths": [1, 1, 1, 8],
        }
    code = _code(kernel, args, {**config, "cute_staged_load": True})
    assert code.count("cute.arch.sync_threads()") == 1
    assert "_cta_image_swizzle" in code
    assert ("_cta_order_index" in code) == (case == "rank2_int32")


def test_one_element_per_thread_reads_relabeled_coordinates_it_defines() -> None:
    # A thread per element on both tiles: the grid strategy names each
    # thread's indices at the top of the body, ahead of the load loop; the
    # relabeled coordinates open the body, before those statements.
    config = {
        "block_sizes": [1, 32, 32],
        "num_threads": [1, 32, 32],
        "cute_staged_load": True,
    }
    code = _code(copy3d, _transposed(), config)
    assert "_cta_image" in code
    body = code[code.index("def _helion_copy3d") :]
    first_use = body.index("_cta_thread_", body.index("indices_"))
    for definition in re.findall(r"(_cta_thread_\d+) = ", body):
        assert body.index(f"{definition} = ") < first_use


def test_the_transposed_store_seeds_plant_a_staged_load() -> None:
    x, out = _transposed(z=4, y=512, x=768)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(copy3d, (x, out))
        with bound.env:
            seeds = CuteTransposedStoreSeedsHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        staged = [seed for seed in seeds if seed.config.get("cute_staged_load")]
        assert [dict(seed.config) for seed in staged] == [
            {
                "block_sizes": [1, 64, 64],
                "num_threads": [1, 16, 8],
                "cute_vector_widths": [1, 1, 8],
                "cute_staged_load": True,
            }
        ]
        code = bound.to_code(bound.config_spec.normalized_config(staged[0]))
    assert "_cta_image" in code


@pytest.mark.parametrize(
    ("body", "relabels"),
    [
        ("i = cutlass.Int32(cute.arch.thread_idx()[1]) * 8", True),
        # A name as the axis, a lane index, the index unpacked whole: reads
        # of the thread's identity the relabeling would not rewrite.
        ("axis = 0\nsaved = cute.arch.thread_idx()[axis]", False),
        ("lane = cute.arch.lane_idx()", False),
        ("tx, ty, tz = cute.arch.thread_idx()", False),
    ],
)
def test_threads_relabel_only_where_every_read_is_rewritten(
    body: str, relabels: bool
) -> None:
    assert _thread_index_subscripted_only(ast.parse(body).body) is relabels


@functools.cache
def _captured_stage() -> tuple[tuple[ast.stmt, ...], dict[str, Any]]:
    """The kernel body and the arguments ``stage_cta_loads`` takes when the
    transposing copy renders with the knob on (a body it stages)."""
    seen: dict[str, Any] = {}
    original = staged_loads.stage_cta_loads

    def capture(body: list[ast.stmt], **kwargs: Any) -> bool:
        seen["body"] = tuple(deep_clone(statement) for statement in body)
        seen["kwargs"] = kwargs
        return original(body, **kwargs)

    with patch.object(staged_loads, "stage_cta_loads", capture):
        _code(copy3d, _transposed(), {**_STORE_SIDE, "cute_staged_load": True})
    return seen["body"], seen["kwargs"]


def _stages(*extra: str, **overrides: Any) -> bool:
    """Whether ``stage_cta_loads`` stages the captured body with the
    statements ``extra`` appended and ``overrides`` for its arguments."""
    body, kwargs = _captured_stage()
    names = itertools.count()
    statements = [deep_clone(statement) for statement in body]
    statements += [ast.parse(text).body[0] for text in extra]
    arguments = {**kwargs, "new_var": lambda name: f"{name}_{next(names)}"}
    return staged_loads.stage_cta_loads(statements, **{**arguments, **overrides})


@pytest.mark.parametrize(
    ("extra", "overrides", "staged"),
    [
        ((), {}, True),
        # A dependent-launch marker is no memory effect.
        (("cute.arch.griddepcontrol_wait()",), {}, True),
        # Control flow the interpreter cannot follow.
        (("while c:\n    c = c - 1",), {}, False),
        (("return",), {}, False),
        # A store whose address names no kernel tensor.
        (("(other.iterator + 0).store(cutlass.BFloat16(0.0))",), {}, False),
        # A call that may have an effect the proof does not model.
        (("side_effect()",), {}, False),
        # The staged tensor named outside the addresses of its loads.
        (("alias = x",), {}, False),
        # An inexact launch or grid.
        ((), {"thread_block_dims": None}, False),
        ((), {"block_grid_dims": None}, False),
        # A load whose stride the binding does not prove is no site.
        ((), {"proven_tensor_stride_values": {}}, False),
    ],
    ids=[
        "control",
        "pdl-marker",
        "while-loop",
        "return",
        "unknown-store",
        "unproven-call",
        "tensor-alias",
        "inexact-launch",
        "no-grid",
        "unproven-stride",
    ],
)
def test_the_staging_declines_what_it_cannot_prove(
    extra: tuple[str, ...], overrides: dict[str, Any], staged: bool
) -> None:
    assert _stages(*extra, **overrides) is staged


def test_the_image_fits_the_budget_and_its_packets() -> None:
    # The copy's 64 x 64 bf16 image takes 8 KB of shared memory, its rows
    # are 128 elements (256 bytes) apart in x and each CTA's box starts at a
    # multiple of 16 bytes.  One byte short of 8192 declines; odd strides
    # (129 elements, or batches 24577 elements apart) fall back to scalar fill
    # (bank-padded to 64 x 66 x 2 = 8448 bytes when it fits, or unpadded
    # 8192 bytes when tighter, declining below 8192).
    _, kwargs = _captured_stage()
    strides = kwargs["proven_tensor_stride_values"]
    image = 64 * 64 * 2
    padded = 64 * 66 * 2
    assert _stages(smem_budget=image)
    assert not _stages(smem_budget=image - 1)
    assert _stages(
        proven_tensor_stride_values={**strides, ("x", 2): 129}, smem_budget=padded
    )
    assert _stages(
        proven_tensor_stride_values={**strides, ("x", 2): 129}, smem_budget=image
    )
    assert not _stages(
        proven_tensor_stride_values={**strides, ("x", 2): 129}, smem_budget=image - 1
    )
    assert _stages(
        proven_tensor_stride_values={**strides, ("x", 0): 24577}, smem_budget=padded
    )
    assert _stages(proven_tensor_stride_values={**strides, ("x", 0): 24584})


def test_batch_loop_declines_loop_carried_address_and_oversized_domain() -> None:
    # A loop-carried integer written in the batch loop body (``j = j + 1``)
    # must not reuse its pre-loop value across iterations; a batch trip count
    # whose CTA * trips product exceeds _MAX_BLOCKS must also decline.
    x = torch.empty(8, 192, 58, dtype=torch.bfloat16).transpose(1, 2)
    out = torch.empty(8, 58, 192, dtype=torch.bfloat16)
    config = {
        "block_sizes": [4, 32, 64],
        "num_threads": [1, 16, 8],
        "cute_vector_widths": [1, 1, 8],
        "cute_staged_load": True,
    }
    captured: list[tuple[list[ast.stmt], dict[str, Any]]] = []
    original = staged_loads.stage_cta_loads

    def capture(body: list[ast.stmt], **kwargs: Any) -> bool:
        captured.append(([deep_clone(s) for s in body], kwargs))
        return original(body, **kwargs)

    with patch.object(staged_loads, "stage_cta_loads", capture):
        _code(copy3d, (x, out), config)
    body, kwargs = captured[0]
    assert original([deep_clone(s) for s in body], **kwargs)

    # Loop-carried variable j read in address then incremented in loop body.
    carried = [deep_clone(s) for s in body]
    carried.insert(0, ast.parse("j = 0").body[0])
    for stmt in carried:
        if isinstance(stmt, ast.For):
            # Replace indices_0 with j inside the loop body and update j.
            class _UseJ(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.AST:
                    if node.id == "indices_0":
                        return ast.Name(id="j", ctx=node.ctx)
                    return node

            stmt.body = [
                cast("ast.stmt", _UseJ().visit(s))
                for s in stmt.body
                if not (
                    isinstance(s, ast.Assign)
                    and len(s.targets) == 1
                    and isinstance(s.targets[0], ast.Name)
                    and s.targets[0].id == "indices_0"
                )
            ]
            stmt.body.append(ast.parse("j = j + 1").body[0])
    assert not original(carried, **kwargs)

    # A dead-branch load of a staged tensor never executes during the proof
    # and must decline cleanly rather than raising KeyError in _emit.
    assert not _stages("if False:\n    dead = (x.iterator + 0).load()")

    # Grid * loop_trips > _MAX_BLOCKS declines before allocating _LoopGrid.
    assert not original(
        [deep_clone(s) for s in body], **{**kwargs, "block_grid_dims": (1 << 21, 1, 1)}
    )

    # Alias of a pre-loop symbol whose name is rebound inside the loop (both
    # to a new block-dependent expression and to a constant) or reused as the
    # loop target itself must decline cleanly without KeyError or misbinding.
    def _replace_indices_0(stmts: list[ast.stmt], target_name: str) -> list[ast.stmt]:
        class _Repl(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id == "indices_0":
                    return ast.Name(id=target_name, ctx=node.ctx)
                return node

        return [
            cast("ast.stmt", _Repl().visit(s))
            for s in stmts
            if not (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id == "indices_0"
            )
        ]

    for rhs in ("cutlass.Int32(cute.arch.block_idx()[0]) + lane_0", "0"):
        aliased = [deep_clone(s) for s in body]
        aliased.insert(0, ast.parse("saved_j = j").body[0])
        aliased.insert(
            0, ast.parse("j = cutlass.Int32(cute.arch.block_idx()[0])").body[0]
        )
        for stmt in aliased:
            if isinstance(stmt, ast.For):
                stmt.body = [
                    ast.parse(f"j = {rhs}").body[0],
                    *_replace_indices_0(stmt.body, "saved_j"),
                ]
        assert not original(aliased, **kwargs)

    # Loop target itself reuses an earlier CTA-uniform symbol name (``for j in
    # range(4):`` after ``j = block_idx()[0]; saved_j = j``).
    shadowed = [deep_clone(s) for s in body]
    shadowed.insert(0, ast.parse("saved_j = j").body[0])
    shadowed.insert(0, ast.parse("j = cutlass.Int32(cute.arch.block_idx()[0])").body[0])
    for stmt in shadowed:
        if isinstance(stmt, ast.For):
            stmt.target = ast.Name(id="j", ctx=ast.Store())
            stmt.body = _replace_indices_0(stmt.body, "saved_j")
    assert not original(shadowed, **kwargs)


def test_staged_load_seed_caps_extent_and_handles_4d_channel_shuffle() -> None:
    # 3D C=58: want_rows caps the load tile at 32 (<= 58) instead of 64.
    x3 = torch.empty(8, 192, 58, dtype=torch.bfloat16).transpose(1, 2)
    out3 = torch.empty(8, 58, 192, dtype=torch.bfloat16)
    bound3 = _bound(copy3d, (x3, out3))
    staged3 = [
        dict(s.config)
        for s in bound3.config_spec.compiler_seed_configs
        if s.config.get("cute_staged_load")
    ]
    assert len(staged3) == 1
    assert staged3[0]["block_sizes"][1] == 32
    assert staged3[0]["cute_vector_widths"] == [1, 1, 8]

    # 4D [8, 196, 58, 2]: store contiguous on dim 1 (196 -> 8B packet=4),
    # load contiguous on (dim 2, dim 3) = (58, 2) = 116 (8B aligned),
    # outer_block pairs dim 2 with dim 3 and sets store-innermost loop_orders.
    x4 = torch.empty(8, 196, 58, 2, dtype=torch.bfloat16)
    out4 = torch.empty_strided(
        (8, 196, 58, 2), (22736, 1, 196, 11368), dtype=torch.bfloat16
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound4 = _bound(copy4d, (x4, out4))
        staged4 = [
            dict(s.config)
            for s in bound4.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load")
        ]
        assert len(staged4) == 1
        assert staged4[0]["block_sizes"][1:] == [32, 32, 2]
        assert staged4[0]["cute_vector_widths"] == [1, 4, 1, 1]
        assert staged4[0]["loop_orders"] == [[0, 2, 3, 1]]
        code4 = bound4.to_code(
            bound4.config_spec.normalized_config(helion.Config.from_dict(staged4[0]))
        )
    assert "_cute_load_v8b_if(" in code4
    assert "_cute_store_u16_vec(" in code4
    # Batched fill issues multiple global loads before the first SMEM store.
    first_store = code4.index("cute.arch.store(_cta_image")
    assert code4[:first_store].count("_cute_load_v8b_if(") >= 2

    # 3D 4B-aligned store (58 bf16) paired with 16B-aligned load (784 fp32):
    # _staged_load_seed targets a full 128B store row ([..., 32, 64], vw=2)
    # and staged_loads proves the CTA-constant full-row mask (indices_2 < 58).
    x5 = torch.empty_strided((16, 784, 58), (45472, 1, 784), dtype=torch.float32)
    out5 = torch.empty((16, 784, 58), dtype=torch.bfloat16)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound5 = _bound(copy3d, (x5, out5))
        staged5 = [
            dict(s.config)
            for s in bound5.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load")
        ]
        assert len(staged5) == 1
        assert staged5[0]["block_sizes"] == [1, 32, 64]
        assert staged5[0]["num_threads"][1:] == [8, 32]
        assert staged5[0]["cute_vector_widths"] == [1, 1, 2]
        code5 = bound5.to_code(
            bound5.config_spec.normalized_config(helion.Config.from_dict(staged5[0]))
        )
    assert "_cute_load_v16b_if(" in code5
    assert "_cute_store_u16_vec(" in code5

    # On a large 16B-store grid where raise_grid_block_minimums lifts the batch
    # floor above 1, 16B seeds keep the search floor (unlike 4B seeds).
    x6 = torch.empty(128, 784, 64, dtype=torch.bfloat16).transpose(1, 2)
    out6 = torch.empty(128, 64, 784, dtype=torch.bfloat16)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound6 = _bound(copy3d, (x6, out6))
        floor0 = bound6.config_spec.block_sizes[0]._fragment(bound6.config_spec).low
        staged6 = [
            dict(s.config)
            for s in bound6.config_spec.compiler_seed_configs
            if s.config.get("cute_staged_load")
        ]
        assert floor0 > 1 and len(staged6) == 1
        assert staged6[0]["block_sizes"][0] == floor0
