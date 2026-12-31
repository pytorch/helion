"""CPU codegen tests: ``cute_grid_lane_jam`` interleaves a grid lane loop's lanes.

A grid tile axis without threads runs its elements as a lane loop around
the whole tile body, device loops included.  With the knob,
``cute/jam_grid_lanes.py`` unrolls that loop and jams the lanes' copies of
each statement side by side: the lanes' loads of consecutive elements of a
stride-1 dimension become one vector load (T5's heads-innermost bias: the
eight heads of a key in 16 bytes), their stores of such elements packet
stores (the rows of a column of a transposed output) and the lanes'
shared-memory reduces one fragment reduce.  A lane loop whose lanes are not
provably independent keeps the knob-off code.
"""

from __future__ import annotations

import ast
import contextlib
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.backend_registry import repair_backend_codegen
from helion._compiler.cute import atomic_ops
from helion._compiler.cute._ast_pass_utils import EXACT_DIVISION_HELPERS
from helion._compiler.cute.autotune.heuristics.cute import CuteGridLaneJamHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteJammedColumnStoreHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import CuteReductionLaneJamHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteSharedLoadLaneJamHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import _cached_sweep_values
from helion._compiler.device_ir import ReductionLoopGraphInfo
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_grid_lane_jam_kernels import CENTERED_ROWS_CONFIG
from helion._testing.cute_grid_lane_jam_kernels import HEAD_ROWS_CONFIG
from helion._testing.cute_grid_lane_jam_kernels import ROW_NORM_CONFIG
from helion._testing.cute_grid_lane_jam_kernels import SCALAR_ROWS_CONFIG
from helion._testing.cute_grid_lane_jam_kernels import SCATTER_CONFIG
from helion._testing.cute_grid_lane_jam_kernels import SHARED_LOADS_CONFIG
from helion._testing.cute_grid_lane_jam_kernels import TRANSPOSED_SUM_CONFIG
from helion._testing.cute_grid_lane_jam_kernels import bias_softmax
from helion._testing.cute_grid_lane_jam_kernels import bucket_grad_scatter
from helion._testing.cute_grid_lane_jam_kernels import bucket_grad_scatter_twice
from helion._testing.cute_grid_lane_jam_kernels import centered_rows
from helion._testing.cute_grid_lane_jam_kernels import centered_rows_transposed
from helion._testing.cute_grid_lane_jam_kernels import doubled_rows_plus_one
from helion._testing.cute_grid_lane_jam_kernels import gained_bias_softmax_into
from helion._testing.cute_grid_lane_jam_kernels import gathered_bias_softmax
from helion._testing.cute_grid_lane_jam_kernels import head_bias
from helion._testing.cute_grid_lane_jam_kernels import head_bias_softmax_bwd
from helion._testing.cute_grid_lane_jam_kernels import head_quotients
from helion._testing.cute_grid_lane_jam_kernels import heads_config
from helion._testing.cute_grid_lane_jam_kernels import hinted_head_rows
from helion._testing.cute_grid_lane_jam_kernels import invariant_rows_over_heads
from helion._testing.cute_grid_lane_jam_kernels import kept_row_norm
from helion._testing.cute_grid_lane_jam_kernels import leading_batch_bias_exp
from helion._testing.cute_grid_lane_jam_kernels import nested_bias_exp
from helion._testing.cute_grid_lane_jam_kernels import row_dot
from helion._testing.cute_grid_lane_jam_kernels import row_norm
from helion._testing.cute_grid_lane_jam_kernels import rows_into_two
from helion._testing.cute_grid_lane_jam_kernels import scale_rows_in_place
from helion._testing.cute_grid_lane_jam_kernels import scaled_copy_and_sum
from helion._testing.cute_grid_lane_jam_kernels import transposed_sum_inputs
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from typing import Any

    from helion._compiler.cute.lane_memory_order import MemoryFacts
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_BIAS_PACKET = "ir.VectorType.get([8], cutlass.Uint16.mlir_type)"


def _bind(
    keys: int,
    *,
    heads: int = 8,
    queries: int = 4,
    heads_innermost: bool = True,
    static_shapes: bool = True,
    bias_dtype: torch.dtype = torch.bfloat16,
    exact_division: bool = False,
) -> helion.runtime.kernel.BoundKernel:
    """``bias_softmax`` bound on CPU, in the caller's ``cpu_render_target``,
    to ``[2, heads, queries, keys]`` bf16 scores and a ``bias_dtype`` bias
    laid out heads-innermost (keys-innermost when ``heads_innermost`` is
    false)."""
    kernel = helion.kernel(
        bias_softmax,
        backend="cute",
        static_shapes=static_shapes,
        cute_exact_division=exact_division,
    )
    scores = torch.empty(2, heads, queries, keys, dtype=torch.bfloat16)
    bias = (
        torch.empty(2, queries, keys, heads, dtype=bias_dtype).permute(0, 3, 1, 2)
        if heads_innermost
        else torch.empty(2, heads, queries, keys, dtype=bias_dtype)
    )
    return cpu_bind(kernel, (scores, bias))


def _bias_softmax_seeds(
    keys: int,
    heads_innermost: bool = True,
    *,
    static_shapes: bool = True,
    bias_dtype: torch.dtype = torch.bfloat16,
) -> list[helion.Config]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _bind(
            keys,
            heads_innermost=heads_innermost,
            static_shapes=static_shapes,
            bias_dtype=bias_dtype,
        )
        return list(bound.config_spec.compiler_seed_configs)


def _bias_softmax_code(
    keys: int = 256, *, exact_division: bool = False, **knobs: object
) -> str:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _bind(keys, exact_division=exact_division)
        return bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**heads_config(2, keys), **knobs)
            )
        )


def test_the_key_loops_take_packets_of_the_scores() -> None:
    # The lanes are one 16-byte packet of the fp32 bias (four heads); the
    # bias's loads along the keys gather at a heads stride either way, so the
    # keys' vector width is a packet of the bf16 scores they walk (eight).
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        seed = _jam_seed_of(_bind(512, bias_dtype=torch.float32))
    assert seed["block_sizes"] == [1, 4, 1, 512, 512]
    assert seed["num_threads"] == [1, 1, 1, 64, 64]
    assert seed["cute_vector_widths"] == [1, 1, 1, 8, 8]


def _jam_seed_of(bound: helion.runtime.kernel.BoundKernel) -> dict[str, object]:
    """The config of ``bound``'s one ``cute_grid_lane_jam`` seed."""
    (seed,) = [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_grid_lane_jam")
    ]
    return seed


def _jam_plan(bound: helion.runtime.kernel.BoundKernel) -> object:
    """``CuteGridLaneJamHeuristic._plan`` for ``bound``: asked directly,
    since ``compiler_seed_configs`` would hide a crash as no seed."""
    return CuteGridLaneJamHeuristic._plan(bound.env, bound.host_function.device_ir)


def test_one_lane_still_seeds_and_keeps_the_search_space() -> None:
    # Seven heads or one head leave one lane per thread, and one key a
    # one-key tile, which the jam leaves as they are; the seed still turns
    # the knob on, so that it is searchable at every shape and
    # ``autotune_multi`` sees one search space.  One query and one key give
    # the scores stride 1 on the heads, the queries and the keys, one head
    # and one key the bias on the heads, the queries and the keys: the seed
    # still finds the keys walked and the heads as lanes.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        # (heads, queries, keys, lanes)
        shapes = [
            (8, 4, 512, 8),
            (7, 4, 512, 1),
            (1, 4, 512, 1),
            (8, 4, 1, 8),
            (8, 1, 1, 8),
            (1, 4, 1, 1),
        ]
        bounds = [
            _bind(keys, heads=heads, queries=queries)
            for heads, queries, keys, _ in shapes
        ]
        for (_, _, keys, lanes), bound in zip(shapes, bounds, strict=True):
            assert _jam_seed_of(bound)["block_sizes"] == [1, lanes, 1, keys, keys]
        assert (
            len({bound.config_spec.structural_fingerprint() for bound in bounds}) == 1
        )


@pytest.mark.parametrize(("keys", "chunk"), [(512, 512), (768, 256)])
def test_the_seed_jams_the_head_lanes(keys: int, chunk: int) -> None:
    # 768 keys take tiles of 256, which divide them: a masked key tile would
    # leave the head lanes rolled.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _bind(keys)
        seed = _jam_seed_of(bound)
        code = bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
    assert seed["block_sizes"][3:] == [chunk, chunk]
    assert "for lane_1 in range(8)" not in code
    assert _BIAS_PACKET in code


def test_a_scalar_indexed_batch_still_seeds() -> None:
    # ``bias[0, ...]`` drops the batch dimension from the loaded value; the
    # heads are still the bias's stride-1 dimension.
    kernel = helion.kernel(leading_batch_bias_exp, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        scores = torch.empty(2, 8, 4, 512, dtype=torch.bfloat16)
        bias = torch.empty(1, 4, 512, 8, dtype=torch.bfloat16).permute(0, 3, 1, 2)
        bound = cpu_bind(kernel, (scores, bias))
        assert _jam_seed_of(bound)["block_sizes"] == [1, 8, 1, 512]


def test_the_jam_seed_guards_no_dynamic_shape() -> None:
    # Under dynamic shapes the seed declines, reading the strides and extents
    # without comparing them: a shape guard would become a dispatch fact that
    # no generated code needs.
    kernel = helion.kernel(
        bias_softmax,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        disable_autotuner_heuristics=True,
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        scores = torch.empty(2, 8, 4, 512, dtype=torch.bfloat16)
        bias = torch.empty(2, 4, 512, 8, dtype=torch.bfloat16).permute(0, 3, 1, 2)
        bound = cpu_bind(kernel, (scores, bias))
        host = bound.host_function
        guards = len(bound.env.shape_env.guards)
        with bound.env, host:
            assert _jam_plan(bound) is None
        assert len(bound.env.shape_env.guards) == guards


def test_a_keys_innermost_bias_gets_no_jam_seed() -> None:
    # No heads to load together.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        assert _jam_plan(_bind(512, heads_innermost=False)) is None


def test_nested_device_loops_get_no_jam_seed() -> None:
    # The seed puts each device loop's elements on threads of their own:
    # nested, the queries' threads would multiply the keys' (32 x 64).
    kernel = helion.kernel(nested_bias_exp, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        scores = torch.empty(2, 8, 256, 512, dtype=torch.bfloat16)
        bias = torch.empty(2, 256, 512, 8, dtype=torch.bfloat16).permute(0, 3, 1, 2)
        assert _jam_plan(cpu_bind(kernel, (scores, bias))) is None


def _bias_loads(code: str) -> tuple[list[ast.Call], list[ast.Call]]:
    """The vector and the scalar loads of ``bias`` in ``code``."""
    vector: list[ast.Call] = []
    scalar: list[ast.Call] = []
    for node in ast.walk(ast.parse(code)):
        if not isinstance(node, ast.Call):
            continue
        text = ast.unparse(node)
        if text.startswith("cute.arch.load(bias.iterator") and _BIAS_PACKET in text:
            vector.append(node)
        elif text.startswith("(bias.iterator") and text.endswith(".load()"):
            scalar.append(node)
    return vector, scalar


def test_jam_loads_the_heads_of_a_key_in_one_vector() -> None:
    # Plain division: no redo branch, so every bias load is in the passes.
    code = _bias_softmax_code(
        cute_exact_div_form="plain", cute_grid_lane_jam=True, cute_pair_lane_math=False
    )
    assert "for lane_1 in range(8)" not in code
    vector, scalar = _bias_loads(code)
    # One packet of the eight heads per key, at lane 0's head.
    assert len(vector) == 1
    assert all("indices_1_lane0" in ast.unparse(call) for call in vector)
    assert scalar == []
    # Each lane reads its head out of the packet.
    for lane in range(8):
        assert f"cutlass.Uint16(_jam_vec[{lane}]).bitcast(cutlass.BFloat16)" in code
    # The tile spans the row, so each key loop runs once: the second pass
    # reads the scores packets and the heads' bias packets the first loaded.
    assert "for tile_offset_4 in range(" not in code
    for lane in range(8):
        assert (
            f"_tile_unroll_vec_4_0_lane{lane} = _tile_unroll_vec_3_0_lane{lane}" in code
        )
    assert "_jam_stash.append(_jam_vec)" in code
    assert "_jam_vec_1 = _jam_stash[vec_lane_4]" in code


def test_knob_off_keeps_the_rolled_head_loop() -> None:
    code = _bias_softmax_code(cute_exact_div_form="plain")
    assert "for lane_1 in range(8)" in code
    vector, scalar = _bias_loads(code)
    assert vector == []
    assert len(scalar) == 2


def test_each_lane_keeps_its_own_division_redo() -> None:
    code = _bias_softmax_code(
        exact_division=True, cute_exact_div_form="redo", cute_grid_lane_jam=True
    )
    tree = ast.parse(code)
    redos = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test).startswith("_cute_exact_div_redo_f32(")
    ]
    # The branch reruns one lane's normalization: a branch per lane, each
    # testing that lane's quotient bounds.
    assert len(redos) == 8
    for lane, redo in enumerate(redos):
        assert f"_helion_exdiv_min_0_lane{lane}" in ast.unparse(redo.test)
    # The jam copies the exact division's helpers like any other arithmetic:
    # every one the render calls is registered as such.
    assert {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and (name := node.func.id).startswith("_cute_exact_")
    } <= EXACT_DIVISION_HELPERS
    # The passes themselves load the heads as one packet per key.
    vector, _ = _bias_loads(code)
    assert len(vector) == 1


def test_quotients_jam_the_head_lanes() -> None:
    """The jam copies a key's two fp32 quotients per lane like any other
    arithmetic."""
    kernel = helion.kernel(head_quotients, backend="cute", static_shapes=True)
    scores = torch.empty(2, 8, 4, 512, dtype=torch.bfloat16)
    bias = torch.empty(2, 4, 512, 8, dtype=torch.bfloat16).permute(0, 3, 1, 2)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, (scores, bias))
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**heads_config(1, 512), cute_grid_lane_jam=True)
            )
        )
    assert "for lane_1 in range(8)" not in code, code


def test_jam_batches_the_lanes_shared_memory_reduces() -> None:
    # 512 keys on 64 threads: the max and the sum are two-warp shared-memory
    # reduces, one fragment reduce of the eight heads each.
    code = _bias_softmax_code(
        keys=512, cute_exact_div_form="plain", cute_grid_lane_jam=True
    )
    assert code.count("_cute_grouped_reduce_shared_two_stage_fragment(") == 2
    assert "_cute_grouped_reduce_shared_two_stage(" not in code
    off = _bias_softmax_code(keys=512, cute_exact_div_form="plain")
    assert off.count("_cute_grouped_reduce_shared_two_stage(") == 2


def test_jam_interleaves_rows_that_share_no_packet() -> None:
    # Rows are the outer dimension: the jam interleaves the four rows and
    # batches their sums, and loads each row's packets on its own.
    kernel = helion.kernel(row_norm, backend="cute", static_shapes=True)
    codes = []
    for jam in (False, True):
        with cpu_render_target(reduction_smem_budget_bytes=232448):
            bound = cpu_bind(kernel, (torch.empty(64, 2048, dtype=torch.bfloat16),))
            codes.append(
                bound.to_code(
                    bound.config_spec.normalized_config(
                        helion.Config(**ROW_NORM_CONFIG, cute_grid_lane_jam=jam)
                    )
                )
            )
    off, on = codes
    assert "for lane_0 in range(4)" in off
    assert "for lane_0 in range(4)" not in on
    assert on.count("_cute_grouped_reduce_shared_two_stage_fragment(") == 1
    assert "_jam_vec" not in on
    for lane in range(4):
        assert f"indices_0_lane{lane} = tile_offset_0 + cutlass.Int32({lane})" in on


def _centered_rows_code(rows: int = 64, **knobs: object) -> str:
    """``centered_rows`` on ``rows`` bf16 rows of 512 columns at
    ``CENTERED_ROWS_CONFIG`` with ``knobs``."""
    kernel = helion.kernel(centered_rows, backend="cute", static_shapes=True)
    x = torch.empty(rows, 512, dtype=torch.bfloat16)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, (x, torch.empty_like(x)))
        return bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**{**CENTERED_ROWS_CONFIG, **knobs})
            )
        )


def test_jam_interleaves_the_rows_of_a_flattened_tile() -> None:
    # No device loop: the one-axis row tile lays out flattened and addresses
    # its tensors by a copy of the lane index.  The jam interleaves the eight
    # rows into both sweeps of the looped reduction and batches their sums.
    off = _centered_rows_code()
    assert "for lane_0 in range(8)" in off
    assert "indices_0 = offsets_0" in off
    on = _centered_rows_code(cute_grid_lane_jam=True)
    assert "for lane_0 in range(8)" not in on
    assert on.count("_cute_grouped_reduce_shared_two_stage_fragment(") == 1
    for lane in range(8):
        assert f"offsets_0_lane{lane} = offsets_base_0 + cutlass.Int32({lane})" in on
        # One load of the row per sweep and one store, each addressed by the
        # lane index where the rolled loop read its copy.
        assert on.count(f"x.iterator + cutlass.Int32(offsets_0_lane{lane})") == 2
        assert on.count(f"out.iterator + cutlass.Int32(offsets_0_lane{lane})") == 1


def test_a_masked_flattened_row_tile_keeps_its_lanes() -> None:
    # 60 rows in tiles of eight: the last tile's lanes are masked, and a
    # masked-off lane's accesses may point at a shared fallback element.
    code = _centered_rows_code(rows=60, cute_grid_lane_jam=True)
    assert "for lane_0 in range(8)" in code


def _transposed_rows_code(
    out_t: torch.Tensor | None = None,
    *,
    rows: int = 64,
    columns: int = 512,
    dtype: torch.dtype = torch.bfloat16,
    **knobs: object,
) -> str:
    """``centered_rows_transposed`` with the jam at ``CENTERED_ROWS_CONFIG``
    and ``knobs``, storing ``[rows, columns]`` ``dtype`` rows transposed into
    ``out_t`` (a contiguous ``[columns, rows]`` by default)."""
    kernel = helion.kernel(centered_rows_transposed, backend="cute", static_shapes=True)
    if out_t is None:
        out_t = torch.empty(columns, rows, dtype=dtype)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        args = (
            torch.empty(rows, columns, dtype=dtype),
            out_t,
            torch.empty(rows, columns, dtype=dtype),
        )
        bound = cpu_bind(kernel, args)
        config = {**CENTERED_ROWS_CONFIG, "cute_grid_lane_jam": True, **knobs}
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**config))
        )


def _stores_of(code: str, tensor: str) -> tuple[list[str], int]:
    """``tensor``'s packet stores in ``code``, as source lines, and the
    number of its scalar stores."""
    lines = [line.strip() for line in code.splitlines()]
    return (
        [line for line in lines if f"_vec({tensor}.iterator" in line],
        sum(
            1
            for line in lines
            if line.startswith(f"({tensor}.iterator") and ".store(" in line
        ),
    )


def test_jammed_rows_store_their_transposed_elements_as_a_packet() -> None:
    # The eight rows of a column are adjacent in ``out_t``: one 16-byte
    # packet at the first lane's row replaces the lanes' eight stores.  The
    # rows' elements of ``out`` are a row apart and stay one store a lane.
    code = _transposed_rows_code()
    assert "for lane_0 in range(8)" not in code
    (packet,), scalar = _stores_of(code, "out_t")
    assert scalar == 0
    assert packet.startswith(
        "_cute_store_u16_vec(out_t.iterator + cutlass.Int32(rindex_1) * "
        "cutlass.Int32(out_t.layout.stride[0]) + cutlass.Int32(offsets_0_lane0) * "
        "cutlass.Int32(out_t.layout.stride[1]), ["
    )
    # Each element of the packet is ``<operand>.bitcast(cutlass.Uint16)``,
    # whose operand is its lane's value converted to BF16 by one or two
    # ``cutlass.BFloat16(...)`` calls (``cutlass.BFloat16(v_5_lane0)``,
    # ``cutlass.BFloat16(cutlass.BFloat16(v_5_lane0))``), and the lanes
    # stand in their order: another conversion (``cutlass.Float16``) would
    # store other bits into the BF16 output.
    call = ast.parse(packet).body[0]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call)
    elements = call.value.args[1]
    assert isinstance(elements, ast.List)
    lanes = []
    for element in elements.elts:
        assert isinstance(element, ast.Call), packet
        assert isinstance(element.func, ast.Attribute), packet
        assert element.func.attr == "bitcast", packet
        assert [ast.unparse(arg) for arg in element.args] == ["cutlass.Uint16"]
        operand = element.func.value
        conversions = 0
        while (
            isinstance(operand, ast.Call)
            and ast.unparse(operand.func) == "cutlass.BFloat16"
            and len(operand.args) == 1
        ):
            operand = operand.args[0]
            conversions += 1
        assert conversions in (1, 2), packet
        assert isinstance(operand, ast.Name), packet
        lanes.append(operand.id)
    assert lanes == [f"v_5_lane{lane}" for lane in range(8)], packet
    assert _stores_of(code, "out") == ([], 8)
    # Without the jam each lane stores its element of every column.
    rolled = _transposed_rows_code(cute_grid_lane_jam=False)
    assert _stores_of(rolled, "out_t") == ([], 1)


@pytest.mark.parametrize(
    ("dtype", "lanes", "helper", "packets"),
    [
        (torch.bfloat16, 16, "_cute_store_u16_vec", 2),
        (torch.bfloat16, 4, "_cute_store_u16_vec", 1),
        (torch.float16, 8, "_cute_store_u16_vec", 1),
        (torch.float32, 8, "_cute_store_u32_vec", 2),
        (torch.int16, 8, "_cute_store_u16_vec", 1),
        (torch.int32, 4, "_cute_store_u32_vec", 1),
        (torch.int8, 8, None, 0),
        (torch.float64, 8, None, 0),
        (torch.int64, 8, None, 0),
    ],
    ids=[
        "bf16x16",
        "bf16x4",
        "fp16x8",
        "fp32x8",
        "int16x8",
        "int32x4",
        "int8",
        "fp64",
        "int64",
    ],
)
def test_the_transposed_packets_follow_the_element_size(
    dtype: torch.dtype, lanes: int, helper: str | None, packets: int
) -> None:
    # A packet holds up to 16 bytes of lanes of a two- or four-byte element;
    # elements of one and of eight bytes keep their scalar stores.
    code = _transposed_rows_code(dtype=dtype, block_sizes=[lanes])
    assert f"for lane_0 in range({lanes})" not in code
    stored, scalar = _stores_of(code, "out_t")
    assert len(stored) == packets
    assert scalar == (0 if packets else lanes)
    assert all(line.startswith(f"{helper}(") for line in stored)


@pytest.mark.parametrize(
    "out_t",
    [
        # Rows that start two bytes into a packet.
        torch.empty(512, 65, dtype=torch.bfloat16)[:, 1:],
        # Columns 68 elements apart: every other column starts eight bytes
        # into a packet.
        torch.empty(512, 68, dtype=torch.bfloat16)[:, :64],
    ],
    ids=["offset", "odd_stride"],
)
def test_transposed_stores_into_an_unaligned_layout_stay_scalar(
    out_t: torch.Tensor,
) -> None:
    code = _transposed_rows_code(out_t)
    assert "for lane_0 in range(8)" not in code
    assert _stores_of(code, "out_t") == ([], 8)


def test_transposed_packets_keep_the_chunk_mask_of_a_partial_row() -> None:
    # 500 columns in chunks of 256: the last chunk's stores are masked, by a
    # mask every lane shares, and the packet takes their place under it.
    code = _transposed_rows_code(columns=500)
    assert _stores_of(code, "out_t")[1] == 0
    lines = [
        line.strip()
        for line in code.splitlines()
        if not line.strip().startswith("# src[")
    ]
    at = next(i for i, line in enumerate(lines) if line.startswith("_cute_store_"))
    assert lines[at - 1] == "if mask_1:"
    assert lines[at + 1] == "else:"


@pytest.mark.parametrize(
    ("knobs", "lanes"),
    [
        ({"rows": 60}, 8),
        ({"block_sizes": [32]}, 32),
        ({"cute_lane_layouts": ["blocked", "strided"]}, 8),
    ],
    ids=["partial_last_tile", "more_than_sixteen_lanes", "strided_lanes"],
)
def test_rows_the_jam_keeps_rolled_store_one_element_each(
    knobs: dict[str, object], lanes: int
) -> None:
    # A masked last tile, more lanes than the jam copies and lanes it does
    # not recognize as ``base + lane`` keep the lane loop, and its stores.
    code = _transposed_rows_code(**knobs)  # type: ignore[arg-type]
    assert f"for lane_0 in range({lanes})" in code
    assert _stores_of(code, "out_t") == ([], 1)


@pytest.mark.parametrize(
    "knobs",
    [
        {"block_sizes": [16], "num_threads": [2, 64]},
        {"cute_vector_widths": [4, 1]},
        {"cute_reduction_reloads": ["register"]},
        {"cute_lane_unroll": 2},
    ],
    ids=["thread_rows", "column_packets", "register_reloads", "lane_unroll"],
)
def test_transposed_packets_at_other_shapes_of_the_rows(
    knobs: dict[str, object],
) -> None:
    # Two threads of eight rows each, four columns per thread and trip, a
    # second sweep served from registers, loads unrolled ahead of the body:
    # each still stores the eight rows of a column as one packet.
    code = _transposed_rows_code(**knobs)  # type: ignore[arg-type]
    assert "for lane_0 in range(8)" not in code
    stored, scalar = _stores_of(code, "out_t")
    assert (len(stored), scalar) == (1, 0)


def test_the_store_policy_leaves_the_jams_packets_alone() -> None:
    # ``cute_store_policy`` renames the flushes of the vector lanes (the
    # rows' eight-column packets of ``out``), not the packets of the jam.
    code = _transposed_rows_code(
        cute_store_policy="streaming",
        cute_vector_widths=[8, 1],
        num_threads=[1, 32],
    )
    assert code.count("_cute_store_u16x8_streaming(out.iterator") == 8
    assert len(_stores_of(code, "out_t")[0]) == 1


@pytest.mark.parametrize("overlapping", [False, True])
def test_stores_into_overlapping_views_keep_the_rolled_head_loop(
    overlapping: bool,
) -> None:
    # ``a`` and ``b`` view one buffer one head apart: ``a``'s head 1 is
    # ``b``'s head 0.  The rolled loop stores ``a[1]`` after ``b[0]``; the
    # jam would store every head of ``a`` first and let ``b[0]`` win, so it
    # keeps the rolled loop.  Separate outputs still jam.
    kernel = helion.kernel(rows_into_two, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x = torch.empty(2, 8, 4, 256)
        if overlapping:
            buf = torch.empty(2, 9, 4, 256)
            a, b = buf[:, :-1], buf[:, 1:]
        else:
            a, b = torch.empty(2, 8, 4, 256), torch.empty(2, 8, 4, 256)
        bound = cpu_bind(kernel, (x, a, b))
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**heads_config(1), cute_grid_lane_jam=True)
            )
        )
    assert ("for lane_1 in range(8)" in code) == overlapping


def test_a_head_invariant_store_keeps_one_packet_per_lane() -> None:
    # The stored row does not vary with the head, but each lane stores it to
    # its own row: each lane fills a packet of its own (one list run once
    # would collect every lane's elements, and each store would write them
    # all).
    kernel = helion.kernel(
        invariant_rows_over_heads, backend="cute", static_shapes=True
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        rows = torch.empty(2, 4, 256, dtype=torch.bfloat16)
        bound = cpu_bind(
            kernel, (rows, torch.empty(2, 8, 4, 256, dtype=torch.bfloat16))
        )
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**heads_config(1), cute_grid_lane_jam=True)
            )
        )
    assert "for lane_1 in range(8)" not in code
    for lane in range(8):
        assert f"_tile_store_vals_3_0_lane{lane} = []" in code
        assert f"_tile_store_vals_3_0_lane{lane})" in code


def test_a_loaded_mask_is_no_mask_of_the_lane_index() -> None:
    # A boolean tensor's load compares the loaded byte with zero
    # (``keep[...].load() != 0``), addressing the row by the lane index but
    # not comparing the index: the rows still jam.
    kernel = helion.kernel(kept_row_norm, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        args = (
            torch.empty(64, 2048, dtype=torch.bfloat16),
            torch.empty(64, 2048, dtype=torch.bool),
        )
        bound = cpu_bind(kernel, args)
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**ROW_NORM_CONFIG, cute_grid_lane_jam=True)
            )
        )
    assert "!= cutlass.Uint8(0)" in code
    assert "for lane_0 in range(4)" not in code
    assert "indices_0_lane3 = tile_offset_0 + cutlass.Int32(3)" in code


def test_rows_updated_in_place_are_each_lanes_own() -> None:
    # Every load and store of ``x`` names the lane's head: the lanes touch
    # disjoint rows and jam.  (The lane loop nest check already rejects a
    # row another lane updates.)
    kernel = helion.kernel(scale_rows_in_place, backend="cute", static_shapes=True)
    codes = []
    for jam in (False, True):
        with cpu_render_target(reduction_smem_budget_bytes=232448):
            bound = cpu_bind(kernel, (torch.empty(2, 8, 4, 256),))
            codes.append(
                bound.to_code(
                    bound.config_spec.normalized_config(
                        helion.Config(**heads_config(1), cute_grid_lane_jam=jam)
                    )
                )
            )
    assert "for lane_1 in range(8)" in codes[0]
    assert "for lane_1 in range(8)" not in codes[1]


def test_a_row_stored_in_place_is_read_back_from_memory() -> None:
    # The second loop's loads of ``x`` address what the first loop loaded,
    # but the first loop stored to it in between: no load of a stored tensor
    # is served from an earlier one.
    kernel = helion.kernel(doubled_rows_plus_one, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, (torch.empty(64, 512, dtype=torch.bfloat16),))
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**SCALAR_ROWS_CONFIG, cute_grid_lane_jam=True)
            )
        )
    assert "for lane_0 in range(4)" not in code
    loads = [
        line for line in code.splitlines() if "x.iterator" in line and ".load()" in line
    ]
    assert len(loads) == 8


@contextlib.contextmanager
def _head_rows_bound(
    bias: torch.Tensor,
    rows: int = 16,
    keys: int = 512,
    *,
    static_shapes: bool = True,
    capability: tuple[int, int] = (10, 0),
) -> Iterator[BoundKernel]:
    """``head_bias_softmax_bwd`` bound on CPU for ``rows`` rows of four
    queries over ``keys`` keys and the ``[heads, q, k]`` ``bias``, for a
    target of ``capability``."""
    kernel = helion.kernel(
        head_bias_softmax_bwd, backend="cute", static_shapes=static_shapes
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        scores = torch.empty(rows, 4, keys, dtype=torch.bfloat16)
        args = (scores, scores, bias, *[torch.empty(rows, 4)] * 2)
        yield cpu_bind(kernel, args, capability=capability)


def _head_rows_code(**knobs: object) -> str:
    with _head_rows_bound(head_bias(8, 4, 512, "cpu")) as bound:
        config = {**HEAD_ROWS_CONFIG, **knobs}
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**config))
        )


def _bias_packets(code: str, width: int) -> int:
    packet = f"ir.VectorType.get([{width}], cutlass.Uint32.mlir_type)"
    return sum(
        1
        for line in code.splitlines()
        if "cute.arch.load(bias.iterator" in line and packet in line
    )


def test_head_rows_jam_around_their_workspace() -> None:
    # Each head lane stores its row's probabilities to the workspace and
    # reads them back after the row sum: every access of the workspace names
    # the lane's row.  The head ``bh % 8`` of consecutive rows is consecutive,
    # so the four heads' bias elements of a key are one 16-byte packet, and
    # the lanes' read-after-write barriers are one barrier.
    off = _head_rows_code(cute_grid_lane_jam=False)
    on = _head_rows_code(cute_grid_lane_jam=True)
    assert "for lane_0 in range(4)" in off
    assert "for lane_0 in range(4)" not in on
    assert on.count("bias.iterator") == 1
    assert _bias_packets(on, 4) == 1
    assert on.count("cute.arch.sync_threads()") == 1


def test_eight_fp32_head_lanes_load_two_packets() -> None:
    code = _head_rows_code(block_sizes=[8, 1], cute_grid_lane_jam=True)
    assert "for lane_0 in range(8)" not in code
    assert _bias_packets(code, 4) == 2


def _jammed_head_rows(fn: object, *args: torch.Tensor) -> str:
    """``fn`` (a head-rows kernel) at ``HEAD_ROWS_CONFIG`` with the jam."""
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**HEAD_ROWS_CONFIG, cute_grid_lane_jam=True)
            )
        )


def test_heads_of_a_period_not_a_multiple_of_the_lanes_load_one_by_one() -> None:
    # ``bh % 6`` of four consecutive rows wraps inside a run of four: the
    # heads are not consecutive, and each lane loads its own.
    rows = torch.empty(16, 4, 512, dtype=torch.bfloat16)
    bias = head_bias(6, 4, 512, "cpu")
    stats = torch.empty(16, 4)
    code = _jammed_head_rows(head_bias_softmax_bwd, rows, rows, bias, stats, stats)
    assert "for lane_0 in range(4)" not in code
    assert _bias_packets(code, 4) == 0
    assert code.count("bias.iterator") == 4


def test_a_hinted_load_keeps_its_hint_in_the_packet() -> None:
    rows = torch.empty(16, 4, 512, dtype=torch.bfloat16)
    code = _jammed_head_rows(hinted_head_rows, rows, head_bias(8, 4, 512, "cpu"))
    (packet,) = {
        line.strip().partition(" = ")[2]
        for line in code.splitlines()
        if line.strip().startswith("_jam_vec")
    }
    assert "ir.VectorType.get([4], cutlass.Uint32.mlir_type)" in packet
    assert packet.endswith("level1_eviction_priority='evict_last')")


def test_each_head_lane_reloads_from_its_own_register_cache() -> None:
    # The second sweep reads the gradient from the first sweep's register
    # cache: each lane writes its slots before reading them, so each lane's
    # copy gets a cache of its own, which replaces the cache allocated before
    # the loop.
    code = _head_rows_code(cute_reduction_reloads=["register"], cute_grid_lane_jam=True)
    assert "for lane_0 in range(4)" not in code
    assert "_fuse_cache_0 = cute.make_rmem_tensor(" not in code
    for lane in range(4):
        assert f"_fuse_cache_0_lane{lane} = cute.make_rmem_tensor(" in code
        assert f"_fuse_cache_0_lane{lane}[" in code


def test_jammed_head_rows_load_their_keys_in_packets() -> None:
    # The seed's alternate at four keys per thread: each head lane loads its
    # row's four bf16 scores and gradients as one packet and keeps its own
    # register cache, and the heads' bias elements of a key stay one packet.
    code = _head_rows_code(
        cute_reduction_reloads=["register"],
        cute_vector_widths=[4, 1, 1],
        cute_grid_lane_jam=True,
    )
    assert "for lane_0 in range(4)" not in code
    packet = "ir.VectorType.get([4], cutlass.Uint16.mlir_type)"
    for tensor in ("scores", "grad"):
        loads = [
            line
            for line in code.splitlines()
            if f"cute.arch.load({tensor}.iterator" in line
        ]
        assert len(loads) == 4
        assert all(packet in line for line in loads)
    assert _bias_packets(code, 4) == 1
    for lane in range(4):
        assert f"_fuse_cache_0_lane{lane} = cute.make_rmem_tensor(" in code


def test_heads_innermost_bias_seeds_the_jammed_head_lanes() -> None:
    jammed = [
        seed.config
        for seed in _bias_softmax_seeds(512, heads_innermost=True)
        if seed.config.get("cute_grid_lane_jam")
    ]
    # The eight bf16 heads of one 16-byte packet as one thread's lanes, the
    # keys of each loop on threads of 16-byte packets.
    assert len(jammed) == 1
    seed = jammed[0]
    assert seed["block_sizes"] == [1, 8, 1, 512, 512]
    assert seed["num_threads"] == [1, 1, 1, 64, 64]
    assert seed["cute_vector_widths"] == [1, 1, 1, 8, 8]
    # A keys-innermost bias has no heads to load together.
    assert not any(
        seed.config.get("cute_grid_lane_jam")
        for seed in _bias_softmax_seeds(512, heads_innermost=False)
    )


def _head_rows_seeds(
    bias: torch.Tensor, keys: int = 512, capability: tuple[int, int] = (10, 0)
) -> list[helion.Config]:
    with _head_rows_bound(bias, keys=keys, capability=capability) as bound:
        # The workspace's forwarding twin (``cute_scratch_forwarding``) is
        # ``test_cute_scratch_forwarding.py``'s.
        return [
            seed.config
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_grid_lane_jam")
            and not seed.config.get("cute_scratch_forwarding")
        ]


def test_a_heads_innermost_bias_row_seeds_jammed_rows_around_the_reduction() -> None:
    # Four rows as one thread's lanes (four fp32 bias elements of a key fill
    # a 16-byte packet), each row's 512 keys on 128 threads in one chunk of a
    # looped reduction that reloads from registers.
    seeds = _head_rows_seeds(head_bias(8, 4, 512, "cpu"))
    seed = seeds[0]
    assert seed["block_sizes"] == [4, 1]
    assert seed["num_threads"] == [1, 1, 128]
    assert seed["reduction_loops"] == [512]
    assert seed["cute_reduction_reloads"] == ["register"]
    # The same seed at four keys per thread (eight would leave threads
    # without keys in a 512-key chunk); the primary keeps one.
    assert "cute_vector_widths" not in seed
    assert [alternate["cute_vector_widths"] for alternate in seeds[1:]] == [[4, 1, 1]]
    assert {**seeds[1], "cute_vector_widths": None} == {
        **seed,
        "cute_vector_widths": None,
    }
    # 300 keys fill 300 slots of their 512-key chunk: at four keys per thread
    # 53 of the 128 threads would get none.
    assert len(_head_rows_seeds(head_bias(8, 4, 300, "cpu"), keys=300)) == 1
    # T5's 1024-key rows take both alternates; eight-key packets would not
    # tile rows of 1500 keys.
    for keys, widths in ((1024, [[4, 1, 1], [8, 1, 1]]), (1500, [[4, 1, 1]])):
        alternates = _head_rows_seeds(head_bias(8, 4, keys, "cpu"), keys=keys)[1:]
        assert [alternate["cute_vector_widths"] for alternate in alternates] == widths
    # Before sm_100 a lane loads at most 16 bytes whole: eight keys of the
    # fp32 workspace the second sweep reads back would be 32.
    alternates = _head_rows_seeds(
        head_bias(8, 4, 1024, "cpu"), keys=1024, capability=(9, 0)
    )[1:]
    assert [alternate["cute_vector_widths"] for alternate in alternates] == [[4, 1, 1]]
    # A keys-innermost bias row is no gather: no seed.
    assert _head_rows_seeds(torch.empty(8, 4, 512)) == []


@pytest.mark.parametrize(("keys", "chunk"), [(768, 256), (1536, 512)])
def test_the_head_rows_chunk_divides_the_row(keys: int, chunk: int) -> None:
    # A 1024-key chunk leaves the last chunk of these rows masked, and each
    # lane's bias element of a key a masked scalar load: no packet forms.
    with _head_rows_bound(head_bias(8, 4, keys, "cpu"), keys=keys) as bound:
        seed = _jam_seed(bound)
        assert seed is not None
        assert seed.config["reduction_loops"] == [chunk]
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "for lane_0 in range(4)" not in code
    assert _bias_packets(code, 4) == 1


def test_a_row_divided_only_by_one_key_per_thread_keeps_its_chunk() -> None:
    # 2176 keys are 17 chunks of 128, one key per thread each: the seed
    # keeps the 1024-key chunk, its last one masked.
    with _head_rows_bound(head_bias(8, 4, 2176, "cpu"), keys=2176) as bound:
        seed = _jam_seed(bound)
    assert seed is not None
    assert seed.config["reduction_loops"] == [1024]


def _jam_seed(bound: BoundKernel) -> helion.Config | None:
    """``cute_reduction_lane_jam``'s primary seed for ``bound``, when the
    heuristic applies."""
    host = bound.host_function
    assert host is not None
    heuristic = CuteReductionLaneJamHeuristic
    if not heuristic.is_eligible(bound.env, host.device_ir):
        return None
    return heuristic.get_seed_config(bound.env, host.device_ir)


def _assert_reaches_the_search(
    bound: BoundKernel, seed: helion.Config
) -> helion.Config:
    """``seed`` is a compiler seed that survives the search's transfer;
    returns the config the search starts from."""
    assert seed in bound.config_spec.compiler_seed_configs
    generation = ConfigGeneration(bound.config_spec)
    surviving = [config for _flat, config in generation.seed_flat_config_pairs()]
    _flat, roundtrip = generation.canonicalize_flat(generation.flatten(seed))
    assert roundtrip in surviving
    return roundtrip


def test_the_head_rows_seed_reaches_the_search_jammed() -> None:
    with _head_rows_bound(head_bias(8, 4, 512, "cpu")) as bound:
        seed = _jam_seed(bound)
        assert seed is not None
        _assert_reaches_the_search(bound, seed)
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    # The four rows' lane loop is jammed: their bias elements of a key are
    # one 16-byte packet.
    assert "for lane_0 in range(4)" not in code
    assert _bias_packets(code, 4) == 1


def test_the_head_rows_alternates_reach_the_search() -> None:
    # The search's transfer keeps each alternate's vector width (T5's
    # 1024-key rows plant both).
    with _head_rows_bound(head_bias(8, 4, 1024, "cpu"), keys=1024) as bound:
        alternates = [
            seed
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_grid_lane_jam")
            and seed.config.get("cute_vector_widths")
            and not seed.config.get("cute_scratch_forwarding")
        ]
        assert len(alternates) == 2
        for seed in alternates:
            _assert_reaches_the_search(bound, seed)


def test_twelve_bf16_heads_take_four_lanes() -> None:
    # Eight lanes fill a 16-byte packet, but heads 8 to 11 and 0 to 3 of the
    # next batch are no packet: the lanes also divide the bias's heads.
    bias = torch.empty(4, 512, 12, dtype=torch.bfloat16).permute(2, 0, 1)
    with _head_rows_bound(bias, rows=24) as bound:
        seed = _jam_seed(bound)
    assert seed is not None
    assert seed.block_sizes == [4, 1]


def test_wide_head_rows_reload_from_memory() -> None:
    # Four lanes of 4096 keys on 128 threads would cache 128 values per
    # thread, which spills: the later sweeps reload from memory.
    with _head_rows_bound(head_bias(8, 4, 4096, "cpu"), keys=4096) as bound:
        seed = _jam_seed(bound)
        assert seed is not None
        assert seed.config["cute_reduction_reloads"] == ["gmem"]
        _assert_reaches_the_search(bound, seed)


def _head_bias_softmax(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Softmax of each (batch * head) row of ``x`` plus its head's ``bias``
    row (``head_bias``) in three sweeps: the max, the sum of the
    exponentials, and the output, which reads the exponentials again."""
    bh, q_len, _ = x.shape
    heads = bias.size(0)
    out = torch.empty_like(x)
    for tile_bh, tile_q in hl.tile([bh, q_len]):
        head = tile_bh.index % heads
        v = x[tile_bh, tile_q, :].to(torch.float32) + bias[head, tile_q, :]
        e = torch.exp(v - torch.amax(v, dim=-1, keepdim=True))
        out[tile_bh, tile_q, :] = (e / torch.sum(e, dim=-1, keepdim=True)).to(out.dtype)
    return out


def test_a_three_sweep_softmax_counts_the_exponentials_its_output_reads() -> None:
    # Each of the four lanes caches its eight elements per thread of x and
    # of the bias for the sum sweep, and the sum sweep's exponentials for the
    # output sweep: 96 values, past the 64 one thread's caches hold, so the
    # later sweeps reload from memory and the lanes jam.
    kernel = helion.kernel(_head_bias_softmax, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x = torch.empty(16, 4, 1024, dtype=torch.bfloat16)
        bound = cpu_bind(kernel, (x, head_bias(8, 4, 1024, "cpu")))
        host = bound.host_function
        assert host is not None
        loop = bound.config_spec.reduction_loops[0]
        assert _cached_sweep_values(host.device_ir, loop.block_id) == 3
        seed = _jam_seed(bound)
        assert seed is not None
        assert seed.config["cute_reduction_reloads"] == ["gmem"]
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "for lane_0 in range(4)" not in code


def _sweeps_cache(*sweeps: Callable[[torch.fx.Graph], torch.fx.Node]) -> int:
    """``_cached_sweep_values`` of a looped reduction whose sweeps each output the
    node their builder adds to a graph."""
    graphs = []
    for graph_id, build in enumerate(sweeps):
        graph = torch.fx.Graph()
        graph.output(build(graph))
        graphs.append(
            ReductionLoopGraphInfo(
                graph_id=graph_id, graph=graph, node_args=[], block_ids=[1]
            )
        )
    device_ir = SimpleNamespace(graphs=graphs)
    return _cached_sweep_values(device_ir, 1)


def test_the_cache_count_compares_a_shared_operand_once() -> None:
    # An exp of 64 doublings in two sweeps: each value is numbered once, so
    # the comparison walks each shared operand once, not once per path.
    def doubled_exp(graph: torch.fx.Graph) -> torch.fx.Node:
        value = graph.placeholder("x")
        for _ in range(64):
            value = graph.call_function(torch.ops.aten.add.Tensor, (value, value))
        return graph.call_function(torch.ops.aten.exp.default, (value,))

    assert _sweeps_cache(doubled_exp, doubled_exp) == 1


_SIXTEEN_ADDS = "add.u32 $0, $1, 1;" + " add.u32 $0, $0, 1;" * 15


@pytest.mark.parametrize(
    ("text", "pure", "cached"),
    [
        ("mov.b32 $0, $1;", True, 0),
        (_SIXTEEN_ADDS, True, 1),
        (_SIXTEEN_ADDS, False, 0),
        ("ld.global.u32 $0, [$1];", True, 0),
    ],
    ids=["one_instruction", "sixteen_instructions", "impure", "memory_read"],
)
def test_the_cache_count_includes_pure_inline_asm(
    text: str, pure: bool, cached: int
) -> None:
    # A later sweep reads pure inline asm (a word0 ``hl.rand`` draw's Philox
    # chain) an earlier sweep computed from a cache, as it does an exp, when
    # it saves ``MIN_SAVED_COST`` (16) instructions; a shorter one, impure asm
    # and asm that is not scalar arithmetic run again.
    def asm(graph: torch.fx.Graph) -> torch.fx.Node:
        x = graph.placeholder("x")
        operands = (text, "=r,r", [x], torch.int32, pure, 1)
        return graph.call_function(hl.inline_asm_elementwise, operands)

    assert _sweeps_cache(asm, asm) == cached


def _head_bias_branches(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Three values built from one exponential of each (batch * head) row of
    ``x`` plus its head's ``bias`` row, reduced together and stored after."""
    bh, q_len, _ = x.shape
    heads = bias.size(0)
    out = torch.empty_like(x)
    for tile_bh, tile_q in hl.tile([bh, q_len]):
        head = tile_bh.index % heads
        e = torch.exp(x[tile_bh, tile_q, :].to(torch.float32) + bias[head, tile_q, :])
        a, b, c = e + 1.0, e + 2.0, e + 3.0
        total = torch.sum(a * b * c, dim=-1, keepdim=True)
        out[tile_bh, tile_q, :] = (a * total + b / total + c).to(out.dtype)
    return out


def test_values_built_from_one_exponential_are_cached_each() -> None:
    # The output sweep reads ``e + 1``, ``e + 2`` and ``e + 3`` from three
    # caches of eight elements per thread for each of the four lanes, past
    # the 64 one thread's caches hold: the later sweep reloads from memory and
    # the lanes jam.
    kernel = helion.kernel(_head_bias_branches, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x = torch.empty(16, 4, 1024, dtype=torch.bfloat16)
        bound = cpu_bind(kernel, (x, head_bias(8, 4, 1024, "cpu")))
        host = bound.host_function
        assert host is not None
        loop = bound.config_spec.reduction_loops[0]
        assert _cached_sweep_values(host.device_ir, loop.block_id) == 3
        seed = _jam_seed(bound)
        assert seed is not None
        assert seed.config["cute_reduction_reloads"] == ["gmem"]
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "for lane_0 in range(4)" not in code


def test_the_cache_count_numbers_the_nodes_of_a_list_operand() -> None:
    # Pure inline asm of one value in two sweeps, its operand named
    # differently in the second: equal values, one cache.
    def asm(rename: bool) -> Callable[[torch.fx.Graph], torch.fx.Node]:
        def build(graph: torch.fx.Graph) -> torch.fx.Node:
            x = graph.placeholder("x")
            if rename:
                graph.call_function(torch.ops.aten.add.Tensor, (x, 2))
            y = graph.call_function(torch.ops.aten.add.Tensor, (x, 1))
            operands = (_SIXTEEN_ADDS, "=r,r", [y], torch.int32, True, 1)
            return graph.call_function(hl.inline_asm_elementwise, operands)

        return build

    assert _sweeps_cache(asm(False), asm(True)) == 1


def test_the_cache_count_numbers_a_deep_chain() -> None:
    # An exp of a chain of 1000 additions in two sweeps, numbered in node
    # order: no recursion per link.
    def chain_exp(graph: torch.fx.Graph) -> torch.fx.Node:
        value = graph.placeholder("x")
        for step in range(1000):
            value = graph.call_function(torch.ops.aten.add.Tensor, (value, step))
        return graph.call_function(torch.ops.aten.exp.default, (value,))

    assert _sweeps_cache(chain_exp, chain_exp) == 1


def test_the_carried_ops_are_the_fusers_transcendentals() -> None:
    # The seed counts the aten forms of what ``fuse_two_pass_loads`` carries
    # (``sweep_values.TRANSCENDENTALS``), and sigmoid, which lowers through
    # exp.
    from helion._compiler.cute.autotune.heuristics.cute import _SWEEP_CARRIED_OPS
    from helion._compiler.cute.sweep_values import TRANSCENDENTALS

    names = {op.__name__.split(".")[0] for op in _SWEEP_CARRIED_OPS}
    assert names == {name.rsplit(".", 1)[-1] for name in TRANSCENDENTALS} | {"sigmoid"}


@helion.kernel(backend="cute", static_shapes=True)
def _gathered_row_dot_plus_narrow_sum(
    x: torch.Tensor, xt: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # ``xt[tile_b, tile_m, :]`` gathers a row of a transposed tensor; ``y``'s
    # 16 columns are a second, static reduction dim with a reload slot of its
    # own.
    b, m = x.size(0), x.size(1)
    out = torch.empty([b, m], dtype=torch.float32, device=x.device)
    for tile_b, tile_m in hl.tile([b, m]):
        row = x[tile_b, tile_m, :].to(torch.float32)
        dot = torch.sum(row * xt[tile_b, tile_m, :].to(torch.float32), dim=-1)
        narrow = torch.sum(y[tile_b, tile_m, :].to(torch.float32), dim=-1)
        out[tile_b, tile_m] = dot + narrow
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _gathered_rows_over_heads(x: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    # ``xt[tile_b, tile_m, :, :]`` gathers rows too, but both operands span
    # the keys and a second, narrow reduction dim, the heads: each key's
    # values are normalized over the keys, then summed over the heads.
    b, m, k = x.size(0), x.size(1), x.size(2)
    out = torch.empty([b, m, k], dtype=torch.float32, device=x.device)
    for tile_b, tile_m in hl.tile([b, m]):
        e = torch.exp(x[tile_b, tile_m, :, :] + xt[tile_b, tile_m, :, :])
        out[tile_b, tile_m, :] = torch.sum(
            e / torch.sum(e, dim=-2, keepdim=True), dim=-1
        )
    return out


_gathered_row_dot = helion.kernel(backend="cute", static_shapes=True)(row_dot)


@helion.kernel(backend="cute", static_shapes=True)
def _gathered_row_scale(x: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        dot = torch.sum(
            x[tile_m, :].to(torch.float32) * xt[tile_m, :].to(torch.float32), dim=-1
        )
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = (x[tile_m, tile_n] * dot[:, None]).to(out.dtype)
    return out


def _gathered_rows(*batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """64 rows of 512 bf16 keys under ``batch``, and their transpose's
    view: a row of the view is a gather."""
    x = torch.empty(*batch, 64, 512, dtype=torch.bfloat16)
    return x, torch.empty(*batch, 512, 64, dtype=torch.bfloat16).transpose(-1, -2)


def _packet_loads(code: str, tensor: str) -> int:
    """Loads in ``code`` of a 16-byte packet of eight bf16 of ``tensor``."""
    return sum(
        1
        for line in code.splitlines()
        if f"cute.arch.load({tensor}.iterator" in line and _BIAS_PACKET in line
    )


def test_the_seed_sets_the_reload_mode_of_the_looped_reduction_only() -> None:
    # The second reduction dim keeps its reload slot and runs on one thread:
    # an automatic count there does not lower beside the lanes' reduced
    # stores.  The seed renders with the rows' lane loop jammed.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        y = torch.empty(2, 64, 16, dtype=torch.bfloat16)
        bound = cpu_bind(_gathered_row_dot_plus_narrow_sum, (*_gathered_rows(2), y))
        seed = _jam_seed(bound)
        assert seed is not None
        assert seed.config["num_threads"] == [1, 1, 128, 1]
        assert seed.config["cute_reduction_reloads"] == ["register", "auto"]
        _assert_reaches_the_search(bound, seed)
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "for lane_1 in range(8)" not in code
    assert _packet_loads(code, "xt") == 1


def test_a_second_reduction_dim_the_rows_span_gets_no_seed() -> None:
    # The seed runs a second reduction dim on one thread, which lowers for a
    # narrow sum of its own (above), not for the heads both operands span
    # here: rendering it raised "reduction marker is nested in a different
    # lane owner".  So the seed is not offered, and the default renders.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x = torch.empty(2, 16, 4, 1024).transpose(-1, -2)
        xt = torch.empty(2, 1024, 4, 16).permute(0, 3, 1, 2)
        bound = cpu_bind(_gathered_rows_over_heads, (x, xt))
        assert _jam_seed(bound) is None
        assert not any(
            seed.config.get("cute_grid_lane_jam")
            for seed in bound.config_spec.compiler_seed_configs
        )
        bound.to_code(bound.config_spec.default_config())


def test_a_one_axis_grid_gets_no_seed() -> None:
    # A one-axis grid tile lays out flattened and indexes its lanes through a
    # copy of the lane index (indices_0 = offsets_0), which the jam reads as
    # the lane index (_read_lane_index_copies): its lanes jam too. The seed
    # is still for N-D grids only.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_gathered_row_dot, _gathered_rows())
        assert _jam_seed(bound) is None
        config = helion.Config(
            block_sizes=[8],
            num_threads=[1, 128],
            reduction_loops=[512],
            cute_grid_lane_jam=True,
        )
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert "for lane_0 in range(8)" not in code
    assert "_jam_vec" in code


@helion.kernel(backend="cute", static_shapes=True)
def _masked_gathered_row_dot(
    x: torch.Tensor, xt: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    m = x.size(0)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        dot = torch.sum(
            x[tile_m, :].to(torch.float32) * xt[tile_m, :].to(torch.float32), dim=-1
        )
        out[tile_m] = dot * hl.load(y, [tile_m.index], extra_mask=tile_m.index < 30)
    return out


def test_a_mask_over_a_copy_of_the_lane_index_declines() -> None:
    # tile_m.index < 30 compares the lane index's copy (indices_0), which the
    # jam reads as the lane index itself: the mask over the lane index
    # declines the jam as it would read directly, and the lanes stay a loop.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x, xt = _gathered_rows()
        y = torch.empty(64, dtype=torch.float32)
        bound = cpu_bind(_masked_gathered_row_dot, (x, xt, y))
        config = helion.Config(
            block_sizes=[8],
            num_threads=[1, 128],
            reduction_loops=[512],
            cute_grid_lane_jam=True,
        )
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert "_jam_vec" not in code
    assert "for lane_0 in range(8)" in code


@helion.kernel(backend="cute", static_shapes=True, index_dtype=torch.int64)
def _narrowed_lane_index_sums(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(2**32, 2**32 + 8):
        v = tile.index.to(torch.int32).to(torch.float32)
        s = torch.sum(v[:, None] * x[None, :], dim=-1)
        hl.atomic_add(out, [tile.index % 32], s)
    return out


def test_a_cast_of_the_lane_index_is_not_a_copy() -> None:
    # Under index_dtype=torch.int64 the lane index is an Int64 past 2**32,
    # which tile.index.to(torch.int32) wraps:
    #     offsets_0 = offsets_base_0 + cutlass.Int32(lane_0)
    #     v_0 = cutlass.Int32(offsets_0)
    #     v_1 = cutlass.Float32(v_0)
    # The jam reads a plain copy of the index as the index
    # (_read_lane_index_copies), not the cast: read for v_0, each lane would
    # emit v_1_lane0 = cutlass.Float32(offsets_0_lane0), about 2**32 where
    # the wrapped value is the lane's 0 to 7.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        args = (torch.empty(64), torch.empty(32))
        bound = cpu_bind(_narrowed_lane_index_sums, args)
        config = helion.Config(
            block_sizes=[8],
            num_threads=[1, 8],
            reduction_loops=[8],
            cute_privatize_atomics=True,
            cute_grid_lane_jam=True,
        )
        code = bound.to_code(bound.config_spec.normalized_config(config))
    assert "for lane_0 in range(8)" not in code
    assert "v_0_lane0 = cutlass.Int32(offsets_0_lane0)" in code
    assert "v_1_lane0 = cutlass.Float32(v_0_lane0)" in code


@helion.kernel(backend="cute", static_shapes=True)
def _weighted_column_sums(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, n = x.size(0), x.size(2)
    out = torch.empty([b, n], dtype=torch.float32, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        weights = w[:].to(torch.float32)
        out[tile_b, tile_n] = torch.sum(
            x[tile_b, :, tile_n].to(torch.float32) * weights[None, :, None], dim=1
        )
    return out


def test_weighted_column_sums_seed_jammed_columns() -> None:
    # The columns are ``x``'s stride-1 dim, so the lanes' elements of a row
    # are one packet.  ``w[:]`` walks the reduced rows without the lanes'
    # axis, and each lane stores its column's sum: the jam takes both.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        x = torch.empty(2, 512, 64, dtype=torch.bfloat16)
        w = torch.empty(512, dtype=torch.bfloat16)
        bound = cpu_bind(_weighted_column_sums, (x, w))
        seed = _jam_seed(bound)
        assert seed is not None
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "for lane_1 in range(8)" not in code
    assert _packet_loads(code, "x") == 1


@helion.kernel(backend="cute", static_shapes=True)
def _two_reloaded_rows(
    grad: torch.Tensor, scores: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    # The second sweep reads ``grad`` and ``scores`` again, each on its own:
    # each lane caches two values per key.
    bh, q_len = scores.size(0), scores.size(1)
    heads = bias.size(0)
    out = torch.empty_like(scores)
    for tile_bh, tile_q in hl.tile([bh, q_len]):
        head = tile_bh.index % heads
        g = grad[tile_bh, tile_q, :].to(torch.float32)
        s = scores[tile_bh, tile_q, :].to(torch.float32)
        total = torch.sum(g * (s + bias[head, tile_q, :]), dim=-1, keepdim=True)
        out[tile_bh, tile_q, :] = (g * total + s).to(out.dtype)
    return out


def test_two_reloaded_loads_count_against_the_register_budget() -> None:
    # Four lanes of 2048 keys on 128 threads: one cached load would hold 64
    # values per thread, but two hold 128, past what the jam's lanes may
    # copy.  The seed reloads from memory, and its lanes jam.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        rows = torch.empty(16, 4, 2048, dtype=torch.bfloat16)
        bias = head_bias(8, 4, 2048, "cpu")
        bound = cpu_bind(_two_reloaded_rows, (rows, rows, bias))
        seed = _jam_seed(bound)
        assert seed is not None
        assert seed.config["cute_reduction_reloads"] == ["gmem"]
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "for lane_0 in range(4)" not in code


@helion.kernel(backend="cute", static_shapes=True)
def _row_plus_bias_by_asm(rows: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    # A one-instruction pure asm adds each row's head bias row, which the
    # sum and the output both read.
    bh, q_len = rows.size(0), rows.size(1)
    heads = bias.size(0)
    out = torch.empty_like(rows)
    for tile_bh, tile_q in hl.tile([bh, q_len]):
        head = tile_bh.index % heads
        v = hl.inline_asm_elementwise(
            "add.f32 $0, $1, $2;",
            "=f,f,f",
            [rows[tile_bh, tile_q, :].to(torch.float32), bias[head, tile_q, :]],
            torch.float32,
            True,
            1,
        )
        total = torch.sum(v, dim=-1, keepdim=True)
        out[tile_bh, tile_q, :] = (v * total).to(out.dtype)
    return out


def test_a_cheap_pure_asm_counts_the_loads_it_reads() -> None:
    # The output sweep computes the one-instruction asm again, so the fuser
    # caches its two loads, not the asm: 128 values per thread for four
    # lanes of 2048 keys, past what the jam's lanes may copy.  The seed
    # reloads from memory, and its lanes jam.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        rows = torch.empty(16, 4, 2048, dtype=torch.bfloat16)
        bias = head_bias(8, 4, 2048, "cpu")
        bound = cpu_bind(_row_plus_bias_by_asm, (rows, bias))
        seed = _jam_seed(bound)
        assert seed is not None
        assert seed.config["cute_reduction_reloads"] == ["gmem"]
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "for lane_0 in range(4)" not in code


@helion.kernel(backend="cute", static_shapes=True)
def _three_reloaded_rows(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    # The second sweep reads ``a``, ``b`` and ``c`` again: three cached
    # values per key.
    bh, q_len = a.size(0), a.size(1)
    heads = bias.size(0)
    out = torch.empty_like(a)
    for tile_bh, tile_q in hl.tile([bh, q_len]):
        head = tile_bh.index % heads
        x = a[tile_bh, tile_q, :].to(torch.float32)
        y = b[tile_bh, tile_q, :].to(torch.float32)
        z = c[tile_bh, tile_q, :].to(torch.float32)
        total = torch.sum(x * y * (z + bias[head, tile_q, :]), dim=-1, keepdim=True)
        out[tile_bh, tile_q, :] = (x * total + y * z).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _exp_rows(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    # Both sweeps take three exponentials of one row, which register reloads
    # carry from the first: three cached values per key.
    bh, q_len = x.size(0), x.size(1)
    heads = bias.size(0)
    out = torch.empty_like(x)
    for tile_bh, tile_q in hl.tile([bh, q_len]):
        head = tile_bh.index % heads
        v = x[tile_bh, tile_q, :].to(torch.float32) + bias[head, tile_q, :]
        total = torch.sum(
            torch.exp(v) + torch.exp(-v) + torch.exp(2 * v), dim=-1, keepdim=True
        )
        out[tile_bh, tile_q, :] = (
            (torch.exp(v) - torch.exp(-v) + torch.exp(2 * v)) / total
        ).to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("fn", "keys", "rows"),
    [(_three_reloaded_rows, 600, 3), (_exp_rows, 1024, 1)],
    ids=["padded_chunk", "carried_exponentials"],
)
def test_the_register_budget_counts_every_cache(
    fn: helion.Kernel, keys: int, rows: int
) -> None:
    # Four lanes on 128 threads.  600 keys take a 1024-key chunk, and each
    # cache holds a thread's eight elements of it, padding included: three
    # reread rows are 96 values per thread, not 60.  Three exponentials of a
    # row are three caches besides its loads.  The lanes' caches would not
    # fit, so the seed reloads from memory, and its lanes jam.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        loaded = torch.empty(16, 4, keys, dtype=torch.bfloat16)
        bound = cpu_bind(fn, (*[loaded] * rows, head_bias(8, 4, keys, "cpu")))
        seed = _jam_seed(bound)
        assert seed is not None
        assert seed.config["cute_reduction_reloads"] == ["gmem"]
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "for lane_0 in range(4)" not in code


def test_a_device_loop_beside_the_reduction_gets_no_seed() -> None:
    # The seed tiles every block but the lanes' by 1 on one thread: a device
    # loop's 512 columns would run on one thread per row.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_gathered_row_scale, _gathered_rows())
        assert _jam_seed(bound) is None


def test_an_odd_row_count_still_seeds_one_lane() -> None:
    # Fifteen rows leave one lane per CTA; the seed keeps the knob
    # searchable at every row count (one search space for autotune_multi).
    fingerprints = set()
    for rows in (15, 16):
        with _head_rows_bound(head_bias(8, 4, 512, "cpu"), rows=rows) as bound:
            seed = _jam_seed(bound)
            assert seed is not None
            assert seed.block_sizes == [1 if rows == 15 else 4, 1]
            fingerprints.add(bound.config_spec.structural_fingerprint())
    assert len(fingerprints) == 1


def test_a_dynamic_shape_gets_no_head_rows_seed() -> None:
    # The rows' tile keeps a mask, which the jam does not take: the seed's
    # knob would change nothing.
    with _head_rows_bound(head_bias(8, 4, 512, "cpu"), static_shapes=False) as bound:
        assert _jam_seed(bound) is None


def _scatter_code(
    kernel: object = bucket_grad_scatter,
    *,
    out_dtype: torch.dtype = torch.float32,
    **knobs: object,
) -> str:
    """``kernel`` (``bucket_grad_scatter`` or a variant) at ``SCATTER_CONFIG``
    with the jam on, plus ``knobs``, for 16 x 2 x 8 x 256 bf16 gradients and
    a 32 x 2 ``out_dtype`` target."""
    bound_kernel = helion.kernel(kernel, backend="cute", static_shapes=True)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(
            bound_kernel,
            (
                torch.empty(16, 2, 8, 256, dtype=torch.bfloat16),
                torch.empty(8, 256, dtype=torch.int64),
                torch.empty(32, 2, dtype=out_dtype),
            ),
        )
        config = {**SCATTER_CONFIG, "cute_grid_lane_jam": True, **knobs}
        return bound.to_code(
            bound.config_spec.normalized_config(helion.Config(**config))
        )


def _private_adds(code: str) -> list[int]:
    """How many ``if`` tests guard each add into the shared-memory copy of
    ``out``, in order."""
    depths: list[int] = []

    def walk(stmts: list[ast.stmt], depth: int) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                walk(stmt.body, depth + 1)
                walk(stmt.orelse, depth + 1)
            elif isinstance(stmt, ast.For):
                walk(stmt.body, depth)
            elif (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and ast.unparse(stmt.value.func) == "cute.arch.atomic_add"
                and "_private_out.iterator" in ast.unparse(stmt.value.args[0])
            ):
                depths.append(depth)

    (kernel,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    ]
    walk(kernel.body, 0)
    return depths


def test_privatized_adds_jam_into_the_batch_loop() -> None:
    # The eight key lanes jam into the batch sum's loop, which loads each
    # batch's eight keys of the gradient as one packet; each lane's add goes
    # to the shared-memory copy only where no earlier lane addresses its
    # cell, carrying the later lanes' values for that cell in lane order.
    # Each lane's value is bound to a name once.
    code = _scatter_code()
    assert "for lane_2 in range(8)" not in code
    assert code.count(_BIAS_PACKET) == 1
    assert _private_adds(code) == list(range(8))
    for lane in range(8):
        assert code.count(f"cutlass.Float32(total_lane{lane})") == 1
    for lane in range(1, 8):
        assert (
            f"_jam_add = _jam_add + _jam_val_{lane} "
            f"if _jam_cell_{lane} == _jam_cell else _jam_add"
        ) in code
    off = _scatter_code(cute_grid_lane_jam=False)
    assert "for lane_2 in range(8)" in off
    assert _private_adds(off) == [0]


def test_global_atomic_adds_keep_the_lane_loop() -> None:
    # Without the shared-memory copy each add is a global atomic, which the
    # jam does not reorder.
    code = _scatter_code(cute_privatize_atomics=False)
    assert "for lane_2 in range(8)" in code
    assert "_jam_cell" not in code


def test_two_adds_into_the_copy_keep_the_lane_loop() -> None:
    # The jam combines the lanes' copies of a copy's one add
    # (``_private_atomics``); combining each of two adds' copies on its own
    # would be as sound, but such a body keeps the lane loop.
    code = _scatter_code(bucket_grad_scatter_twice)
    assert "for lane_2 in range(8)" in code
    assert _private_adds(code) == [0, 0]


def _positive_count_scatter(
    grads: torch.Tensor, buckets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``bucket_grad_scatter`` adding the positive int32 totals only: the
    lowering skips a zero int add (``if v: cute.arch.atomic_add(...)``)."""
    _, heads, q_len, k_len = grads.shape
    for tile_h, tile_q, tile_k in hl.tile([heads, q_len, k_len]):
        total = torch.sum(grads[:, tile_h, tile_q, tile_k].to(torch.int32), dim=0)
        head = tile_h.index.unsqueeze(1).unsqueeze(2)
        hl.atomic_add(
            out,
            [buckets[tile_q, tile_k].unsqueeze(0), head],
            torch.where(total > 0, total, 0),
        )
    return out


def test_an_add_in_a_per_lane_branch_keeps_the_lane_loop() -> None:
    # Each lane's add sits in a branch on its own total, so the lanes'
    # copies of the add would not sit side by side to combine; issuing the
    # eight adds one after another measured slower than the lane loop.
    code = _scatter_code(_positive_count_scatter, out_dtype=torch.int32)
    assert "for lane_2 in range(8)" in code
    assert "_jam_cell" not in code


def test_privatized_adds_combine_under_another_addend_keyword() -> None:
    # Some CUTLASS wheels name the addend ``value``; the lowering follows
    # the installed signature, and so does the combining.  A process's first
    # CuTe dispatch reloads the codegen modules, which would rebind the
    # resolver patched below.
    repair_backend_codegen("cute")
    resolve = atomic_ops._resolve_cute_atomic_kwargs
    with patch.object(
        atomic_ops,
        "_resolve_cute_atomic_kwargs",
        lambda func, names: [
            "value" if n == "val" else n for n in resolve(func, names)
        ],
    ):
        code = _scatter_code()
    assert "for lane_2 in range(8)" not in code
    assert _private_adds(code) == list(range(8))
    assert "value=_jam_add" in code
    assert "val=" not in code


def _transposed_sum_code(
    n_c: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    *,
    jam: bool = True,
    out_offset: int = 0,
    **knobs: object,
) -> str:
    """``scaled_copy_and_sum`` over ``[2, 128, n_c]``, rendered on CPU at
    ``TRANSPOSED_SUM_CONFIG`` and ``knobs``: eight blocked column lanes
    around the r loop."""
    kernel = helion.kernel(
        scaled_copy_and_sum, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        args = transposed_sum_inputs(2, n_c, dtype, out_offset=out_offset)
        bound = cpu_bind(kernel, args)
        return bound.to_code(
            helion.Config(**TRANSPOSED_SUM_CONFIG, cute_grid_lane_jam=jam, **knobs)
        )


def test_jam_stores_the_column_lanes_of_one_r_as_a_packet() -> None:
    # Jammed, the eight column lanes' bf16 stores of one r address eight
    # consecutive elements of out's stride-1 dimension: one 16-byte packet
    # (inside the r vector loop), and the fp32 sums two packets of four.
    # (``cute_pair_lane_math`` off: one r lane, and its packet, per vector
    # loop body.)
    code = _transposed_sum_code(cute_pair_lane_math=False)
    assert "for lane_1 in range(" not in code
    assert code.count("_cute_store_u16_vec(") == 1
    assert code.count("_cute_store_u32_vec(") == 2
    assert ").store(" not in code
    # The packet is lane 0's address with the lanes' values in lane order.
    (packet,) = [line for line in code.splitlines() if "_cute_store_u16_vec(" in line]
    assert "indices_1_lane0" in packet
    assert "indices_1_lane1" not in packet
    assert all(f"_lane{lane})" in packet for lane in range(8))
    # Knob off: the rolled lane loop and its scalar stores.
    rolled = _transposed_sum_code(jam=False)
    assert "for lane_1 in range(8)" in rolled
    assert "_cute_store_u16_vec(" not in rolled
    assert ").store(" in rolled


def test_fp32_column_lanes_store_two_packets_of_four() -> None:
    code = _transposed_sum_code(dtype=torch.float32)
    # 32 bytes of eight fp32 lanes: two 16-byte packets per r, two for the sums.
    assert code.count("_cute_store_u32_vec(") == 4
    assert ").store(" not in code


def test_a_misaligned_view_keeps_scalar_stores() -> None:
    # out one element into its storage: lane 0's address is 2 bytes past a
    # 16-byte boundary, so no packet; the aligned sums still take theirs.
    # (``cute_pair_lane_math`` off: one r lane, and its eight stores, per
    # vector loop body.)
    code = _transposed_sum_code(out_offset=1, cute_pair_lane_math=False)
    assert "_cute_store_u16_vec(" not in code
    assert code.count(").store(") == 8
    assert code.count("_cute_store_u32_vec(") == 2


@pytest.mark.parametrize("n_c", [36, 40])
def test_a_column_tail_keeps_the_rolled_lanes(n_c: int) -> None:
    # 36 or 40 columns leave the last tile's lanes partly out of bounds: the
    # lanes are guarded, the jam declines, and every store stays scalar.
    code = _transposed_sum_code(n_c=n_c)
    assert "for lane_1 in range(8)" in code
    assert "_cute_store_u16_vec(" not in code
    assert ").store(" in code


def _column_store_bound(
    n_c: int = 64, dtype: torch.dtype = torch.bfloat16
) -> helion.runtime.kernel.BoundKernel:
    """``scaled_copy_and_sum`` over ``[2, 128, n_c]`` bound on CPU, in the
    caller's ``cpu_render_target``."""
    kernel = helion.kernel(
        scaled_copy_and_sum, backend="cute", static_shapes=True, autotune_effort="none"
    )
    return cpu_bind(kernel, transposed_sum_inputs(2, n_c, dtype))


def _column_store_seeds(
    bound: helion.runtime.kernel.BoundKernel,
) -> list[helion.Config] | None:
    """``CuteJammedColumnStoreHeuristic``'s seeds for ``bound``, asked
    directly (``_jam_plan``'s reason)."""
    return CuteJammedColumnStoreHeuristic.get_seed_configs(
        bound.env, bound.host_function.device_ir
    )


def test_a_column_store_beside_a_walked_load_gets_two_jam_seeds() -> None:
    # The r loop loads x along r (its own axis) and stores out along the
    # column axis: eight blocked column lanes on 8 or 4 threads, r on threads
    # of 32-byte packets (16 bf16), the jam on.  Both seeds render the
    # columns' stores of one r as packets.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _column_store_bound()
        seeds = _column_store_seeds(bound)
        assert seeds is not None
        configs = [seed.config for seed in seeds]
        assert [c["block_sizes"] for c in configs] == [[1, 64, 128], [1, 32, 128]]
        assert [c["num_threads"] for c in configs] == [[1, 8, 8], [1, 4, 8]]
        for config in configs:
            assert config["cute_vector_widths"] == [1, 1, 16]
            assert config["cute_lane_layouts"] == ["blocked"] * 3
            assert config["cute_grid_lane_jam"] is True
        for seed in seeds:
            code = bound.to_code(seed)
            assert "for lane_1 in range(" not in code
            # One packet per r.  The seeds leave ``cute_pair_lane_math`` out,
            # which is the knob on: a vector loop body holds two r lanes.
            first, second = (
                line for line in code.splitlines() if "_cute_store_u16_vec(" in line
            )
            assert "cutlass.Int32(indices_2) *" in first
            assert "cutlass.Int32(indices_2_b) *" in second
            assert ").store(" not in code
    # fp32: 4 lanes of 4 bytes, on 8 or 4 threads; r packets of 8.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _column_store_bound(dtype=torch.float32)
        seeds = _column_store_seeds(bound)
        assert seeds is not None
        configs = [seed.config for seed in seeds]
        assert [c["block_sizes"] for c in configs] == [[1, 32, 128], [1, 16, 128]]
        assert all(c["cute_vector_widths"] == [1, 1, 8] for c in configs)
        for seed in seeds:
            code = bound.to_code(seed)
            assert "_cute_store_u32_vec(" in code
            assert ").store(" not in code


@pytest.mark.parametrize(("n_c", "tile"), [(36, 4), (40, 8)])
def test_the_column_store_seed_keeps_the_search_space_at_any_extent(
    n_c: int, tile: int
) -> None:
    # 36 or 40 columns: no tile of 4 or 8 threads divides them, so the seed
    # falls back to one thread of one packet's lanes (4 bf16 lanes for
    # 36, 8 for 40), which does; the knob stays searchable, and the search
    # space is the 64-column kernel's (``autotune_multi`` compares them).
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _column_store_bound(n_c)
        seeds = _column_store_seeds(bound)
        assert seeds is not None
        assert [seed.config["block_sizes"] for seed in seeds] == [[1, tile, 128]]
        assert [seed.config["num_threads"] for seed in seeds] == [[1, 1, 8]]
        fingerprint = _column_store_bound(64).config_spec.structural_fingerprint()
        # Searchable at 64 columns (without a jam seed the search choices
        # are only False), and the same at 36 and 40.
        knob = ("cute_grid_lane_jam", "enum", "False", "True")
        assert (*knob, "search", "False", "True") in fingerprint
        assert bound.config_spec.structural_fingerprint() == fingerprint


def test_no_column_store_seed_without_a_store_along_a_grid_axis() -> None:
    # row_norm's loops store along their own axis, T5's softmax along keys:
    # no store of a grid axis's stride-1 dimension inside a loop.
    kernel = helion.kernel(
        row_norm, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(kernel, (torch.empty(64, 2048, dtype=torch.bfloat16),))
        plan = CuteJammedColumnStoreHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
        assert plan is None
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = _bind(256)
        assert _jam_plan(bound) is not None
        plan = CuteJammedColumnStoreHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
        assert plan is None


@contextlib.contextmanager
def _gathered_bias_bound(
    *,
    batch: int = 8,
    heads: int = 4,
    queries: int = 6,
    keys: int = 49,
    static_shapes: bool = True,
) -> Iterator[BoundKernel]:
    """``gathered_bias_softmax`` bound on CPU to ``[batch, heads, queries,
    keys]`` bf16 scores, a ``[queries, keys]`` position index into a
    ``[13, heads]`` table and the masks of four windows."""
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        kernel = helion.kernel(
            gathered_bias_softmax, backend="cute", static_shapes=static_shapes
        )
        yield cpu_bind(
            kernel,
            (
                torch.empty(batch, heads, queries, keys, dtype=torch.bfloat16),
                torch.empty(queries, keys, dtype=torch.int64),
                torch.empty(13, heads, dtype=torch.bfloat16),
                torch.empty(4, queries, keys, dtype=torch.bfloat16),
            ),
        )


def _gathered_bias_code(**knobs: object) -> str:
    with _gathered_bias_bound() as bound:
        return bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(**{**SHARED_LOADS_CONFIG, **knobs})
            )
        )


def _loads_of(code: str, tensor: str) -> int:
    return sum(f"{tensor}.iterator" in line for line in code.splitlines())


def test_batch_lanes_share_the_caches_they_fill_alike() -> None:
    # Four batches a thread: the position index is that of the row's query,
    # so its load runs once and its register cache stays the cache the rolled
    # loop allocates, while each lane gets copies of the caches of its own
    # scores and mask row.  The bias gathered through the index is no cached
    # value (each sweep gathers it again), and the same for every batch: a
    # sweep gathers it once for the four lanes.
    rolled = _gathered_bias_code(cute_grid_lane_jam=False)
    assert "for lane_0 in range(4)" in rolled
    code = _gathered_bias_code(cute_grid_lane_jam=True)
    assert "for lane_0 in range(4)" not in code
    assert (_loads_of(code, "index"), _loads_of(code, "table")) == (1, 3)
    assert (_loads_of(code, "scores"), _loads_of(code, "mask")) == (4, 4)
    assert "_fuse_cache_0 = cute.make_rmem_tensor(" in code
    assert "_fuse_cache_0_lane" not in code
    for cache in ("_fuse_cache_1", "_fuse_cache_2"):
        assert f"{cache} = cute.make_rmem_tensor(" not in code
        for lane in range(4):
            assert f"{cache}_lane{lane} = cute.make_rmem_tensor(4, " in code
    # The budget counts the copies alone.  A row on eight threads takes seven
    # trips: each lane's copies hold two values of seven trips, fourteen
    # elements a lane and 56 of the 64 the lanes may hold together, where the
    # index's cache copied with them would make 84.  Eight lanes' copies
    # would hold 112, so their loop stays rolled.
    seven_trips = {"reduction_loops": [8], "cute_grid_lane_jam": True}
    four = _gathered_bias_code(num_threads=[2, 1, 1, 8], **seven_trips)
    assert "for lane_0 in range(4)" not in four
    assert "_fuse_cache_0 = cute.make_rmem_tensor(7, " in four
    assert "_fuse_cache_1_lane3 = cute.make_rmem_tensor(7, " in four
    eight = _gathered_bias_code(num_threads=[1, 1, 1, 8], **seven_trips)
    assert "for lane_0 in range(8)" in eight


def test_the_jam_is_given_every_tensor_of_the_device_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A cache is shared by the facts of the device function, read when the
    # pass runs: all its tensor arguments, the pairs proven disjoint (the
    # output is the kernel's own allocation) and the arguments its device IR
    # stores through.
    from helion._compiler.cute import jam_grid_lanes as jam_module

    given: list[MemoryFacts] = []
    jam = jam_module.jam_grid_lanes

    def record(body: list[ast.stmt], **facts: Any) -> list[ast.stmt]:
        given.append(facts["memory"])
        return jam(body, **facts)

    monkeypatch.setattr(jam_module, "jam_grid_lanes", record)
    _gathered_bias_code(cute_grid_lane_jam=True)
    (memory,) = given
    inputs = {"scores", "index", "table", "mask"}
    assert memory.tensors == inputs | {"out"}
    assert memory.written == frozenset({"out"})
    assert {frozenset({"out", name}) for name in inputs} <= set(memory.disjoint)
    assert memory.proven_apart(["out"])


def test_a_cache_is_not_shared_beside_a_tensor_the_lanes_do_not_load() -> None:
    # The logits' gain is loaded ahead of the keys' sweeps, so the lanes'
    # device loops name it nowhere.  Where it is a column behind the
    # output's rows in the output's buffer, the output is not proven apart
    # from every other tensor of the kernel: each lane keeps its copy of the
    # index's cache and gathers its own bias, as without shared caches.
    # Where it is a column of the buffer the scores are a view of, nothing
    # is stored through either, and the cache is shared.
    dtype = torch.bfloat16
    batch, heads, queries, keys = 8, 4, 6, 49
    index = torch.empty(queries, keys, dtype=torch.int64)
    table = torch.empty(13, heads, dtype=dtype)
    mask = torch.empty(4, queries, keys, dtype=dtype)
    padded = [torch.empty(batch, heads, queries, keys + 1, dtype=dtype) for _ in "so"]
    scores, out = (tensor[:, :, :, :keys] for tensor in padded)
    for gain, shared in (
        (torch.empty(heads, queries, dtype=dtype), True),
        (padded[0][0, :, :, keys], True),
        (padded[1][0, :, :, keys], False),
    ):
        with cpu_render_target(reduction_smem_budget_bytes=232448):
            kernel = helion.kernel(
                gained_bias_softmax_into, backend="cute", static_shapes=True
            )
            bound = cpu_bind(kernel, (scores, index, table, mask, gain, out))
            code = bound.to_code(
                bound.config_spec.normalized_config(
                    helion.Config(**SHARED_LOADS_CONFIG, cute_grid_lane_jam=True)
                )
            )
        assert "for lane_0 in range(4)" not in code
        assert ("_fuse_cache_0 = cute.make_rmem_tensor(" in code) is shared
        assert ("_fuse_cache_0_lane0 = cute.make_rmem_tensor(" in code) is not shared
        # (a sweep gathers the bias once for the four lanes, or once a lane)
        assert (_loads_of(code, "table") == 3) is shared


def test_a_cache_is_shared_only_in_code_whose_calls_are_held_to_the_proof() -> None:
    # The output is the caller's and lies apart from every input at the
    # bind: the bound kernel's own launches, which dispatch holds to the
    # storage spans of its key, share the index's cache.  A module exported
    # without its storage facts and an Inductor graph launch the same
    # binding's code for calls that nothing holds to those spans: there
    # each lane keeps its copy, also where the graph copies every tensor.
    dtype = torch.bfloat16
    batch, heads, queries, keys = 8, 4, 6, 49
    args = (
        torch.empty(batch, heads, queries, keys, dtype=dtype),
        torch.empty(queries, keys, dtype=torch.int64),
        torch.empty(13, heads, dtype=dtype),
        torch.empty(4, queries, keys, dtype=dtype),
        torch.empty(heads, queries, dtype=dtype),
        torch.empty(batch, heads, queries, keys, dtype=dtype),
    )
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        kernel = helion.kernel(
            gained_bias_softmax_into, backend="cute", static_shapes=True
        )
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.normalized_config(
            helion.Config(**SHARED_LOADS_CONFIG, cute_grid_lane_jam=True)
        )
        codes = {"the bound kernel's own launches": bound.to_code(config)}
        for name, context in codes_not_held_to_the_storage_facts(bound).items():
            with context():
                codes[name] = bound.to_code(config)
    assert len(codes) == 4
    for name, code in codes.items():
        shared = name == "the bound kernel's own launches"
        assert ("_fuse_cache_0 = cute.make_rmem_tensor(" in code) is shared, name
        assert ("_fuse_cache_0_lane0 = cute.make_rmem_tensor(" in code) is not shared
    # A kernel that stores into its own allocation keeps the shared cache
    # in every code: no call can hand it that tensor under another name.
    with _gathered_bias_bound() as own:
        own_config = own.config_spec.normalized_config(
            helion.Config(**SHARED_LOADS_CONFIG, cute_grid_lane_jam=True)
        )
        code = own.to_code(own_config)
        assert "_fuse_cache_0 = cute.make_rmem_tensor(" in code
        for context in codes_not_held_to_the_storage_facts(own).values():
            with context():
                assert own.to_code(own_config) == code


def _shared_load_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """``cute_shared_load_lane_jam``'s seeds for ``bound``, none where the
    heuristic does not apply."""
    host = bound.host_function
    assert host is not None
    heuristic = CuteSharedLoadLaneJamHeuristic
    if not heuristic.is_eligible(bound.env, host.device_ir):
        return []
    seeds = heuristic.get_seed_configs(bound.env, host.device_ir)
    assert seeds is not None
    assert seeds[0] == heuristic.get_seed_config(bound.env, host.device_ir)
    return [seed.config for seed in seeds]


def test_rows_that_share_their_gathered_bias_seed_jammed_batch_lanes() -> None:
    # Swin's layout, [512, 16, 49, 49]: the batches share the index and the
    # bias (the heads share the index and the mask: as many loads, on the
    # shorter axis).  Four batches a thread; the seed counts a lane's scores,
    # mask row and exponentials for each trip (the exponentials, computed
    # from the gathered bias, are counted though no sweep caches them), so
    # at most five trips fit the jam's 64 elements and the row's 49 keys
    # take four on 16 threads; eight lane threads fill a CTA of 128.  Eight
    # batches a thread leave two trips, on a warp.
    with _gathered_bias_bound(batch=512, heads=16, queries=49) as bound:
        first, second = _shared_load_seeds(bound)
    assert first == {
        "block_sizes": [32, 1, 1],
        "num_threads": [8, 1, 1, 16],
        "reduction_loops": [16],
        "cute_reduction_reloads": ["register"],
        "cute_grid_lane_jam": True,
    }
    assert second == {**first, "num_threads": [4, 1, 1, 32], "reduction_loops": [32]}


def test_the_shared_load_seeds_reach_the_search_jammed() -> None:
    with _gathered_bias_bound() as bound:
        first, second = _shared_load_seeds(bound)
        # Eight batches: four lanes on two threads, the config
        # test_batch_lanes_share_the_caches_they_fill_alike renders, or eight
        # on one.
        assert first == {**SHARED_LOADS_CONFIG, "cute_grid_lane_jam": True}
        assert second == {
            **first,
            "num_threads": [1, 1, 1, 32],
            "reduction_loops": [32],
        }
        for seed in (first, second):
            searched = _assert_reaches_the_search(bound, helion.Config(**seed))
            for key, value in seed.items():
                assert searched.config[key] == value
        code = bound.to_code(bound.config_spec.normalized_config(searched))
    assert "for lane_0 in range(8)" not in code
    assert (_loads_of(code, "index"), _loads_of(code, "table")) == (1, 3)
    assert _loads_of(code, "scores") == 8


@pytest.mark.parametrize(
    ("shape", "seeds"),
    [
        # Rows of 128 keys take four trips on a warp; eight lanes may take
        # two, which a warp does not cover, and rows of 129 keys five: those
        # take cute_reduction_lane_jam's chunk on 128 threads.
        (
            {"keys": 128},
            [([8, 1, 1], [2, 1, 1, 32], [32]), ([8, 1, 1], [1, 1, 1, 128], [128])],
        ),
        (
            {"keys": 129},
            [([4, 1, 1], [1, 1, 1, 128], [256]), ([8, 1, 1], [1, 1, 1, 128], [256])],
        ),
        # Seven keys fit the search's smallest chunk: a persistent row.
        (
            {"keys": 7},
            [([8, 1, 1], [2, 1, 1, 8], [None]), ([8, 1, 1], [1, 1, 1, 8], [None])],
        ),
        # Six batches take two lanes (the lane index must be unmasked), and
        # the second seed's four are the first's two again; an odd count
        # takes one lane, which jams nothing and keeps the knob searchable.
        ({"batch": 6}, [([2, 1, 1], [1, 1, 1, 16], [16])]),
        ({"batch": 5}, [([1, 1, 1], [1, 1, 1, 16], [16])]),
    ],
    ids=[
        "a_warp_of_trips",
        "past_a_warp",
        "a_persistent_row",
        "six_batches",
        "odd_batches",
    ],
)
def test_the_shared_load_seeds_follow_the_extents(
    shape: dict[str, int], seeds: list[tuple[list[int], list[int], list[int | None]]]
) -> None:
    with _gathered_bias_bound(**shape) as bound:
        planted = _shared_load_seeds(bound)
        for seed in planted:
            # The search starts from the seed as planted.
            searched = _assert_reaches_the_search(bound, helion.Config(**seed))
            for key, value in seed.items():
                assert searched.config[key] == value
    assert [
        (seed["block_sizes"], seed["num_threads"], seed["reduction_loops"])
        for seed in planted
    ] == seeds
    assert all(seed["cute_reduction_reloads"] == ["register"] for seed in planted)


def test_a_row_whose_lanes_fit_no_trip_reloads_from_memory() -> None:
    # Eight lanes of nine values each would hold 72 elements a trip, past
    # the jam's 64: the row takes cute_reduction_lane_jam's chunk and
    # threads and reloads from memory.  For seven keys that chunk, 8, covers
    # the row and is no full-extent chunk the search keeps: a persistent row.
    with _gathered_bias_bound(keys=7) as bound:
        layout = CuteSharedLoadLaneJamHeuristic._layout(bound.env, 0, 9, 8)
    assert layout == (8, 1, 8, None, "gmem")


def test_the_shared_load_seed_opens_one_search_space_at_every_static_shape() -> None:
    # The seed is what makes cute_grid_lane_jam searchable, and autotune_multi
    # needs one search space for the shapes it tunes together: whatever the
    # extents, some seed sets the knob.  A dynamic shape proves no unmasked
    # lanes and gets none.
    for shape in ({}, {"batch": 5}, {"batch": 6}, {"keys": 7}, {"keys": 129}):
        with _gathered_bias_bound(**shape) as bound:
            assert _shared_load_seeds(bound)
            (entry,) = [
                entry
                for entry in bound.config_spec.structural_fingerprint()
                if entry[0] == "cute_grid_lane_jam"
            ]
            # The values and, behind "search", the ones the search takes.
            assert entry[1:] == ("enum", "False", "True", "search", "False", "True")
    with _gathered_bias_bound(static_shapes=False) as bound:
        assert _shared_load_seeds(bound) == []


def _tensor_bounded_queries(
    scores: torch.Tensor,
    index: torch.Tensor,
    table: torch.Tensor,
    mask: torch.Tensor,
    queries: torch.Tensor,
) -> torch.Tensor:
    """``gathered_bias_softmax`` over the first ``queries`` (a 0-d tensor)
    query rows: the query tile has no static size."""
    batch, heads, _, _ = scores.shape
    windows = mask.size(0)
    out = torch.zeros_like(scores)
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, queries]):
        position = index[tile_q, :]
        bias = table[position[None, :, :], tile_h.index[:, None, None]]
        x = (
            scores[tile_b, tile_h, tile_q, :].to(torch.float32)
            + bias.to(torch.float32)[None, :, :, :]
        )
        x = x + mask[tile_b.index % windows, tile_q, :].to(torch.float32)[:, None, :, :]
        unnormalized = torch.exp(x - torch.amax(x, dim=-1, keepdim=True))
        out[tile_b, tile_h, tile_q, :] = (
            unnormalized / torch.sum(unnormalized, dim=-1, keepdim=True)
        ).to(out.dtype)
    return out


def test_a_tensor_bounded_axis_is_no_lane_axis() -> None:
    # The query tile's end is a tensor, so the axis has no extent to rank:
    # it is skipped, and the batches still seed their lanes.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(
            helion.kernel(_tensor_bounded_queries, backend="cute", static_shapes=True),
            (
                torch.empty(8, 4, 6, 49, dtype=torch.bfloat16),
                torch.empty(6, 49, dtype=torch.int64),
                torch.empty(13, 4, dtype=torch.bfloat16),
                torch.empty(4, 6, 49, dtype=torch.bfloat16),
                torch.tensor(6),
            ),
        )
        seeds = _shared_load_seeds(bound)
    assert [seed["block_sizes"][0] for seed in seeds] == [8, 8]
    assert all(seed["cute_grid_lane_jam"] for seed in seeds)


def test_rows_that_share_no_load_get_no_shared_load_seed() -> None:
    # T5's bias softmax loads scores and bias of every (batch, head, query)
    # row, and its keys run in device loops; the heads-innermost bias rows
    # have ``cute_reduction_lane_jam``'s seed.
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        assert _shared_load_seeds(_bind(256)) == []
    with _head_rows_bound(head_bias(8, 4, 512, "cpu")) as bound:
        assert _jam_seed(bound) is not None
        assert _shared_load_seeds(bound) == []
