"""CPU source-generation coverage for typed byte MMA operand staging."""

from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import default_cute_mma_support
from helion._testing import pairwise
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_mma_dag_bytes import byte_matmul
from helion._testing.cute_mma_dag_bytes import byte_product
from helion._testing.cute_mma_dag_bytes import byte_rhs_tiled_matmul
from helion._testing.cute_mma_dag_bytes import largest_in_rows
from helion._testing.cute_mma_dag_bytes import require_byte_mma_mode
from helion._testing.cute_mma_dag_bytes import tcgen05_dag_config

pytestmark = pytest.mark.cpu_only


# Pairwise coverage spans both emitters, signedness, operand orientation, and
# aligned packet versus unaligned scalar loading without a full product.
@pytest.mark.parametrize(
    "mode,dtype,byte_rhs,transpose_byte,offset,output_dtype",
    pairwise(
        mode=("warp", "tcgen05"),
        dtype=(torch.int8, torch.uint8),
        byte_rhs=(False, True),
        transpose_byte=(False, True),
        offset=(0, 1),
        output_dtype=(torch.bfloat16, torch.float16),
    ),
)
def test_byte_operand_source(
    mode: str,
    dtype: torch.dtype,
    byte_rhs: bool,
    transpose_byte: bool,
    offset: int,
    output_dtype: torch.dtype,
) -> None:
    byte = torch.empty((64, 80), dtype=dtype)[:, offset : offset + 64]
    other = torch.empty((64, 64), dtype=output_dtype)
    args = (other, byte) if byte_rhs else (byte, other)
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(byte_matmul, backend="cute", static_shapes=True),
            (*args, byte_rhs, transpose_byte, False),
        )
        with bound.env:
            config = bound.config_spec.normalized_config(
                helion.Config(
                    block_sizes=[64],
                    cute_mma_dag=mode,
                    cute_mma_dag_warps=4,
                    cute_mma_dag_stages=1,
                )
            )
        source = bound.to_code(config)
    assert "_helion_mma_dag" in source
    assert "md_byte" in source
    if offset:
        op = "ldg_s8_pred" if dtype == torch.int8 else "ldg_u8_pred"
        assert f".{op}(" in source
    else:
        assert ".lds_v4_b32(" in source
        assert ".sts_v4_b32(" in source


def _top_level_index(body: list[ast.stmt], text: str) -> int:
    """The index of the one statement of ``body`` whose source holds ``text``."""
    (index,) = [i for i, node in enumerate(body) if text in ast.unparse(node)]
    return index


# An unaligned byte operand is staged by the threads' own scalar loads (a
# pass that rewrites nothing a TMA delivered) while the other operand comes
# by TMA: both operand sides and orientations of that pair.
@pytest.mark.parametrize(
    "byte_rhs,transpose_byte",
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_a_tma_operand_beside_a_scalar_pass_is_waited_for(
    byte_rhs: bool, transpose_byte: bool
) -> None:
    byte = torch.empty((64, 80), dtype=torch.int8)[:, 1:65]
    other = torch.empty((64, 64), dtype=torch.bfloat16)
    args = (other, byte) if byte_rhs else (byte, other)
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(byte_matmul, backend="cute", static_shapes=True),
            (*args, byte_rhs, transpose_byte, False),
        )
        with bound.env:
            config = bound.config_spec.normalized_config(
                helion.Config(
                    block_sizes=[64],
                    cute_mma_dag="tcgen05",
                    cute_mma_dag_warps=4,
                    cute_mma_dag_stages=1,
                )
            )
        source = bound.to_code(config)
    (kernel,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "_helion_byte_matmul"
    ]
    body = kernel.body
    # One TMA load, of the operand no pass touches, on the root frame's
    # barrier; the byte operand is loaded by the threads.
    assert source.count("cp_async_bulk_tensor_shared_cta_global(") == 1
    assert ".ldg_s8_pred(" in source
    issue = _top_level_index(body, "cp_async_bulk_tensor_shared_cta_global(")
    assert ast.unparse(body[issue]).rstrip().endswith(", md_sfr)")
    # Every thread waits for that load: a statement of the kernel body, under
    # no warp or thread condition, behind the pass and its fence and ahead of
    # the barrier that lets the first batch read both tiles.
    wait = _top_level_index(body, ".mbar_wait(md_sfr, 0)")
    assert isinstance(body[wait], ast.Expr)
    assert ast.unparse(body[wait - 1]) == (
        "cute.arch.fence_proxy(kind='async.shared', space='cta')"
    )
    assert ast.unparse(body[wait + 1]) == "cute.arch.barrier()"
    batch = min(
        i for i, node in enumerate(body) if ".tcgen05_mma(" in ast.unparse(node)
    )
    assert issue < wait < batch


def _tcgen05_source(
    kernel: helion.Kernel, args: tuple[object, ...], tiles: list[int], warps: int
) -> str:
    # (A GB300 has tiles of 8 columns, and the device of cpu_target() of 16 at least.)
    with gb300_target():
        bound = cpu_bind(kernel, args)
        with bound.env:
            config = bound.config_spec.normalized_config(
                tcgen05_dag_config(tiles, warps)
            )
        source = bound.to_code(config)
    assert ".tcgen05_mma(" in source
    return source


@pytest.mark.parametrize("loop, tiles", [(False, [64]), (True, [64, 64, 512])])
def test_threads_copy_byte_rows_longer_than_a_tma_box(
    loop: bool, tiles: list[int]
) -> None:
    # One TMA box loads a tile that threads convert, and a box has at most 256 elements
    # a dim. The plan had one of 512 x 64 here,
    #     'tma1_box': [512, 64]
    # and the launcher refused the kernel ("invalid mma_dag tensor-map wrapper plan").
    kernel, args, _product = byte_product(loop, torch.device("cpu"))
    source = _tcgen05_source(kernel, args, tiles, 4)
    (plan,) = [p for p in wrapper_plans(source) if p["kind"] == "helion_mma_dag_tma"]
    boxes = [plan[f"tma{i}_box"] for i in range(plan["tma_count"])]
    assert max(extent for box in boxes for extent in box) <= 256, boxes
    assert ".ldg_s8_pred(" in source


def test_tensor_cores_need_no_grid_of_warps() -> None:
    # 8 warps of 16 x 8 outputs each do not fit into a tile of 64 x 8. Only the warps'
    # MMA has such a grid, but the planner asked for one here, too, and ended in
    #     assert best is not None
    kernel, args, _product = byte_product(True, torch.device("cpu"))
    _tcgen05_source(kernel, args, [64, 8, 64], 8)
    # So did one that reduces the tile.
    x, w = (torch.zeros(rows, 64, dtype=torch.bfloat16) for rows in (64, 512))
    kernel = helion.kernel(largest_in_rows, backend="cute", static_shapes=True)
    _tcgen05_source(kernel, (x, w), [64, 8], 8)


def test_byte_to_fp32_keeps_the_generic_fallback() -> None:
    # The new packet protocol writes 16-bit operands. A tf32 destination
    # has a separate transpose/scatter contract and must not enter it.
    args = (
        torch.empty((64, 64), dtype=torch.int8),
        torch.empty((64, 64), dtype=torch.float32),
        False,
        False,
        False,
    )
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(byte_matmul, backend="cute", static_shapes=True), args
        )
        assert bound.config_spec.cute_mma_dag is None
        bound.to_code(helion.Config(block_sizes=[64]))


def test_byte_arithmetic_precedes_widening() -> None:
    # One source render witnesses wrapping byte arithmetic in the CPU lane;
    # the native module covers the overflow values for both signednesses.
    args = (
        torch.empty((64, 64), dtype=torch.int8),
        torch.empty((64, 64), dtype=torch.bfloat16),
        False,
        False,
        True,
    )
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(byte_matmul, backend="cute", static_shapes=True), args
        )
        source = bound.to_code(
            helion.Config(
                block_sizes=[64],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=1,
            )
        )
    assignments = {
        node.targets[0].id: node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    }
    byte_ones = {
        name
        for name, value in assignments.items()
        if ast.unparse(value) == "cutlass.Int8(1)"
    }
    assert byte_ones
    assert any(
        isinstance(value, ast.BinOp)
        and isinstance(value.op, ast.Add)
        and isinstance(value.right, ast.Name)
        and value.right.id in byte_ones
        and isinstance(value.left, ast.Name)
        and value.left.id.startswith("md_byte")
        for value in assignments.values()
    )


@pytest.mark.parametrize("columns", [8, 32])
def test_aligned_short_byte_rows_use_scalar_conversion(columns: int) -> None:
    # The address and pitch are packet aligned, but each RHS row is only
    # eight bytes. It has no 16-byte packet to stage in the raw tile.
    other = torch.empty((64, 64), dtype=torch.bfloat16)
    byte = torch.empty((64, max(16, columns)), dtype=torch.int8)[:, :columns]
    # The shared dot frontend currently requires N >= 16. Target the
    # warp owner's actual 16x8x16 atom to exercise its smaller legal tile,
    # including an 8-column tile of a wider tensor.
    with (
        cpu_target(),
        patch("helion._compat._min_dot_size", return_value=(16, 8, 16)),
    ):
        bound = cpu_bind(
            helion.kernel(byte_rhs_tiled_matmul, backend="cute", static_shapes=True),
            (other, byte),
        )
        source = bound.to_code(
            helion.Config(
                block_sizes=[64, 8],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=1,
            )
        )
    assert "_helion_mma_dag" in source
    assert ".ldg_s8_pred(" in source


@pytest.mark.parametrize(
    "mode,capability,supported,skip",
    [
        ("warp", (8, 0), False, False),
        ("tcgen05", (9, 0), True, True),
        ("tcgen05", (10, 0), True, False),
        ("tcgen05", (10, 0), False, True),
        ("tcgen05", (12, 0), True, True),
    ],
)
def test_native_byte_mma_mode_guard(
    mode: str, capability: tuple[int, int], supported: bool, skip: bool
) -> None:
    with (
        patch("torch.cuda.get_device_capability", return_value=capability),
        patch(
            "helion._testing.cute_mma_dag_bytes.get_cute_mma_support",
            return_value=default_cute_mma_support(tcgen05_f16bf16=supported),
        ),
    ):
        if skip:
            with pytest.raises(pytest.skip.Exception, match="SM100-family"):
                require_byte_mma_mode(mode)
        else:
            require_byte_mma_mode(mode)
