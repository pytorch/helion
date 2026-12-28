from __future__ import annotations

import ast
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")


from helion._compiler.cute.aux_copy_layout import launch_row_copy_bits
from helion._compiler.cute.aux_copy_layout import select_aux_copy_layout
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._testing import DEVICE
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_aux import aux_config as _config
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_aux import rank_two_inputs
from helion._testing.cute_aux import rank_two_multi_aux


@pytest.mark.parametrize("dtype_bits", [8, 16, 32, 64])
@pytest.mark.parametrize(
    "shape",
    [(128, 32), (128, 64), (64, 128), (32, 16), (16, 8), (128, 4), (8, 4), (96, 48)],
)
def test_aux_copy_layout_exact_ownership(
    shape: tuple[int, int], dtype_bits: int
) -> None:
    m, n = shape
    tm, tn, values = select_aux_copy_layout(m, n, dtype_bits)
    assert tm * tn == 32
    assert tm <= m and tn * values <= n
    assert values * dtype_bits <= 128
    owners: Counter[tuple[int, int]] = Counter()
    for lane in range(32):
        points = [
            (lane // tn + row * tm, lane % tn * values + col * tn * values + value)
            for row in range(m // tm)
            for col in range(n // (tn * values))
            for value in range(values)
        ]
        assert points and len(points) == m * n // 32
        owners.update(points)
    assert owners == Counter((row, col) for row in range(m) for col in range(n))


@pytest.mark.parametrize("dtype_bits", [8, 16, 32, 64])
def test_aux_copy_layout_preserves_old_safe_geometry(dtype_bits: int) -> None:
    assert select_aux_copy_layout(128, 128, dtype_bits) == (4, 8, 128 // dtype_bits)


def test_aux_copy_layout_narrow_vectors_and_mixed_dtypes() -> None:
    assert select_aux_copy_layout(128, 32, 16) == (8, 4, 8)
    assert select_aux_copy_layout(128, 32, 32) == (4, 8, 4)
    assert select_aux_copy_layout(128, 4, 16) == (32, 1, 4)
    assert select_aux_copy_layout(8, 4, 16) == (8, 4, 1)


@pytest.mark.cpu_only
def test_aux_copy_layout_caps_the_vector_at_the_pointer_alignment() -> None:
    # (a base 2, 4 or 8 bytes off a 16-byte boundary)
    assert select_aux_copy_layout(128, 64, 16, 16) == (4, 8, 1)
    assert select_aux_copy_layout(128, 64, 16, 32) == (4, 8, 2)
    assert select_aux_copy_layout(128, 64, 16, 64) == (4, 8, 4)
    assert select_aux_copy_layout(128, 64, 16, 128) == (4, 8, 8)
    for max_copy_bits in (8, 24):
        with pytest.raises(ValueError):
            select_aux_copy_layout(128, 64, 16, max_copy_bits)


@pytest.mark.cpu_only
def test_launch_row_copy_bits_reads_the_launch_tensors_rows() -> None:
    def tile(alignment: int, *stride: object) -> SimpleNamespace:
        return SimpleNamespace(
            stride=stride, iterator=SimpleNamespace(alignment=alignment)
        )

    assert launch_row_copy_bits(tile(16, 1024, 1), 16) == 128
    # a base 2 bytes off
    assert launch_row_copy_bits(tile(2, 1032, 1), 16) == 16
    # an aligned base, rows 2056 and 2058 bytes apart
    assert launch_row_copy_bits(tile(16, 1028, 1), 16) == 64
    assert launch_row_copy_bits(tile(8, 1029, 1), 16) == 16
    # a row vector viewed with a zero M stride
    assert launch_row_copy_bits(tile(16, 0, 1), 16) == 128
    # a layout CuTe gets at run time is copied without the check, at the
    # width the caller holds for it: an operand whose strides no key of the
    # binding holds takes single elements
    assert launch_row_copy_bits(tile(2, object(), 1), 16) == 128
    assert launch_row_copy_bits(tile(2, object(), 1), 16, 16) == 16
    assert launch_row_copy_bits(tile(16, 1024, 1), 16, 16) == 128
    # no contiguous run, static or beside a runtime row pitch
    assert launch_row_copy_bits(tile(16, 2048, 2), 16) == 16
    assert launch_row_copy_bits(tile(16, object(), 2), 16) == 16


@pytest.mark.parametrize(
    "args",
    [
        (0, 32, 16),
        (128, 0, 16),
        (-1, 32, 16),
        (128, 32, 0),
        (128, 32, 24),
        (128, 32, 256),
        (1, 1, 16),
        (3, 7, 16),
    ],
)
def test_aux_copy_layout_invalid_geometry(args: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        select_aux_copy_layout(*args)


def test_aux_copy_layout_last_row_last_subtile_bounds() -> None:
    # Actual failing multiwave coordinates: block103 + grid152 = work255.
    tm, tn, values = select_aux_copy_layout(128, 32, 16)
    last_vector_ends = []
    for lane in range(32):
        row = 384 + lane // tn + (128 // tm - 1) * tm
        column = 8064 + 3 * 32 + lane % tn * values
        last_vector_ends.append((row * 8192 + column + values) * 2)
    assert max(last_vector_ends) == 512 * 8192 * 2
    assert all(end <= 512 * 8192 * 2 for end in last_vector_ends)


def test_aux_copy_layout_of_separate_columns_takes_one_value() -> None:
    for dtype_bits in (8, 16, 32, 64):
        assert select_aux_copy_layout(128, 32, dtype_bits, dtype_bits) == (4, 8, 1)


@pytest.mark.parametrize("mixed", [False, True])
def test_aux_copy_codegen_uses_actual_subtile_per_descriptor(mixed: bool) -> None:
    args = list(rank_two_inputs(2, m=256))
    if mixed:
        args[-1] = torch.empty_like(args[-1], dtype=torch.float32)
    with cpu_codegen():
        code = rank_two_multi_aux._bind_isolated(tuple(args)).to_code(
            _config(block_sizes=[128, 128, 64], tcgen05_aux_load_mode="simt")
        )
    calls = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_cute_aux_copy_layout"
    ]
    assert len(calls) == 2
    for node in calls:
        assert ast.unparse(node.args[0]) == "cute.size(tcgen05_epi_tile[0])"
        assert ast.unparse(node.args[1]) == "cute.size(tcgen05_epi_tile[1])"
    assert sorted(ast.literal_eval(node.args[2]) for node in calls) == (
        [16, 32] if mixed else [16, 16]
    )
    assert "CooperativeGroup(cutlass.pipeline.Agent.Thread, cutlass.Int32(32))" in code


def test_aux_copy_layout_not_imported_in_tma_codegen() -> None:
    with cpu_codegen():
        code = rank_two_multi_aux._bind_isolated(rank_two_inputs(2, m=256)).to_code(
            _config(block_sizes=[128, 128, 64], tcgen05_aux_load_mode="tma")
        )
    assert "_cute_aux_copy_layout" not in code
    assert "tcgen05_aux_copy_values" not in code
    assert "PipelineTmaAsync.create" in code


@pytest.mark.parametrize("m", [512, 513])
def test_aux_copy_persistent_fringe_host_admission(m: int) -> None:
    with cpu_codegen():
        code = rank_two_multi_aux._bind_isolated(
            rank_two_inputs(2, m=m, n=8192)
        ).to_code(_config(block_sizes=[128, 128, 64], tcgen05_aux_load_mode="simt"))
    host = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name == "rank_two_multi_aux"
    )
    guards = [
        (index, node)
        for index, node in enumerate(host.body)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "_helion_tcgen05_persistent_total_tiles > 1"
    ]
    if m == 512:
        assert not guards
        return
    assert len(guards) == 1
    guard_index, guard = guards[0]
    launches = [
        index
        for index, node in enumerate(host.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_launcher"
    ]
    assert len(launches) == 1 and guard_index < launches[0]
    assert len(guard.body) == 1 and isinstance(guard.body[0], ast.Raise)
    error = guard.body[0].exc
    assert isinstance(error, ast.Call) and ast.unparse(error.func) == "RuntimeError"
    assert "validated single-root static full tiles" in ast.unparse(error.args[0])
    total = host.body[guard_index - 1]
    assert isinstance(total, ast.Assign)
    assert ast.unparse(total.targets[0]) == "_helion_tcgen05_persistent_total_tiles"
    # Evaluate only the generated integer shape expression, never the launcher.
    assert (
        eval(
            compile(ast.Expression(total.value), "<host-tile-count>", "eval"),
            {"__builtins__": {}, "_BLOCK_SIZE_0": 128, "_BLOCK_SIZE_1": 128},
        )
        == 320
    )


@skipUnlessCuteAvailable("requires the supported CuTe runtime")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("fringe", [False, True])
def test_aux_copy_last_column_multiwave_runtime(
    dtype: torch.dtype, mixed: bool, fringe: bool
) -> None:
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("requires TCgen05 F16/BF16 support")
    m, n = (513 if fringe else 512), 8192
    lhs = torch.zeros((m, 128), dtype=dtype, device=DEVICE)
    rhs = torch.ones((128, n), dtype=dtype, device=DEVICE)
    bias = (torch.arange(m * n, device=DEVICE) % 61).reshape(m, n).to(dtype)
    scale = torch.ones((m, n), dtype=torch.float32 if mixed else dtype, device=DEVICE)
    args = (lhs, rhs, bias, scale)
    before = tuple(value.clone() for value in args)
    bound = rank_two_multi_aux._bind_isolated(args)
    bound.set_config(_config(block_sizes=[128, 128, 64], tcgen05_aux_load_mode="simt"))
    if fringe:
        # This persistent M-tail path is not runtime-admitted. Retain its
        # fail-closed contract without claiming numerical/graph fringe support.
        with pytest.raises(
            RuntimeError,
            match=r"validated single-root static full tiles:.*total_tiles=320,",
        ):
            bound(*args)
        for actual, original in zip(args, before, strict=True):
            assert torch.equal(actual, original)
        return
    first = bound(*args)
    second = bound(*args)
    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(first, second)
    # The dot is exactly zero. Distinct column values catch duplicated SIMD
    # owners without relying on floating-point tolerance or allocation padding.
    assert torch.equal(first, bias)
    assert torch.equal(first[-1, -32:], bias[-1, -32:])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = bound(*args)
    graph.replay()
    assert torch.equal(captured, first)
    for _ in range(3):
        captured.fill_(float("nan"))
        graph.replay()
        assert torch.equal(captured, first)
    for actual, original in zip(args, before, strict=True):
        assert torch.equal(actual, original)


@skipUnlessCuteAvailable("requires the supported CuTe runtime")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("stride", [512, 513])
def test_aux_copy_of_a_column_major_input_matches_torch(
    dtype: torch.dtype, stride: int
) -> None:
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("requires TCgen05 F16/BF16 support")
    m, n = 512, 1024
    lhs = torch.zeros((m, 128), dtype=torch.bfloat16, device=DEVICE)
    rhs = torch.ones((128, n), dtype=torch.bfloat16, device=DEVICE)
    # With 512 elements between two columns the vector load of the wrong
    # elements did not compile. With 513 it returned them.
    values = torch.arange(n * stride, device=DEVICE) % 61
    bias = values.reshape(n, stride)[:, :m].to(dtype).t()
    scale = torch.ones((m, n), dtype=torch.bfloat16, device=DEVICE)
    bound = rank_two_multi_aux._bind_isolated((lhs, rhs, bias, scale))
    bound.set_config(_config(block_sizes=[128, 128, 64], tcgen05_aux_load_mode="simt"))
    assert torch.equal(bound(lhs, rhs, bias, scale), bias)
