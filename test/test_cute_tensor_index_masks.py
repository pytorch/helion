from __future__ import annotations

import ast
from dataclasses import dataclass
import itertools
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute.device_state import CuteDeviceFunctionState
from helion._compiler.cute.emitters.memory_access import _cute_combined_mask
from helion._compiler.cute.memory_ops import _cute_stack_tensor_mask_expr
from helion._compiler.cute.state import CuteCodegenState
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_fragment_simulator import simulate_independent_fragment
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl

pytestmark = pytest.mark.cpu_only

jagged_dense_bmm = import_example("jagged_dense_bmm").jagged_dense_bmm

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion._compiler.inductor_lowering import CodegenState


@dataclass
class _MaskStrategy:
    mask: str | None

    def mask_var(self, block_id: int) -> str | None:
        return self.mask


def _predicate(
    *,
    jagged: bool,
    k_mask: str | None = "mask_k",
    extra: bool = False,
    stack: bool = False,
    routing: str = "ordinary",
    gather_k: int | None = None,
) -> str:
    shape_env = ShapeEnv()
    axes = [shape_env.create_unbacked_symint() for _ in range(4)]
    unknown = shape_env.create_unbacked_symint()
    shape = (unknown,) if routing == "unknown" else (axes[0], axes[2])
    with FakeTensorMode(shape_env=shape_env):
        index = torch.empty(
            (axes[2],) if gather_k is not None else shape,
            dtype=torch.int64,
        )

    def block_id(size: object) -> int | None:
        if isinstance(size, torch.SymInt):
            return next(
                (i for i, axis in enumerate(axes) if size.node.expr == axis.node.expr),
                None,
            )
        return None

    # M/N/K can have the same extent with independent symbolic provenance.
    # An unknown shape can have that extent without belonging to any axis.
    sizes = [64, 64, gather_k or 64, 8]

    def extent(size: object) -> object:
        bid = block_id(size)
        if bid is None:
            return 64 if isinstance(size, torch.SymInt) else size
        return sizes[bid]

    def equal_extent(left: object, right: object) -> bool:
        return extent(left) == extent(right)

    env = SimpleNamespace(
        get_block_id=block_id,
        canonical_block_id=lambda bid: bid,
        known_equal=equal_extent,
        block_sizes=[
            SimpleNamespace(block_id=i, size=sizes[i], var=axis)
            for i, axis in enumerate(axes)
        ],
        is_jagged_tile=lambda bid: jagged and bid == 0,
        index_dtype=torch.int32,
        index_type=lambda: "cutlass.Int32",
        backend=SimpleNamespace(dtype_str=lambda dtype: "cutlass.Int32"),
    )
    device_state = CuteDeviceFunctionState()
    if routing == "remap":
        device_state.tcgen05.matmul_operand_block_remap[2] = 1
    elif routing == "override":
        device_state.tcgen05.matmul_operand_index_override[2] = "override"
    state = cast(
        "CodegenState",
        SimpleNamespace(
            fx_node=None,
            ast_args=[None, [ast.Name(id="address", ctx=ast.Load())], None],
            codegen=SimpleNamespace(
                current_grid_state=None,
                active_device_loops={
                    i: [
                        SimpleNamespace(
                            strategy=_MaskStrategy(mask), block_thread_axes={i: i}
                        )
                    ]
                    for i, mask in enumerate(("mask_m", "mask_n", k_mask, "mask_s"))
                },
                backend_state=CuteCodegenState(),
                lift=lambda value, **kwargs: value,
            ),
            device_function=SimpleNamespace(
                tensor_size=lambda tensor, dim: SimpleNamespace(
                    name=str(tensor.size(dim))
                ),
                cute_state=device_state,
            ),
        ),
    )
    tensor = torch.empty(4096 if gather_k is None else 64)
    user_mask = ast.Name(id="user_mask", ctx=ast.Load()) if extra else None
    with patch.object(CompileEnvironment, "current", return_value=env):
        if stack:
            _, result = _cute_stack_tensor_mask_expr(
                state, tensor, torch.empty(8, dtype=torch.int64), [index], user_mask
            )
        else:
            result = _cute_combined_mask(
                state,
                [index],
                user_mask,
                tensor=tensor,
                include_tensor_index_masks=False,
            )
    assert result is not None
    return result


@pytest.mark.parametrize("jagged", [False, True])
@pytest.mark.parametrize("k_mask", [None, "mask_k"])
@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("stack", [False, True])
def test_exact_index_axes_preserve_tail_and_existing_masks(
    jagged: bool, k_mask: str | None, extra: bool, stack: bool
) -> None:
    predicate = _predicate(jagged=jagged, k_mask=k_mask, extra=extra, stack=stack)
    for m, n, k, s, user, in_bounds in itertools.product((False, True), repeat=6):
        values = {
            "mask_m": m,
            "mask_n": n,
            "mask_k": k,
            "mask_s": s,
            "user_mask": user,
            "address": 1 if in_bounds else 4096,
            "cutlass": SimpleNamespace(Int32=int),
        }
        assert bool(eval(predicate, {}, values)) == (
            m
            and (k_mask is None or k)
            and (not extra or user)
            and (not stack or s)
            and (jagged or in_bounds)
        )


@pytest.mark.parametrize("routing", ["remap", "override", "unknown"])
def test_index_axes_follow_provenance_and_active_overrides(routing: str) -> None:
    predicate = _predicate(jagged=False, routing=routing)
    for m, n, k, in_bounds in itertools.product((False, True), repeat=4):
        values = {
            "mask_m": m,
            "mask_n": n,
            "mask_k": k,
            "address": 1 if in_bounds else 4096,
            "cutlass": SimpleNamespace(Int32=int),
        }
        expected = in_bounds
        if routing != "unknown":
            expected = expected and m and (routing != "remap" or n)
        assert bool(eval(predicate, {}, values)) == expected


@pytest.mark.parametrize(
    ("k", "routing", "axis"),
    [
        (64, "ordinary", 2),
        (64, "override", None),
        (128, "ordinary", None),
        (64, "remap", 1),
    ],
)
def test_gather_lane_bound_follows_the_index_tile(
    k: int, routing: str, axis: int | None
) -> None:
    # w[ids[k], n], with w.size(0) == M == N == 64. The address is
    # always bounded by 64, even when K has more lanes than table rows.
    predicate = _predicate(jagged=False, routing=routing, gather_k=k)
    for high, address, valid in itertools.product(range(4), (2, 64), (False, True)):
        lanes = tuple(64 if a == high else 0 for a in range(3))
        values = {
            "mask_n": valid,
            "mask_k": valid,
            "address": address,
            "cutlass": SimpleNamespace(Int32=int),
            "cute": SimpleNamespace(
                arch=SimpleNamespace(thread_idx=lambda lanes=lanes: lanes)
            ),
        }
        expected = address < 64 and high != axis and (valid or routing == "override")
        assert bool(eval(predicate, {}, values)) == expected


def _indexed_weight(
    x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((x.size(0), w.size(1)), dtype=x.dtype, device=x.device)
    for i, j in hl.tile(out.size()):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            which = ids[k]
            rows = torch.where(which < 0, which + w.size(0), which)
            acc = torch.addmm(acc, x[i, k], w[rows, j])
        out[i, j] = acc.to(x.dtype)
    return out


def test_indexed_weight_load_precedes_the_m_loop() -> None:
    with mock_cuda_unavailable():
        kernel = helion.kernel(_indexed_weight, backend="cute", static_shapes=True)
        args = (
            torch.empty(512, 256, dtype=torch.bfloat16),
            torch.empty(512, 384, dtype=torch.bfloat16),
            torch.empty(256, dtype=torch.int64),
        )
        bound = cpu_bind(kernel, args)
        source = bound.to_code(next(iter(bound.config_spec.compiler_seed_configs)))
    # The epilogue of a collective kernel defines indices_0, after the
    # loop over K. The old predicate of the load from w also read
    # indices_0 - tile_offset_0, inside the loop.
    assert source.index("cute.gemm(") < source.index("indices_0 =")
    assert source.index("indices_0") == source.index("indices_0 =")
    load = next(line for line in source.splitlines() if ".load() if " in line)
    assert " < 512 else cutlass.BFloat16(0)" in load


def test_flattened_jagged_load_keeps_its_k_tail_mask() -> None:
    # Fixed CPU capabilities must not fill process-wide hardware caches.
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
        patch("helion._compat._supports_maxnreg", return_value=False),
        patch("helion._compat._supports_tensor_descriptor", return_value=False),
        patch("helion._compat._is_hip", return_value=False),
        patch("helion.language.loops.use_tileir_tunables", return_value=False),
        patch("helion.autotuner.config_spec.num_compute_units", return_value=128),
    ):
        kernel = helion.kernel(
            jagged_dense_bmm.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
        )
        arguments = (
            torch.empty(17, dtype=torch.int64),
            torch.empty((319, 32)),
            torch.empty((16, 32, 32)),
            torch.empty((16, 32)),
        )
        source = cpu_bind(kernel, arguments).to_code(
            helion.Config(
                block_sizes=[1, 32, 32, 64],
                num_threads=[0, 4, 32, 1],
                cute_vector_widths=[1] * 4,
                cute_lane_layouts=["blocked"] * 4,
            )
        )
    loads = [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "jagged_data" for t in node.targets)
    ]
    assert len(loads) == 1 and isinstance(loads[0], ast.IfExp)
    predicate = compile(ast.Expression(loads[0].test), "<jagged load mask>", "eval")
    for row_valid, k_valid in itertools.product((False, True), repeat=2):
        assert bool(eval(predicate, {}, {"mask_1": row_valid, "mask_3": k_valid})) == (
            row_valid and k_valid
        )


CUDA_DEVICE = "cuda"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_load_beside_whole_slice(
    x: torch.Tensor, doubled: torch.Tensor, total: torch.Tensor
) -> None:
    n = x.size(0)
    for tile in hl.tile(1):
        rdim = hl.zeros([tile, 3 * n]).size(1)
        whole = x[:]
        r = hl.arange(rdim)
        part = hl.load(x, [r - n], extra_mask=(r >= n) & (r < 2 * n))
        doubled[:] = whole * 2
        total[()] = part.float().sum(0)


def test_shifted_load_does_not_inherit_the_whole_slice_lane_bound() -> None:
    args = (torch.ones(128), torch.empty(128), torch.empty(()))
    with cpu_render_target():
        code = cpu_bind(_shifted_load_beside_whole_slice, args).to_code()
    # Only threads 128..255 read the shifted part. Bound their addresses,
    # not their lane numbers, to the 128 elements of x.
    (part,) = [
        line for line in code.splitlines() if "part = " in line and ".load()" in line
    ]
    address, predicate = part.split(".load() if ")
    (offset,) = re.findall(r"(cutlass\.Int(?:32|64)\(\w+\)) < 128", predicate)
    assert offset in address
    assert "thread_idx()[0]) < 128" not in predicate


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shifted_load_and_whole_slice_share_threads() -> None:
    x = torch.arange(128, device=CUDA_DEVICE, dtype=torch.float32)
    doubled = torch.full_like(x, torch.nan)
    total = torch.full((), torch.nan, device=CUDA_DEVICE)
    _shifted_load_beside_whole_slice(x, doubled, total)
    torch.testing.assert_close(doubled, x * 2, rtol=0, atol=0)
    torch.testing.assert_close(total, x.sum(), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_gather_beside_sum(
    x: torch.Tensor,
    index: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    total: torch.Tensor,
) -> None:
    for _tile in hl.tile(1):
        s = x[:].float().sum(0)
        k = index[()] % x.size(0)
        out[:] = y[:] + x[k]
        total[()] = s


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scalar_gather_broadcasts_to_lanes_past_the_reduction() -> None:
    x = torch.arange(1, 127, device=CUDA_DEVICE, dtype=torch.float16)[::2]
    index = torch.tensor(66, device=CUDA_DEVICE)
    y = torch.ones(128, device=CUDA_DEVICE, dtype=x.dtype)
    out = torch.full_like(y, torch.nan)
    total = torch.full((), torch.nan, device=CUDA_DEVICE)
    _broadcast_gather_beside_sum(x, index, y, out, total)
    # With `thread_idx()[0] < 63` on x[k], the last lane of each pass
    # sees zero instead of x[3], even though the scalar has no lane axis.
    torch.testing.assert_close(out, y + x[3], rtol=0, atol=0)
    torch.testing.assert_close(total, x.float().sum(), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scalar_jagged_reduction_tail_ignores_backing_storage() -> None:
    torch.manual_seed(20260912)
    batch, rows, k, n, bk = 16, 319, 32, 32, 64
    lengths = torch.tensor([19, 0, 40] + [20] * 13, dtype=torch.int64)
    offsets = torch.zeros(batch + 1, dtype=torch.int64, device=CUDA_DEVICE)
    offsets[1:].copy_(lengths.cumsum(0))
    # Poison only storage outside the contiguous logical view. Keeping the
    # backing allocation alive removes allocator history from this test.
    backing = torch.empty(rows * k + bk, device=CUDA_DEVICE)
    a = backing[: rows * k].view(rows, k)
    a.normal_()
    b = torch.randn((batch, k, n), device=CUDA_DEVICE)
    bias = torch.randn((batch, n), device=CUDA_DEVICE)
    arguments = (offsets, a, b, bias)
    original = tuple(value.clone() for value in arguments)
    assert a.is_contiguous() and a.stride() == (k, 1)
    assert a.data_ptr() == backing.data_ptr()

    left, right = a.double(), b.double()
    pieces = []
    begin = 0
    for group, count in enumerate(lengths.tolist()):
        end = begin + count
        pieces.append((left[begin:end] @ right[group]).float() + bias[group])
        begin = end
    expected = torch.cat(pieces)
    assert torch.isfinite(expected).all()

    kernel = helion.kernel(
        jagged_dense_bmm.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        dot_precision="ieee",
    )
    bound = kernel.bind(arguments)
    config = helion.Config(
        block_sizes=[1, 32, n, bk],
        num_threads=[0, 4, 32, 1],
        cute_vector_widths=[1] * 4,
        cute_lane_layouts=["blocked"] * 4,
    )
    source = bound.to_code(config)
    assert "dot_acc" in source
    assert "cute.gemm(" not in source
    assert "cvt_f32_tf32" not in source
    bound.set_config(config)

    outputs = []
    for padding in (0.0, float("nan"), 0.0):
        backing[rows * k :].fill_(padding)
        output = bound(*arguments)
        outputs.append(output)
        torch.testing.assert_close(output, expected, rtol=2e-4, atol=2e-4)
        for before, after in zip(original, arguments, strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert len({output.data_ptr() for output in outputs}) == len(outputs)
    for output in outputs:
        torch.testing.assert_close(output, expected, rtol=2e-4, atol=2e-4)


@skipIfRefEager("checks compile-time rejection")
@pytest.mark.parametrize("value", [1.75, 1 + 2j, True])
@pytest.mark.parametrize("local", [False, True])
def test_direct_scalar_index_requires_integer_dtype(value: object, local: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, index, out, local: hl.constexpr):
        for col in hl.tile(out.size(0), block_size=1):
            if local:
                p = index
                out[col] = hl.load(x, [p, col])
            else:
                out[col] = hl.load(x, [index, col])

    index = torch.tensor(value)
    with (
        cpu_render_target(),
        pytest.raises(
            helion.exc.InvalidIndexingType, match="must have an integer dtype"
        ),
    ):
        cpu_bind(
            gather, (torch.tensor([[10.0], [20.0]]), index, torch.empty(1), local)
        ).to_code(helion.Config(block_sizes=[]))


@skipIfRefEager("executes generated CuTe")
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
def test_scalar_index_reads_its_buffer_after_an_alias_store(dtype: torch.dtype) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def gather(x, plane, alias, out):
        for col in hl.tile(1, block_size=1):
            p = plane
            before = hl.load(x, [plane, col])
            alias[0] = 1
            out[col] = before + hl.load(x, [p, col])

    x = torch.tensor([[10.0], [20.0]])
    plane = torch.tensor(0, dtype=dtype)
    alias = plane.view(1)
    out = torch.empty(1)
    with cpu_render_target():
        code = cpu_bind(gather, (x, plane, alias, out)).to_code(
            helion.Config(block_sizes=[])
        )
    # The launcher marshals a scalar as a one-element view. NumPy and the
    # writable alias share the same CPU storage in the generated program.
    unsigned = dtype == torch.uint64
    inputs = [0, 1, 2, 2**32, 2**32 + 1]
    inputs.extend([2**63, 2**64 - 1] if unsigned else [-1, -(2**32), -(2**63)])
    for initial in inputs:
        alias.numpy()[0] = initial
        simulate_independent_fragment(
            code,
            {"x": x, "plane": alias.numpy(), "alias": alias},
            {"out": out},
            1,
            int32=np.int32,
            int64=np.int64,
            uint64=np.uint64,
        )
        assert out.item() == 20 + (x[initial, 0].item() if 0 <= initial < 2 else 0)


@skipIfRefEager("executes generated CuTe")
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
def test_direct_scalar_bounds_guard_stores_and_atomics(dtype: torch.dtype) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def update(x, plane):
        for _ in hl.grid(1):
            hl.store(x, [plane], 3.0)
            hl.atomic_add(x, [plane], 4.0)

    x = torch.empty(2)
    plane = torch.tensor(0, dtype=dtype)
    with cpu_render_target():
        code = cpu_bind(update, (x, plane)).to_code(helion.Config(block_sizes=[]))
    scalar = plane.view(1).numpy()
    for index in [
        0,
        1,
        2,
        2**32,
        2**32 + 1,
        2**64 - 1 if dtype == torch.uint64 else -1,
    ]:
        scalar[0] = index
        x.fill_(11.0)
        simulate_independent_fragment(
            code,
            {"plane": scalar},
            {"x": x},
            1,
            int32=np.int32,
            int64=np.int64,
            uint64=np.uint64,
        )
        assert x.tolist() == [7.0 if i == index else 11.0 for i in range(2)]


@skipIfRefEager("executes generated CuTe")
def test_repeated_rank_two_index_has_one_pair_of_output_coordinates() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def diagonal(x, ids, out):
        for row, col in hl.tile(out.shape):
            idx = ids[row, col]
            out[row, col] = x[idx, idx]
        return out

    ids = torch.tensor([[6, 3, 1, 7], [0, 5, 2, 4]])
    x = torch.arange(64.0).reshape(8, 8)
    args = (x, ids, torch.empty(2, 4))
    with cpu_render_target():
        code = cpu_bind(diagonal, args).to_code(helion.Config(block_sizes=[2, 4]))
    result, _ = execute_pointwise_thread_program(code, args)
    torch.testing.assert_close(result, x[ids, ids])

    @helion.kernel(backend="cute", static_shapes=True)
    def split_diagonal(x, ids, out):
        for row in hl.tile(ids.size(0)):
            half = ids.size(1) // 2
            idx, _ = hl.split(ids[row, :].reshape([row, 2, half]).permute(0, 2, 1))
            out[row, :] = x[idx, idx]

    # A split index and a regular result use different lane coordinates for
    # columns. The conflict is on the second axis of the rank-two gather.
    with (
        cpu_render_target(),
        pytest.raises(
            helion.exc.BackendUnsupported,
            match="at position 1 with different lane coordinates",
        ),
    ):
        cpu_bind(
            split_diagonal,
            (x, torch.zeros(8, 16, dtype=torch.int64), torch.empty(8, 8)),
        ).to_code(helion.Config(block_sizes=[8]))


# Kernels that address a tensor they allocate, larger than an 8-bit index
# type covers, at coordinates of 128 and more: by an index tensor's elements
# (a load and a store), by a scalar, by a slice with traced bounds (alone
# and as the rows of a stack, whose columns are a tile's), by a strided
# slice, and by the positions of a sort and of an argmax.  Their argument
# has few enough elements for every index type.
def _load_at_a_computed_column(x: torch.Tensor) -> torch.Tensor:
    table = torch.arange(4 * 512, dtype=torch.int32, device=x.device).reshape(4, 512)
    out = torch.empty((4, 32), dtype=x.dtype, device=x.device)
    for lane, row in hl.tile([32, 4], block_size=[32, 4]):
        out[row, lane] = table[row, lane.index * 16] + 1
    return out


def _store_at_a_computed_column(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((4, 512), dtype=x.dtype, device=x.device)
    for lane, row in hl.tile([32, 4], block_size=[32, 4]):
        out[row, lane.index * 16] = x[0, lane] + row.index[:, None]
    return out


def _load_at_a_scalar_column(x: torch.Tensor, n: int) -> torch.Tensor:
    table = torch.arange(4 * 512, dtype=torch.int32, device=x.device).reshape(4, 512)
    out = torch.empty((4, 32), dtype=x.dtype, device=x.device)
    for lane, row in hl.tile([32, 4], block_size=[32, 4]):
        column = table[row, n]
        out[row, lane] = column[:, None] + x[0, lane][None, :]
    return out


def _store_at_a_traced_slice(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(1024, dtype=x.dtype, device=x.device)
    for tile in hl.tile(64, block_size=1):
        out[tile.begin * 16 : tile.begin * 16 + 16] = 7
    return out


def _store_stacked_rows(x: torch.Tensor) -> torch.Tensor:
    a = torch.ones((8, 256), dtype=torch.int32, device=x.device)
    out = torch.zeros((16, 256), dtype=torch.int32, device=x.device)
    for tile_m, tile_n in hl.tile([8, 256], block_size=[8, 32]):
        v = a[tile_m, tile_n]
        out[tile_m.begin * 2 : tile_m.begin * 2 + tile_m.block_size * 2, tile_n] = (
            torch.stack([v, v + 1], dim=1).reshape(
                tile_m.block_size * 2, tile_n.block_size
            )
        )
    return out


def _store_a_strided_slice(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(1024, dtype=x.dtype, device=x.device)
    for _ in hl.grid(1):
        out[0:1024:2] = 7
    return out


def _sort_positions(x: torch.Tensor) -> torch.Tensor:
    table = torch.arange(4 * 256, dtype=torch.int32, device=x.device).reshape(4, 256)
    out = torch.empty((4, 256), dtype=torch.int64, device=x.device)
    for row in hl.tile(4, block_size=4):
        _, order = torch.sort(table[row, :], dim=-1, descending=True)
        out[row, :] = order
    return out


def _argmax_positions(x: torch.Tensor) -> torch.Tensor:
    table = torch.arange(4 * 256, dtype=torch.float32, device=x.device).reshape(4, 256)
    out = torch.empty(4, dtype=torch.int64, device=x.device)
    for row in hl.tile(4, block_size=4):
        out[row] = torch.argmax(table[row, :], dim=-1)
    return out


_NARROW_CAST = re.compile(r"cutlass\.(Int8|Uint8|Int16|Uint16)\(")
_TABLE = torch.arange(4 * 512, dtype=torch.int32).reshape(4, 512)
_STORED = torch.zeros(4, 512, dtype=torch.int32)
_STORED[:, ::16] = torch.arange(4, dtype=torch.int32)[:, None]
# Rows 2i and 2i + 1 of ``_store_stacked_rows``: ``v`` and ``v + 1``.
_STACKED = torch.tensor([1, 2], dtype=torch.int32).repeat(8)[:, None].expand(16, 256)


@skipIfRefEager("checks generated CuTe")
@pytest.mark.parametrize(
    ("fn", "scalars", "runs"),
    [
        (_load_at_a_computed_column, (), [((), _TABLE[:, ::16] + 1, None)]),
        (_store_at_a_computed_column, (), [((), _STORED, 128)]),
        (
            _load_at_a_scalar_column,
            (300,),
            [
                ((300,), _TABLE[:, 300:301].expand(4, 32), None),
                ((-1,), _TABLE[:, 511:512].expand(4, 32), None),
            ],
        ),
        (
            _store_at_a_traced_slice,
            (),
            [((), torch.full((1024,), 7, dtype=torch.int32), None)],
        ),
        (_store_stacked_rows, (), [((), _STACKED, None)]),
        (_store_a_strided_slice, (), []),
        (_sort_positions, (), []),
        (_argmax_positions, (), []),
    ],
    ids=[
        "index_load",
        "index_store",
        "scalar",
        "slice",
        "stacked_rows",
        "strided_slice",
        "sort",
        "argmax",
    ],
)
def test_narrow_index_type_keeps_32_bit_coordinates(
    fn: Callable[..., torch.Tensor],
    scalars: tuple[int, ...],
    runs: list[tuple[tuple[int, ...], torch.Tensor, int | None]],
) -> None:
    """Under an 8- or 16-bit index type a coordinate is as wide as a tile's
    index (``Backend.tile_index_dtype``, ``Int32`` on CuTe): the code is the
    code under ``torch.int32``, text for text.  Converted to the index type, a
    coordinate of 128 or more wrapped under int8 (256 under uint8) and its
    bound check passed it; a sort's positions and indices wrapped the same
    way, and an argmax over 256 columns took the index type's largest value,
    127 under int8, for "no position".  The int8 programs that the thread
    model runs read and write the right elements."""
    x = torch.zeros(1, 32, dtype=torch.int32)

    def render(dtype: torch.dtype) -> str:
        kernel = helion.kernel(
            fn, backend="cute", static_shapes=True, index_dtype=dtype
        )
        with cpu_render_target():
            return cpu_bind(kernel, (x, *scalars)).to_code(
                helion.Config(block_sizes=[])
            )

    reference = render(torch.int32)
    for dtype in (torch.int8, torch.uint8, torch.int16, torch.uint16):
        code = render(dtype)
        assert not _NARROW_CAST.search(code), dtype
        assert code == reference, dtype
        if dtype is torch.int8:
            for values, expected, writes in runs:
                result, _ = execute_pointwise_thread_program(
                    code, (x, *values), expected_writes=writes
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)


# Positions and bounds that a reduction, a scan and a copy held in the index
# type, which the kernels above do not reach: the serial scan of a cumsum
# over blocks of 256, an argmax over an hl.arange of 200 columns on 256 lanes
# (the bound of the padded range, the select past it and the lane loop's "no
# position"), an argmin over column tiles of 128 (its candidates' "no
# position") and the rows of one element that loaded indices name in a table
# of 300, copied element by element (the slice loop).
def _cumsum_in_blocks(x: torch.Tensor) -> torch.Tensor:
    src = torch.ones(1024, dtype=torch.float32, device=x.device)
    out = torch.empty(1024, dtype=torch.float32, device=x.device)
    for tile in hl.tile(1024):
        out[tile] = hl.cumsum(src[tile], dim=0)
    return out


def _argmax_over_a_padded_range(x: torch.Tensor) -> torch.Tensor:
    table = torch.ones((4, 200), dtype=torch.float32, device=x.device)
    out = torch.empty(4, dtype=torch.int64, device=x.device)
    for i in hl.grid(4):
        row = hl.load(table, [i, hl.arange(200, dtype=torch.int32)])
        out[i] = torch.argmax(row, dim=-1)
    return out


def _argmin_over_column_tiles(x: torch.Tensor) -> torch.Tensor:
    table = torch.arange(8 * 256, dtype=torch.float32, device=x.device).reshape(8, 256)
    out = torch.empty(8, dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(8):
        best = hl.full([tile_m], float("inf"), dtype=torch.float32)
        where = hl.zeros([tile_m], dtype=torch.int64)
        for tile_n in hl.tile(256):
            values = table[tile_m, tile_n]
            low = values.amin(-1)
            where = torch.where(low < best, values.argmin(-1) + tile_n.begin, where)
            best = torch.minimum(best, low)
        out[tile_m] = where
    return out


def _rows_named_by_an_index(index: torch.Tensor) -> torch.Tensor:
    table = torch.arange(300, dtype=torch.int32, device=index.device).reshape(300, 1)
    out = torch.empty([index.size(0), 1], dtype=table.dtype, device=index.device)
    for tile in hl.tile(index.size(0)):
        out[tile, :] = table[index[tile], :]
    return out


@skipIfRefEager("checks generated CuTe")
@pytest.mark.parametrize(
    ("fn", "arg", "config", "expected"),
    [
        (
            _cumsum_in_blocks,
            torch.zeros(1, 32, dtype=torch.int32),
            {"block_sizes": [256], "num_threads": [2]},
            (torch.arange(1024) % 256 + 1).to(torch.float32),
        ),
        (
            _argmax_over_a_padded_range,
            torch.zeros(1, 32, dtype=torch.int32),
            {"block_sizes": []},
            None,
        ),
        (
            _argmin_over_column_tiles,
            torch.zeros(1, 32, dtype=torch.int32),
            {"block_sizes": [1, 128], "num_threads": [1, 32]},
            None,
        ),
        (
            _rows_named_by_an_index,
            torch.zeros(8, dtype=torch.int64),
            {"block_sizes": [8]},
            None,
        ),
    ],
    ids=["cumsum", "padded_range_argmax", "column_tile_argmin", "row_copy"],
)
def test_narrow_index_type_keeps_32_bit_positions(
    fn: Callable[..., torch.Tensor],
    arg: torch.Tensor,
    config: dict[str, list[int]],
    expected: torch.Tensor | None,
) -> None:
    """The positions of a scan, the bounds of a padded range and the "no
    position" values of argmin and argmax are as wide as a tile's index under
    an 8- or 16-bit index type, as the coordinates of the test above are: the
    code is the code under ``torch.int32``, text for text.  Run by the thread
    model, the int8 cumsum gives each position of its blocks of 256 its
    prefix sum; int8 positions from 128 on wrapped below zero and summed no
    element."""

    def render(dtype: torch.dtype) -> str:
        kernel = helion.kernel(
            fn, backend="cute", static_shapes=True, index_dtype=dtype
        )
        with cpu_render_target():
            return cpu_bind(kernel, (arg,)).to_code(helion.Config(**config))

    reference = render(torch.int32)
    for dtype in (torch.int8, torch.uint8, torch.int16, torch.uint16):
        code = render(dtype)
        assert not _NARROW_CAST.search(code), dtype
        assert code == reference, dtype
        if dtype is torch.int8 and expected is not None:
            result, _ = execute_pointwise_thread_program(code, (arg,))
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


# Affine stores whose range has another dtype than the index type: a
# torch.arange (int64) range, an int16 hl.arange copied from one tensor to
# another (the store's and the load's positions), and the int64 rows of a
# stack reshaped into them.
def _store_an_int64_range(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[
            torch.arange(
                tile.begin * 2, tile.begin * 2 + tile.block_size * 2, device=x.device
            )
        ] = 7
    return out


def _copy_an_int16_range(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0) // 2):
        positions = hl.arange(
            tile.begin * 2, tile.begin * 2 + tile.block_size * 2, dtype=torch.int16
        )
        out[positions] = x[positions]
    return out


def _store_int64_rows_of_a_stack(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, n = a.shape
    for tile_m, tile_n in hl.tile([m, n]):
        rows = hl.arange(
            tile_m.begin * 2,
            tile_m.begin * 2 + tile_m.block_size * 2,
            dtype=torch.int64,
        )
        pair = torch.stack([a[tile_m, tile_n.begin], b[tile_m, tile_n.begin]], dim=1)
        out[rows, tile_n.begin] = pair.reshape(1, tile_m.block_size * 2)
    return out


_AFFINE_COORDINATE = re.compile(
    r"cutlass\.(\w+)\((?:cutlass\.Int32\(2\)|2) \* indices_0 "
    r"\+ cutlass\.Int32\(affine_lane\)\)"
)


@skipIfRefEager("checks generated CuTe")
@pytest.mark.parametrize(
    ("fn", "args", "block_sizes", "count"),
    [
        (_store_an_int64_range, (torch.zeros(32), torch.zeros(64)), [8], 1),
        (_copy_an_int16_range, (torch.zeros(64), torch.zeros(64)), [8], 2),
        (
            _store_int64_rows_of_a_stack,
            (torch.randn(4, 4), torch.randn(4, 4), torch.zeros(8, 4)),
            [1, 1],
            1,
        ),
    ],
    ids=["int64_range", "int16_copy", "int64_stack_rows"],
)
def test_affine_store_positions_take_the_coordinate_type(
    fn: Callable[..., torch.Tensor],
    args: tuple[torch.Tensor, ...],
    block_sizes: list[int],
    count: int,
) -> None:
    """The positions of an affine store, and of the load it copies, are
    coordinates of the coordinate type whatever the dtype of their range:
    the index type, or ``Int32`` under an 8- or 16-bit one."""
    for index_dtype, expected in (
        (None, "Int32"),
        (torch.int64, "Int64"),
        (torch.uint32, "Uint32"),
        (torch.int8, "Int32"),
    ):
        settings = {} if index_dtype is None else {"index_dtype": index_dtype}
        kernel = helion.kernel(fn, backend="cute", static_shapes=True, **settings)
        with cpu_render_target():
            code = cpu_bind(kernel, args).to_code(
                helion.Config(block_sizes=block_sizes)
            )
        assert _AFFINE_COORDINATE.findall(code) == [expected] * count, index_dtype


def _range_to_slice(w: torch.Tensor) -> torch.Tensor:
    second = torch.empty_like(w)
    for tile in hl.tile(w.size(0)):
        second[tile, :] = w[tile, hl.arange(2)] * 2
    return second


@pytest.mark.parametrize("static", [False, True])
def test_range_load_uses_the_store_slice_coordinate(static: bool) -> None:
    w = torch.arange(1.0, 7.0).view(3, 2)
    kernel = helion.kernel(_range_to_slice, backend="cute", static_shapes=static)
    with cpu_render_target():
        bound = cpu_bind(kernel, (w,))
        for block in (1, 4):
            code = bound.to_code(helion.Config(block_sizes=[block]))
            for reverse in (False, True):
                result, writes, _ = execute_thread_program(
                    code, (w,), reverse_ctas=reverse
                )
                torch.testing.assert_close(result, w * 2)
                assert len(writes) == w.numel() and all(
                    len(v) == 1 for v in writes.values()
                )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_range_to_symbolic_slice_cuda() -> None:
    w = torch.arange(1.0, 7.0, device=CUDA_DEVICE).view(3, 2)
    kernel = helion.kernel(
        _range_to_slice,
        backend="cute",
        static_shapes=False,
        config=helion.Config(block_sizes=[1]),
    )
    torch.testing.assert_close(kernel(w), w * 2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_at_static_index(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
    out = torch.empty([7], dtype=x.dtype, device=x.device)
    for i in hl.tile(7):
        base = 64 * i.index[:, None]
        if form == "reverse":
            v = x[47 - hl.arange(48).view(1, 48) + base]
            out[i] = (v * 2).mean(-1)
        elif form == "fill":
            out[i] = x[hl.full([i, 6], 2, dtype=torch.int32)].sum(-1)
        elif form == "permuted":
            index = hl.full([6, i], 2, dtype=torch.int32).permute(1, 0)
            out[i] = x[index].sum(-1)
        elif form == "conditional":
            index = hl.full([i, 6], 2, dtype=torch.int32)
            if x[0] > 0:
                index = index + 1
            out[i] = x[index].sum(-1)
        elif form == "expand":
            v = x[base.expand(i.block_size, 48)]
            out[i] = (v * v).sum(-1)
        else:
            out[i] = x[hl.arange(48) + base].sum(-1)
    return out


@pytest.mark.parametrize(
    "form", ["forward", "reverse", "fill", "permuted", "conditional", "expand"]
)
def test_static_index_masks_the_row(form: str) -> None:
    # Reverse would read before x on the first row if any padding lane ran.
    x = torch.arange(1.0, 449.0)
    args = (x, form)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound = cpu_bind(_sum_at_static_index, args)
        code = bound.to_code(bound.config_spec.default_config())
        result = execute_thread_program(code, args).result
        rows = x.view(7, 64)
        expected = {
            "forward": rows[:, :48].sum(-1),
            "reverse": (rows[:, :48] * 2).mean(-1),
            "fill": x[2].expand(7) * 6,
            "permuted": x[2].expand(7) * 6,
            "conditional": x[3].expand(7) * 6,
            "expand": rows[:, 0].square() * 48,
        }[form]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        if form == "expand":
            code = bound.to_code(helion.Config(block_sizes=[1], reduction_loops=[32]))
            assert "for roffset_" in code
            torch.testing.assert_close(
                execute_thread_program(code, args).result, expected
            )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_at_loaded_index(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    out = torch.empty([7], dtype=x.dtype, device=x.device)
    for i in hl.tile(7):
        at = 47 - hl.arange(48) + 64 * i.index[:, None]
        out[i] = x[index[at]].sum(-1)
    return out


def test_row_mask_reaches_the_load_at_a_loaded_index() -> None:
    # The first gather gives zero on padded lanes, but x[0] is nonzero.
    x = torch.arange(1.0, 449.0)
    args = (x, torch.arange(448, dtype=torch.int32))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        code = cpu_bind(_sum_at_loaded_index, args).to_code(
            helion.Config(block_sizes=[4])
        )
    actual = execute_thread_program(code, args).result
    torch.testing.assert_close(actual, x.view(7, 64)[:, :48].sum(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_after_index_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        acc = hl.zeros([rows, 12], dtype=x.dtype)
        for offset in hl.grid(2):
            acc = acc + x[rows, hl.arange(12) + offset]
        out[rows] = acc.sum(-1)
    return out


def test_range_load_is_masked_before_the_reduction_loop() -> None:
    x = torch.arange(1.0, 449.0).view(7, 64)
    with cpu_render_target():
        code = cpu_bind(_sum_after_index_loop, (x,)).to_code(
            helion.Config(block_sizes=[8], num_threads=[8, 16], reduction_loops=[16])
        )
    assert code.index(".load()") < code.index("for roffset_")
    actual = execute_thread_program(code, (x,)).result
    torch.testing.assert_close(actual, (x[:, :12] + x[:, 1:13]).sum(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_columns_first(x: torch.Tensor, flat: torch.Tensor) -> None:
    splits, rows, width = x.shape
    for i in hl.tile(splits):
        for j in hl.tile(rows):
            row = j.index[None, None, :] + rows * i.index[None, :, None]
            at = splits * rows * hl.arange(width).unsqueeze(1).unsqueeze(2) + row
            flat[at] = x[i, j, :].permute(2, 0, 1)


def test_static_index_before_a_partial_tile_of_the_same_extent() -> None:
    x = torch.arange(34 * 3 * 34, dtype=torch.float32).view(34, 3, 34)
    buf = torch.full((64 * 3 * 34 + 2,), -1.0)
    args = x, buf[1 : 1 + x.numel()]
    with cpu_render_target():
        code = cpu_bind(_store_columns_first, args).to_code(
            helion.Config(block_sizes=[4, 1])
        )
    run = execute_thread_program(code, args)
    expected = torch.full_like(buf, -1)
    expected[1 : 1 + x.numel()] = x.permute(2, 0, 1).flatten()
    torch.testing.assert_close(buf, expected)
    assert len(run.stored) == x.numel() and all(
        len(v) == 1 for v in run.stored.values()
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sum_at_static_index_cuda() -> None:
    x = torch.arange(1.0, 449.0, device=CUDA_DEVICE)
    torch.testing.assert_close(
        _sum_at_static_index(x, "forward"), x.view(7, 64)[:, :48].sum(-1)
    )
