"""A host constant fill of a kernel output's unwritten remainder is written by the kernel."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.host_remainder_fills import prove_host_remainder_fills
from helion._testing import DEVICE
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel
# The source tests bind on a CPU; the device tests are marked ``cuda``.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends("cute")]


def _rows_plus_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    out[-1, :] = 0
    return out


def _rows_plus_one_zeros(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    out[-1, :] = 0
    return out


def _rows_plus_one_sevens(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    out[-1, :] = 7
    return out


def _read_through_an_alias(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    alias = out.view_as(out)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    other = alias * 2
    out[-1, :] = 7
    return out, other


def _read_through_a_container(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    aliases = (out.view_as(out),)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    other = aliases[0] * 2
    out[-1, :] = 7
    return out, other


def _view_read_in_the_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    tail = out[-1, :]
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + tail[j]
    out[-1, :] = 7
    return out


def _grid_without_programs(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1) + 1], dtype=x.dtype, device=x.device)
    for _g in hl.grid(0, 1, -1):
        for j in hl.tile(x.size(1)):
            out[j] = x[0, j]
    out[-1] = 7
    return out


def _store_through_an_alias(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    alias = out.view_as(out)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    alias[-1, :] = 5
    out[-1, :] = 7
    return out


def _cols_tail_int(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), x.size(1) + 3], dtype=torch.int32, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j].to(torch.int32)
    out[:, -3:] = 7
    return out


def _three_dim_tail(x: torch.Tensor) -> torch.Tensor:
    b, length, v = x.shape
    out = torch.empty([b, length + 1, v], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([b, length]):
        for k in hl.tile(v):
            out[i, j, k] = x[i, j, k] * 2
    out[:, -1, :] = 1.5
    return out


def _read_between(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    other = out * 2
    out[-1, :] = 0
    return out, other


def _kernel_loads_output(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
        out[i, j] = out[i, j] * 2
    out[-1, :] = 0
    return out


def _inexact_value(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=torch.int32, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j].to(torch.int32)
    out[-1, :] = 2.5
    return out


def _wrong_remainder(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) + 2, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    out[-1, :] = 0
    return out


def _fill_under_true(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    if True:
        out[-1, :] = 0
    return out


def _fill_under_constexpr(
    x: torch.Tensor, fill_tail: hl.constexpr = True
) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    if fill_tail:
        out[-1, :] = 0
    return out


def _fill_in_constexpr_else(
    x: torch.Tensor, skip_tail: hl.constexpr = False
) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    if skip_tail:
        out[-1, :] = 1
    else:
        out[-1, :] = 0
    return out


def _fill_under_runtime_flag(x: torch.Tensor, flag: int) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    if flag:
        out[-1, :] = 0
    return out


def _last_row_loaded_before_its_fill(x: torch.Tensor) -> torch.Tensor:
    tmp = torch.zeros_like(x)
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0) - 1):
        tmp[tile] = x[tile] * 2
    hl.barrier()
    for tile in hl.tile(x.size(0)):
        out[tile] = tmp[tile]
    tmp[-1] = 0
    return out


def _kernel(fn: Callable[..., Any], **settings: Any) -> Kernel:
    return helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
        **settings,
    )


def _code(fn: Callable[..., Any], *args: object) -> tuple[BoundKernel, str]:
    bound = cpu_bind(_kernel(fn, autotune_effort="full"), args)
    return bound, bound.to_code(bound.config_spec.default_config())


def _defs(code: str) -> tuple[ast.FunctionDef, ast.FunctionDef]:
    """``(kernel, host)``: the decorated device function and the host function."""
    module = ast.parse(code)
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    kernel = next(node for node in functions if node.decorator_list)
    host = next(node for node in functions if not node.decorator_list)
    return kernel, host


def _host(code: str) -> str:
    return ast.unparse(_defs(code)[1])


@skipIfRefEager("generates code")
@pytest.mark.parametrize(
    "fn,fill,call",
    [
        (
            _rows_plus_one,
            "out[-1, :] = 0",
            "_cute_remainder_fill(out, dim=0, remainder=1, value=0, is_float=True)",
        ),
        (
            _cols_tail_int,
            "out[:, -3:] = 7",
            "_cute_remainder_fill(out, dim=1, remainder=3, value=7, is_float=False)",
        ),
        (
            _three_dim_tail,
            "out[:, -1, :] = 1.5",
            "_cute_remainder_fill(out, dim=1, remainder=1, value=1.5, is_float=True)",
        ),
    ],
)
def test_fill_moves_into_the_kernel(
    fn: Callable[..., Any], fill: str, call: str
) -> None:
    with mock_cuda_unavailable():
        shape = (2, 16, 64) if fn is _three_dim_tail else (64, 128)
        bound, code = _code(fn, torch.empty(shape))
        assert bound.host_function is not None
        with bound.env:
            proof = prove_host_remainder_fills(
                bound.host_function, bound.env, bound.config_spec.default_config()
            )
        assert [
            (site.name, site.dim, site.remainder, site.value) for site in proof
        ] == [
            (
                "out",
                *[
                    int(part)
                    for part in call.split("dim=")[1]
                    .split(", value")[0]
                    .split(", remainder=")
                ],
                ast.literal_eval(call.split("value=")[1].split(",")[0]),
            )
        ]
        assert fill not in _host(code)
        kernel, _host_def = _defs(code)
        # The device fill is the last statement of the kernel body.
        assert ast.unparse(kernel.body[-1]) == call
        assert ast.unparse(kernel).count("_cute_remainder_fill") == 1


@skipIfRefEager("generates code")
def test_zero_factory_and_remainder_fill_both_leave_the_host() -> None:
    with mock_cuda_unavailable():
        _bound, code = _code(_rows_plus_one_zeros, torch.empty((64, 128)))
        host = _host(code)
        assert "torch.empty(" in host and "torch.zeros(" not in host
        assert "out[-1, :] = 0" not in host
        assert (
            "_cute_remainder_fill(out, dim=0, remainder=1, value=0, is_float=True)"
            in code
        )


@skipIfRefEager("generates code")
@pytest.mark.parametrize(
    "fn,fill,shape",
    [
        (_read_between, "out[-1, :] = 0", (64, 128)),
        (_kernel_loads_output, "out[-1, :] = 0", (64, 128)),
        (_inexact_value, "out[-1, :] = 2.5", (64, 128)),
        (_wrong_remainder, "out[-1, :] = 0", (64, 128)),
        # ``other`` reads the output through a view made ahead of the loop:
        # with the fill in the kernel its last row would be 14, not 0.
        (_read_through_an_alias, "out[-1, :] = 7", (64, 128)),
        (_store_through_an_alias, "out[-1, :] = 7", (64, 128)),
        (_read_through_a_container, "out[-1, :] = 7", (64, 128)),
        # A view of the unwritten row, read by the kernel's own loop.
        (_view_read_in_the_loop, "out[-1, :] = 7", (64, 128)),
        # A grid with an extent of 1 and no program: its step is negative.
        (_grid_without_programs, "out[-1] = 7", (64, 128)),
        # No row of ``x``: the launch has no block, so no thread to store
        # the row of sevens that the output still has.
        (_rows_plus_one_sevens, "out[-1, :] = 7", (0, 128)),
    ],
    ids=[
        "host read between",
        "kernel loads the tensor",
        "inexact value",
        "rows left unwritten",
        "host read through an alias",
        "host store through an alias",
        "host read through a container",
        "view read in the loop",
        "a grid with a negative step",
        "a grid without blocks",
    ],
)
def test_unproven_fills_stay_on_the_host(
    fn: Callable[..., Any], fill: str, shape: tuple[int, int]
) -> None:
    with mock_cuda_unavailable():
        bound, code = _code(fn, torch.empty(shape))
        assert bound.host_function is not None
        with bound.env:
            assert not prove_host_remainder_fills(
                bound.host_function, bound.env, bound.config_spec.default_config()
            )
        assert fill in _host(code)
        assert "_cute_remainder_fill" not in code


@skipIfRefEager("generates code")
def test_a_fill_under_dynamic_shapes_stays_on_the_host() -> None:
    # A binding with dynamic shapes also serves a call without rows, whose
    # launch has no block and so no thread to store the fill.
    kernel = helion.kernel(
        _rows_plus_one_sevens,
        backend="cute",
        static_shapes=False,
        autotune_effort="full",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.empty((64, 128)),))
        code = bound.to_code(bound.config_spec.default_config())
    assert "out[-1, :] = 7" in _host(code)
    assert "_cute_remainder_fill" not in code


@skipIfRefEager("generates code")
@pytest.mark.parametrize(
    "fn,branch",
    [
        (_fill_under_true, "if True:\n        pass\n"),
        (_fill_under_constexpr, "if True:\n        pass\n"),
        (_fill_in_constexpr_else, "if False:\n        out[-1, :] = 1\n"),
    ],
    ids=["if True", "constexpr argument", "constexpr else branch"],
)
def test_fill_under_a_constexpr_branch_moves_into_the_kernel(
    fn: Callable[..., Any], branch: str
) -> None:
    """The proof reads the host body through its constexpr branches, so the
    lowering drops the fill from the generated ``if``'s branch (an emptied
    body keeps a ``pass``; the untaken branch's statements stay)."""
    with mock_cuda_unavailable():
        bound, code = _code(fn, torch.empty((64, 128)))
        assert bound.host_function is not None
        with bound.env:
            proof = prove_host_remainder_fills(
                bound.host_function, bound.env, bound.config_spec.default_config()
            )
        assert [
            (site.name, site.dim, site.remainder, site.value) for site in proof
        ] == [("out", 0, 1, 0)]
        host = _host(code)
        assert "out[-1, :] = 0" not in host
        assert branch in host
        kernel, _host_def = _defs(code)
        assert ast.unparse(kernel.body[-1]) == (
            "_cute_remainder_fill(out, dim=0, remainder=1, value=0, is_float=True)"
        )
        assert code.count("_cute_remainder_fill(") == 1


@skipIfRefEager("generates code")
def test_fill_under_a_runtime_branch_stays_on_the_host() -> None:
    """A branch the specialization key does not fix is not folded: the fill
    under it is not a statement of every call, so it stays where it is."""
    with mock_cuda_unavailable():
        bound, code = _code(_fill_under_runtime_flag, torch.empty((64, 128)), 1)
        assert bound.host_function is not None
        with bound.env:
            assert not prove_host_remainder_fills(
                bound.host_function, bound.env, bound.config_spec.default_config()
            )
        assert "if flag:\n        out[-1, :] = 0\n" in _host(code)
        assert "_cute_remainder_fill" not in code


def _packed_load_through_a_view(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    tail = out[-1, :]
    for i, j in hl.tile([x.size(0), x.size(1)]):
        lanes = hl.load_bfloat16_x16_to_float16(tail, j.index // 16)
        out[i, j] = x[i, j] + lanes[0].to(x.dtype)
    out[-1, :] = 7
    return out


def _sevens_into_an_argument(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    out[-1, :] = 7
    return out


@skipIfRefEager("generates code")
def test_a_fill_of_an_output_that_overlaps_itself_stays_on_the_host() -> None:
    # Row 64 of the output shares its elements with row 0 from column 1 on:
    # a block that stores row 0 late would overwrite the kernel's fill.
    out = torch.empty(8193).as_strided((65, 128), (1, 64))
    with mock_cuda_unavailable():
        _bound, code = _code(_sevens_into_an_argument, torch.empty((64, 128)), out)
    assert "out[-1, :] = 7" in _host(code)
    assert "_cute_remainder_fill" not in code


@skipIfRefEager("generates code")
def test_a_packed_load_through_a_view_keeps_the_fill_on_the_host() -> None:
    with mock_cuda_unavailable():
        _bound, code = _code(
            _packed_load_through_a_view, torch.empty((64, 128), dtype=torch.bfloat16)
        )
    assert "out[-1, :] = 7" in _host(code)
    assert "_cute_remainder_fill" not in code


@skipIfRefEager("generates code")
def test_a_fill_of_a_contiguous_output_argument_moves_into_the_kernel() -> None:
    with mock_cuda_unavailable():
        _bound, code = _code(
            _sevens_into_an_argument, torch.empty((64, 128)), torch.empty((65, 128))
        )
    assert "out[-1, :] = 7" not in _host(code)
    assert "_cute_remainder_fill(out, dim=0, remainder=1, value=7" in code


def _sevens_into_a_picked_view(
    x: torch.Tensor, backing: torch.Tensor, select: bool
) -> torch.Tensor:
    if select:
        out = backing[: 64 * 128].view(64, 128)
    else:
        out = backing.as_strided((64, 128), (127, 1))
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    out[:, -1] = 7
    return out


@skipIfRefEager("generates code")
def test_a_fill_of_an_output_whose_layout_a_host_branch_picks_stays_on_the_host() -> (
    None
):
    # The joined tensor's fake has the first branch's contiguous strides; a
    # call that takes the other branch runs at a row stride of 127, where
    # the fill's column shares its elements with the next row's first.
    with mock_cuda_unavailable():
        _bound, code = _code(
            _sevens_into_a_picked_view,
            torch.empty((64, 127)),
            torch.empty(64 * 128),
            True,
        )
    assert "out[:, -1] = 7" in _host(code)
    assert "_cute_remainder_fill" not in code


def _sevens_into_a_view_of_an_argument_stride(
    x: torch.Tensor, backing: torch.Tensor, ld: int
) -> torch.Tensor:
    out = backing.as_strided((64, 128), (ld, 1))
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = x[i, j] + 1
    out[:, -1] = 7
    return out


@skipIfRefEager("generates code")
def test_a_fill_of_an_output_whose_stride_is_an_argument_stays_on_the_host() -> None:
    # One binding serves every ``ld``: at 127 the fill's column shares its
    # elements with the next row's first.
    with mock_cuda_unavailable():
        _bound, code = _code(
            _sevens_into_a_view_of_an_argument_stride,
            torch.empty((64, 127)),
            torch.empty(64 * 128),
            128,
        )
    assert "out[:, -1] = 7" in _host(code)
    assert "_cute_remainder_fill" not in code


def _sevens_beside_opaque_assembly(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0) + 1, x.size(1)], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([x.size(0), x.size(1)]):
        out[i, j] = hl.inline_asm_elementwise(
            "fence.acq_rel.gpu; mov.b32 $0, $1;",
            "=r,r",
            [x[i, j]],
            dtype=torch.float32,
            is_pure=False,
            pack=1,
        )
    out[-1, :] = 7
    return out


@skipIfRefEager("generates code")
def test_a_fill_beside_opaque_inline_assembly_stays_on_the_host() -> None:
    # Assembly that is not declared pure could hide a store to the row.
    with mock_cuda_unavailable():
        _bound, code = _code(_sevens_beside_opaque_assembly, torch.empty((64, 128)))
    assert "out[-1, :] = 7" in _host(code)
    assert "_cute_remainder_fill" not in code


def _reference(fn: Callable[..., Any], x: torch.Tensor) -> torch.Tensor:
    if fn is _rows_plus_one_sevens:
        tail = torch.full((1, x.size(1)), 7, dtype=x.dtype, device=x.device)
        return torch.cat([x + 1, tail])
    if fn in (
        _rows_plus_one,
        _rows_plus_one_zeros,
        _fill_under_true,
        _fill_under_constexpr,
        _fill_in_constexpr_else,
    ):
        return torch.cat([x + 1, torch.zeros_like(x[:1])])
    if fn is _cols_tail_int:
        tail = torch.full((x.size(0), 3), 7, dtype=torch.int32, device=x.device)
        return torch.cat([x.to(torch.int32), tail], dim=1)
    assert fn is _three_dim_tail
    tail = torch.full_like(x[:, :1], 1.5)
    return torch.cat([x * 2, tail], dim=1)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "fn,shape,dtype",
    [
        (_rows_plus_one, (64, 128), torch.float32),
        (_rows_plus_one, (33, 1000), torch.bfloat16),
        (_rows_plus_one_zeros, (5, 7), torch.float16),
        (_cols_tail_int, (64, 128), torch.float32),
        (_three_dim_tail, (2, 16, 64), torch.float32),
        (_three_dim_tail, (1, 64, 1024), torch.bfloat16),
        (_fill_under_true, (64, 128), torch.float32),
        (_fill_under_constexpr, (33, 1000), torch.bfloat16),
        (_fill_in_constexpr_else, (5, 7), torch.float16),
        # A launch without blocks: the host makes the fill.
        (_rows_plus_one_sevens, (0, 128), torch.float32),
    ],
)
def test_device_fill_matches_the_reference(
    fn: Callable[..., Any], shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    torch.manual_seed(len(shape))
    x = torch.randn(shape, device=DEVICE).to(dtype)
    kernel = _kernel(fn, autotune_effort="none")
    expected = _reference(fn, x)
    for _ in range(2):
        result = kernel(x)
        assert result.dtype == expected.dtype and result.shape == expected.shape
        assert torch.equal(result, expected)


def test_the_fill_helper_computes_its_addresses_in_64_bits() -> None:
    # The region's first element, an element's offset and a thread's index
    # among the grid's threads are sizes of the tensor and of the launch:
    # they need not fit 32 bits where the kernel's indices do.  The helper
    # is DSL code that only a device runs, so its text is read here; the
    # one 32-bit value left is the constant an integer fill stores.
    spec = importlib.util.find_spec("helion._compiler.cute.remainder_fill_runtime")
    assert spec is not None and spec.origin is not None
    source = Path(spec.origin).read_text()
    narrow = [line.strip() for line in source.splitlines() if "cutlass.Int32(" in line]
    assert narrow == ["fill = tensor.element_type(cutlass.Int32(value))"]
    assert "cutlass.Int64(tensor.stride[i])" in source


@skipIfRefEager("generates code")
@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_device_fill_of_a_row_past_32_bit_offsets() -> None:
    # The last row of the output starts at element 2**31: two tensors of
    # 4 GiB, so the slow tier, and only on a device with room for them.
    # ``index_dtype=None``: the kernel picks the 64-bit indices its input
    # needs whatever HELION_INDEX_DTYPE says.
    rows, width = 65536, 32768
    free, _total = torch.cuda.mem_get_info()
    if free < 16 * 2**30:
        pytest.skip("needs 16 GiB of free device memory")
    x = torch.zeros((rows, width), dtype=torch.float16, device=DEVICE)
    x[::4099, ::257] = 2.0
    kernel = _kernel(_rows_plus_one_sevens, autotune_effort="none", index_dtype=None)
    bound = kernel.bind((x,))
    # The fill is the kernel's: the host's statement would pass this test
    # without the helper.
    assert (
        "_cute_remainder_fill(out, dim=0, remainder=1, value=7, is_float=True)"
        in bound.to_code(bound.config_spec.default_config())
    )
    result = kernel(x)
    assert result.shape == (rows + 1, width)
    assert torch.equal(result[-1], torch.full_like(result[-1], 7))
    # In chunks of rows: a comparison of the whole tensors would take
    # several times their size.
    chunk = 4096
    for start in range(0, rows, chunk):
        assert torch.equal(result[start : start + chunk], x[start : start + chunk] + 1)


@contextlib.contextmanager
def _unfilled_allocations_hold_nan() -> Iterator[None]:
    """``torch.empty`` and ``torch.empty_like`` return NaN, which is what an
    element that nothing wrote then reads.  For calls of a kernel that is
    bound already: tracing a wrapper needs the factories themselves."""
    empty, empty_like = torch.empty, torch.empty_like

    def nan_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        return empty(*args, **kwargs).fill_(float("nan"))

    def nan_empty_like(*args: Any, **kwargs: Any) -> torch.Tensor:
        return empty_like(*args, **kwargs).fill_(float("nan"))

    with (
        patch.object(torch, "empty", nan_empty),
        patch.object(torch, "empty_like", nan_empty_like),
    ):
        yield


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_later_phase_reads_zeros_in_the_rows_the_host_fills_afterwards() -> None:
    """The second phase loads the last element of ``tmp`` before the host's
    fill of it runs, so ``tmp`` keeps the zeros it is allocated with.

    The fill stays on the host here (the kernel loads ``tmp`` behind a
    barrier); what the test holds is the zero-fill proof's reading of that
    host fill, on the device, beside this module's other device tests
    (``test_cute_host_zero_fills.py`` is CPU only)."""
    x = torch.randn(33, device=DEVICE)
    kernel = _kernel(_last_row_loaded_before_its_fill, autotune_effort="none")
    expected = torch.cat([x[:-1] * 2, x.new_zeros(1)])
    assert torch.equal(kernel(x), expected)
    with _unfilled_allocations_hold_nan():
        assert torch.equal(kernel(x), expected)
