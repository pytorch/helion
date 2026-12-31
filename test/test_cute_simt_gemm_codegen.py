"""The code of the exact fp32 SIMT GEMM (``simt_gemm.py``), on the CPU."""

from __future__ import annotations

import ast
import re

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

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


@pytest.mark.parametrize("axis", [0, 1])
def test_epilogue_reads_the_lanes_of_an_axis_of_one_thread(axis: int) -> None:
    # An axis of one thread has no thread axis.  Its lanes cover the whole
    # tile, and each takes its own element of the finished tile.
    bound = cpu_bind(_product, (torch.ones(64, 256), torch.ones(256, 64)))
    threads = [64, 64, 0]
    threads[axis] = 1
    config = helion.Config.from_dict(
        {
            **bound.config_spec.default_config().config,
            "block_sizes": [64, 64, 8],
            "num_threads": threads,
            "cute_simt_mma": True,
        }
    )
    (finished,) = re.findall(r"acc = simt_sC\[(.*), (.*)\]", bound.to_code(config))
    assert f"cutlass.Int32(lane_{axis})" in finished[axis]
    assert "lane" not in finished[1 - axis]


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _shifted_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rows 1 to m and columns -1 to n - 2 of the product of k steps 1 to k."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([1, -1], [m + 1, n - 1]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(1, k + 1):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m.index - 1, tile_n.index + 1] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, dot_precision="ieee")
def _partial_products_from_step_one(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The product of k steps 1 to 64 for each 64 k steps."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n, helion.cdiv(k, 64)), device=a.device, dtype=a.dtype)
    for tile_m, tile_n, outer in hl.tile([m, n, k], block_size=[None, None, 64]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(1, 1 + outer.end - outer.begin):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n, outer.id] = acc
    return out


def _simt_code(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], layout: str = "blocked"
) -> str:
    """The code for tiles of 32 x 32 x 8 over 16 x 16 threads."""
    bound = cpu_bind(kernel, args)
    default = bound.config_spec.default_config().config
    config = {
        **default,
        "block_sizes": [32, 32, 8, *default["block_sizes"][3:]],
        "num_threads": [16, 16, *(0 for _ in default["block_sizes"][2:])],
        "cute_simt_mma": True,
        "cute_simt_mma_layout": layout,
    }
    return bound.to_code(helion.Config.from_dict(config))


def _guards(code: str, operand: str) -> set[str]:
    """The tests that an element of an operand is behind when it is copied."""
    loads = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.IfExp)
        and ast.unparse(node.body).startswith(f"{operand}[_simt_g")
    ]
    # The first k step's tile, and the next one's.
    first, following = (
        {ast.unparse(test) for test in ast.walk(load.test) if type(test) is ast.Compare}
        for load in loads
    )
    assert first == following
    return first


@pytest.mark.parametrize("layout", ["blocked", "strided"])
def test_the_operands_are_read_inside_their_ends(layout: str) -> None:
    args = (torch.ones(64, 64), torch.ones(64, 64))
    # Whole tiles need no test, k steps only that of the loop's end.
    code = _simt_code(_product, args, layout)
    (end,) = _guards(code, "a")
    assert end.startswith("_simt_gk < ") and _guards(code, "b") == {end}
    code = _simt_code(_shifted_product, args, layout)
    rows, columns = _guards(code, "a"), _guards(code, "b")
    assert rows - columns == {"_simt_g < cutlass.Int32(64)"}
    assert columns - rows == {"_simt_g >= cutlass.Int32(0)"}
    both = {"_simt_gk >= cutlass.Int32(0)", "_simt_gk < cutlass.Int32(64)"}
    assert both < rows & columns and len(rows & columns) == 3


def test_a_loop_as_long_as_a_tile_that_begins_elsewhere_is_no_part_of_it() -> None:
    args = (torch.ones(32, 128), torch.ones(128, 32))
    assert "simt_acc" in _simt_code(_product, args)
    assert "simt_acc" not in _simt_code(_partial_products_from_step_one, args)


def test_rows_and_k_steps_are_counted_in_32_bits() -> None:
    kernel = helion.kernel(
        _product.fn,
        backend="cute",
        static_shapes=True,
        dot_precision="ieee",
        index_dtype=torch.int64,
    )
    # (an operand of one row that is read as 2**31 + 1)
    rows = torch.ones(1, 32).expand(2**31 + 1, 32)
    with pytest.raises(exc.BackendUnsupported, match="are counted in 32 bits"):
        _simt_code(kernel, (rows, torch.empty(32, 32)))
