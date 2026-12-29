"""Packets for rows stored through an index, without a GPU."""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.passes import pipeline
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_scattered_rows import COPIES
from helion._testing.cute_scattered_rows import JAMMED_ROWS
from helion._testing.cute_scattered_rows import scale_placed_rows
from helion._testing.cute_scattered_rows import scale_rows
from helion._testing.cute_scattered_rows import write_copies
from helion._testing.cute_scattered_rows import write_joined_rows
from helion._testing.cute_scattered_rows import write_kept_rows
from helion._testing.cute_scattered_rows import write_placed_rows
from helion._testing.cute_scattered_rows import write_rows
from helion._testing.cute_scattered_rows import write_scaled_rows
from helion.autotuner.aot_compile import generate_standalone_file
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

PACKET = re.compile(r"^ *_cute_store_u(?:16|32)_vec\(", re.MULTILINE)


def _code(bound: BoundKernel, **fields: object) -> str:
    config = dict(bound.config_spec.default_config().config) | fields
    return bound.to_code(helion.Config.from_dict(config))


def _args(*widths: int, rows: int = 64, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    return (
        *(torch.zeros(rows, width, dtype=dtype) for width in widths),
        torch.zeros(4 * rows, sum(widths), dtype=dtype),
        torch.zeros(rows, dtype=torch.int64),
    )


@pytest.mark.parametrize(
    ("dtype", "width", "hint"),
    [
        (torch.bfloat16, 8, ""),
        (torch.bfloat16, 8, "first"),
        (torch.float32, 4, "streaming"),
        (torch.float32, 2, ""),
    ],
)
def test_the_chunks_of_a_rolled_row_are_stored_in_packets(
    dtype: torch.dtype, width: int, hint: str
) -> None:
    bound = cpu_bind(write_rows, _args(512, dtype=dtype))
    code = _code(
        bound,
        block_sizes=[4],
        num_threads=[4, 16],
        reduction_loops=[256],
        cute_vector_widths=[width, 1],
        load_eviction_policies=["", hint],
    )
    assert f"for reduction_vec_lane_1 in cutlass.range_constexpr({width}):" in code
    assert len(PACKET.findall(code)) == 1
    assert ".toint()" not in code


@pytest.mark.parametrize(
    ("width", "copy", "layout"),
    [
        (512, True, {"num_threads": [4, 16], "reduction_loops": [256]}),
        (512, False, {"num_threads": [4, 16]}),
        # One vector per thread: a packet whether or not the pass sees a row.
        (128, True, {"num_threads": [4, 32], "reduction_loops": [None]}),
    ],
)
def test_a_pointer_that_the_wrapper_moves_is_tested(
    width: int, copy: bool, layout: dict[str, object]
) -> None:
    """The trace cannot tell the residue of a view that the wrapper computes, for
    a row that is copied or zeroed."""
    x, _, index = _args(width, dtype=torch.float32)
    bound = cpu_bind(write_placed_rows, (x, torch.zeros(257 * width), index, copy))
    code = _code(bound, block_sizes=[4], cute_vector_widths=[4, 1], **layout)
    assert len(PACKET.findall(code)) == 1
    assert "out.iterator.toint() % 16 == 0" in code


def test_an_unversioned_bundle_keeps_its_stores(tmp_path: Path) -> None:
    """It launches the code for inputs at any residue, and exports it."""
    bound = cpu_bind(write_rows, _args(512, dtype=torch.float32))
    fields: dict[str, object] = {
        "block_sizes": [4],
        "num_threads": [4, 16],
        "reduction_loops": [256],
        "cute_vector_widths": [4, 1],
    }
    assert PACKET.findall(_code(bound, **fields))
    bound.config_spec.unversioned_aot_owner = True
    assert bound.config_spec.unversioned_aot_code
    code = _code(bound, **fields)
    assert not PACKET.findall(code)
    generate_standalone_file("write_rows", [code], "", tmp_path)


def test_a_row_held_in_several_vectors_is_stored_in_packets() -> None:
    bound = cpu_bind(write_joined_rows, _args(512, 64, dtype=torch.bfloat16))
    code = _code(
        bound,
        block_sizes=[4],
        num_threads=[4, 16, 2],
        reduction_loops=[256],
        cute_vector_widths=[8, 8, 1],
        load_eviction_policies=["", "last", "first"],
    )
    # Two threads hold the 64 elements of the second part, in four vectors each.
    assert "for synthetic_lane_2_chunk in cutlass.range_constexpr(4):" in code
    assert len(PACKET.findall(code)) == 2


def test_the_whole_chunks_of_a_row_with_a_tail_are_stored_in_packets() -> None:
    """A packet across the row's end holds other bytes, so the lanes of such a
    chunk load their elements: the packet store is for the other chunks."""
    x, out, index = _args(512, dtype=torch.float32)
    code = _code(
        cpu_bind(write_rows, (x[:, :510], out, index)),
        block_sizes=[4],
        num_threads=[4, 16],
        reduction_loops=[256],
        cute_vector_widths=[4, 1],
    )
    assert len(PACKET.findall(code)) == 1
    # The packets run in the whole chunks alone, and no part of their guard asks for
    # the other ones.
    assert "_helion_packet_guard_0 = reduction_chunk_full_1 and " in code
    assert "not reduction_chunk_full_1" not in code


class _ExpandedTerms(ast.NodeVisitor):
    """The terms of all guards once the DSL has expanded them: what stands left of an
    ``and`` or ``or`` is there four times."""

    def __init__(self) -> None:
        self.count = 0

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.count += self.terms(node)

    def terms(self, node: ast.expr) -> int:
        if not isinstance(node, ast.BoolOp):
            return 1
        total = self.terms(node.values[0])
        for value in node.values[1:]:
            total = 4 * total + self.terms(value)
        return total


def _expanded_terms(code: str) -> int:
    counter = _ExpandedTerms()
    counter.visit(ast.parse(code))
    return counter.count


@pytest.mark.parametrize("kernel", [scale_rows, scale_placed_rows])
def test_the_guard_of_a_jammed_row_grows_with_its_lanes_only(
    kernel: Callable[..., torch.Tensor],
) -> None:
    """A flat guard of sixteen lanes, the mask of the rows and the test of a moved
    pointer never finished compiling."""
    bound = cpu_bind(kernel, (torch.zeros(60, 500), torch.zeros(60)))
    code = _code(bound, **JAMMED_ROWS)
    assert code.count("mask_0 = ") == 2
    assert len(PACKET.findall(code)) == 4
    assert (".toint() % 16 == 0" in code) is (kernel is scale_placed_rows)
    assert _expanded_terms(code) < 1_000


@pytest.mark.parametrize("kernel", [write_placed_rows, write_kept_rows])
def test_the_guard_of_a_row_with_a_tail_grows_with_its_lanes_only(
    kernel: Callable[..., torch.Tensor],
) -> None:
    """The test of a moved pointer, or a mask that the pass cannot prove a Boolean,
    beside a bound for each of sixteen lanes."""
    x, out, index = _args(500, dtype=torch.float32)
    code = _code(
        cpu_bind(
            kernel,
            (x, torch.zeros(257 * 500), index, True)
            if kernel is write_placed_rows
            else (x, out, index, torch.ones(64, dtype=torch.bool)),
        ),
        block_sizes=[4],
        num_threads=[4, 16],
        reduction_loops=[512],
        cute_vector_widths=[16, 1],
    )
    assert len(PACKET.findall(code)) == 4
    assert ("out.iterator.toint() % 16 == 0" in code) is (kernel is write_placed_rows)
    assert _expanded_terms(code) < 1_000


@pytest.mark.parametrize("computed", [False, True])
@pytest.mark.parametrize(
    ("width", "layout", "packets"),
    [
        (
            512,
            {
                "block_sizes": [4],
                "num_threads": [4, 16],
                "reduction_loops": [256],
                "cute_vector_widths": [4, 1],
            },
            16,
        ),
        # Four rows at once, each with a bound for sixteen elements.
        (500, JAMMED_ROWS, 64),
    ],
    ids=["one_row", "jammed"],
)
def test_the_guard_of_a_row_grows_little_with_its_masks(
    width: int, layout: dict[str, object], packets: int, computed: bool
) -> None:
    """Sixteen masks that no form of the terms shows to be Booleans."""
    x, out, index = _args(width, dtype=torch.float32)
    keep = torch.ones(COPIES + 1, x.size(0), dtype=torch.bool)
    out = out.expand(COPIES, -1, -1).clone()
    bound = cpu_bind(write_copies, (x, out, index, keep, computed))
    code = _code(bound, **layout, cute_masked_packets=False)
    assert len(PACKET.findall(code)) == packets
    assert _expanded_terms(code) < 1_000


def test_a_reduced_row_keeps_its_stores() -> None:
    """Of two parts, the one that a sum reads as well.  Its second loop has the
    number of the other part's block in its name."""
    code = _code(
        cpu_bind(write_scaled_rows, _args(512, 64, dtype=torch.float32)),
        block_sizes=[4],
        num_threads=[4, 16, 2],
        reduction_loops=[256],
        cute_vector_widths=[4, 4, 1],
    )
    assert "for reduction_vec_lane_2 in cutlass.range_constexpr(4):" in code
    (packet,) = PACKET.finditer(code)
    assert packet.start() > code.index("for synthetic_lane_2_chunk in")


@helion.kernel(static_shapes=True)
def _reduce_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0)):
        # Not rewritten into a sum: what fills a partial row is not a sum's zero.
        out[rows] = hl.reduce(torch.add, x[rows, :] * 2, dim=1, other=1.0)
    return out


@helion.kernel(static_shapes=True)
def _scan_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        out[rows, :] = torch.cumsum(x[rows, :], dim=1)
    return out


@helion.kernel(static_shapes=True)
def _multiply_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), x.size(0)], dtype=x.dtype, device=x.device)
    for rows, columns in hl.tile(out.size()):
        out[rows, columns] = x[rows, :] @ x[columns, :].T
    return out


@pytest.mark.parametrize("kernel", [_reduce_rows, _scan_rows, _multiply_rows])
def test_a_combined_row_is_not_a_copied_one(
    kernel: Callable[..., torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lanes of a row that no ``torch`` reduction reduces, but something
    else combines."""
    seen: list[tuple[dict[str, int], frozenset[str]]] = []
    copied_rows = pipeline._copied_rows

    def spy(state: pipeline._DeviceBodyState) -> frozenset[str]:
        lanes = copied_rows(state)
        seen.append((dict(state.fn.cute_state.lanes.full_slice_lanes), lanes))
        return lanes

    monkeypatch.setattr(pipeline, "_copied_rows", spy)
    tiles = 2 if kernel is _multiply_rows else 1
    _code(
        cpu_bind(kernel, (torch.zeros(64, 512),)),
        block_sizes=[4] * tiles,
        num_threads=[4] * tiles + [16],
    )
    (lanes, copied), *_ = seen
    assert lanes and not copied
