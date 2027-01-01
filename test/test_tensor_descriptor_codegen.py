"""A reduction dim's block size and extent in generated Triton code, rendered on CPU."""

from __future__ import annotations

import ast
import math
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.cute_codegen import load_generated_module
from helion._testing.row_iota_kernels import half_row_fill
from helion._testing.row_iota_kernels import onehot_row_update
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import descriptor_coordinates
from helion._testing.triton_codegen import interpret_triton_kernel
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.triton_codegen import (
    skip_unless_interpreter_stores_through_descriptors,
)
from helion._utils import triton_is_available
from helion.autotuner import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("renders generated Triton code"),
    skipUnlessBackends(["triton"]),
    pytest.mark.skipif(
        not triton_is_available(), reason="Triton is required for source generation"
    ),
]


@pytest.fixture
def sm90_descriptors() -> Iterator[None]:
    """Render for an sm90 target, which offers tensor descriptors, in a
    process that must not initialize CUDA."""
    from triton.backends.compiler import GPUTarget

    with (
        cpu_render_target(capability=(9, 0), num_sm=132),
        patch("helion._compat._supports_tensor_descriptor", return_value=True),
        # The TileIR fork consults this driver even in its CPU interpreter.
        # These kernels explicitly target Triton's CUDA descriptor semantics.
        patch("triton.language.semantic.driver", create=True) as semantic_driver,
    ):
        semantic_driver.active.get_current_target.return_value = GPUTarget(
            "cuda", 90, 32
        )
        yield


@pytest.mark.parametrize(
    ("cols", "reduction_loop", "static_shapes", "block", "count"),
    [
        (200, 64, True, "_REDUCTION_BLOCK_1", 2),
        (256, 64, True, "_REDUCTION_BLOCK_1", 2),
        (256, None, True, "_RDIM_SIZE_1", 2),
        # With dynamic shapes the iota lowers to the size's name; out, whose
        # row stride is the dynamic size, keeps pointer indexing.
        (200, 64, False, "_REDUCTION_BLOCK_1", 1),
    ],
)
def test_descriptor_block_of_a_row_beside_its_iota(
    sm90_descriptors: None,
    cols: int,
    reduction_loop: int | None,
    static_shapes: bool,
    block: str,
    count: int,
) -> None:
    # The iota's arithmetic, carrying the row's block size symbol, lowered
    # to the row's extent, which used to stand for that symbol in the
    # descriptors' block shapes: [_BLOCK_SIZE_0, 200] fails Triton's
    # power-of-two check, [_BLOCK_SIZE_0, 256] a looped reduction's chunk of
    # 64, and [_BLOCK_SIZE_0, cols] (a runtime size) Triton's constexpr block
    # shape.  A row stride of cols + 8 elements keeps x's descriptor aligned.
    x = torch.rand(64, cols + 8, dtype=torch.bfloat16)[:, :cols]
    label = torch.randint(0, cols, (64,))
    kernel = helion.kernel(
        onehot_row_update,
        backend="triton",
        static_shapes=static_shapes,
        autotune_effort="none",
    )
    bound = kernel._bind_isolated((x, label))
    default = bound.config_spec.default_config()
    config = helion.Config(
        **(
            default.config
            | {
                "block_sizes": [16],
                "reduction_loops": [reduction_loop],
                "indexing": ["tensor_descriptor"] * len(default.config["indexing"]),
            }
        )
    )
    code = bound.to_triton_code(config)
    descriptors = [
        line.strip() for line in code.splitlines() if "make_tensor_descriptor" in line
    ]
    assert len(descriptors) == count, descriptors
    for line in descriptors:
        assert line.endswith(f"[_BLOCK_SIZE_0, {block}])"), line


def _first_row(code: str, op: str, descriptor: str) -> str:
    """What the one access through ``descriptor`` computes for its box's first row."""
    ((row, _),) = descriptor_coordinates(code, op, descriptor=descriptor)
    if row.isdigit():
        return row
    name = re.search(r"index_\d+", row)
    assert name is not None, row
    value = re.search(rf"^ *{name[0]} = (.*)$", code, re.MULTILINE)
    assert value is not None, code
    return value[1]


def test_a_long_rolled_loop_starts_its_boxes_in_the_ranges_dtype(
    sm90_descriptors: None,
) -> None:
    # Such a loop counts in int64, where the int32 range of its rows wraps. Without the
    # cast of its offset, row 16 reads row 2**32 of ``part`` instead of row 0, and row
    # 2**32 + 5 reads nothing through a widened range or sum, where it is row 0.
    @helion.kernel(backend="triton", static_shapes=True)
    def add_rows(row, part, wide, sums, total):
        x = row.expand((1 << 32) + 8, -1)
        for col in hl.tile(x.size(1), block_size=4):
            rows = hl.arange(x[:, col].size(0), dtype=torch.int32)
            moved = rows + 2147483640 + 2147483640
            here = (moved >= 0) & (moved < 8)
            y = hl.load(part, [moved, col], extra_mask=here[:, None])
            here = (rows >= 5) & (rows < 13)
            y = y + hl.load(sums, [(rows - 5).to(torch.int64), col], here[:, None])
            rows = rows.to(torch.int64) - 5
            y = y + hl.load(wide, [rows, col], extra_mask=here[:, None])
            total[col] = (y + x[:, col]).sum(0)

    args = (torch.zeros(1, 8), *(torch.zeros(8, 8) for _ in range(3)), torch.empty(8))
    bound = cpu_bind(add_rows, args)
    config = bound.config_spec.default_config().config
    slots = len(config["indexing"])
    config |= {"reduction_loops": [8], "indexing": ["tensor_descriptor"] * slots}
    code = bound.to_code(helion.Config(**config))
    start = "tl.cast(roffset_1, tl.int32)"
    first = _first_row(code, "load", "part_desc")
    assert first == f"{start} + 2147483640 + 2147483640"
    # The range wraps in int32 before it is widened, and the sum does.
    first = _first_row(code, "load", "wide_desc")
    assert first == f"tl.cast({start}, tl.int64) - 5"
    assert _first_row(code, "load", "sums_desc") == f"{start} - 5"


def _config_with_boxes_of(bound: BoundKernel, name: str) -> helion.Config:
    """The default config with a descriptor for ``name`` alone.  (The interpreter of some
    Triton builds has descriptor loads and no stores.)"""
    spec = bound.config_spec
    slots = [
        "tensor_descriptor" if fact.tensor_name == name else "pointer"
        for fact in spec.memory_op_facts
    ]
    return helion.Config(**spec.default_config().config | {"indexing": slots})


def _index_forms() -> dict[str, tuple[Callable[..., torch.Tensor], int, int]]:
    """Indexes by the int32 range ``rows``, and the int32 scalar ``s`` and the int64 one
    ``q`` in them."""
    wrap = 1 << 31
    return {
        # Numbers that are 2**32 + 16 together, which is 16 in the range's dtype.
        "numbers": (lambda rows, s, q: rows + 2147483640 + 2147483640 + 32, 0, 0),
        "an int64 scalar": (lambda rows, s, q: rows + q, 0, 2 * wrap + 8),
        # A sum that is widened: its box follows the loop.
        "widened": (lambda rows, s, q: (rows + s).to(torch.int64) - 5, 21, 0),
        # Beside an int32 offset Triton types 2**32 as int32, and refuses it.
        "far and back": (
            lambda rows, s, q: rows.to(torch.int64) + 4294967296 - q,
            0,
            2 * wrap - 16,
        ),
        # The sum wraps inside of a box, whose first or last rows are in the tensor.
        "the front": (
            lambda rows, s, q: (rows + s).to(torch.int64) - 2147483636,
            wrap - 12,
            0,
        ),
        "the back": (
            lambda rows, s, q: (rows + s).to(torch.int64) + 2147483648,
            wrap - 20,
            0,
        ),
        "the front of numbers": (
            lambda rows, s, q: (rows + 2147483636).to(torch.int64) - 2147483636,
            0,
            0,
        ),
        "the back of numbers": (
            lambda rows, s, q: (rows + 2147483628).to(torch.int64) + 2147483648,
            0,
            0,
        ),
    }


# In a rolled loop a box starts at a run-time offset, without one at a number that the code
# generator computes. With dynamic shapes the sizes that it meets are int32 arguments.
@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize("reduction_loop", [None, 16])
@pytest.mark.parametrize("form", list(_index_forms()))
def test_a_box_has_the_rows_of_its_index(
    sm90_descriptors: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    form: str,
    reduction_loop: int | None,
    static_shapes: bool,
) -> None:
    move, narrow, wide = _index_forms()[form]
    index = move(torch.arange(32, dtype=torch.int32), narrow, wide)

    @helion.kernel(backend="triton", static_shapes=static_shapes)
    def move_rows(
        x,
        part,
        s,
        q,
        last,
        out,
        moved,
        some,
        total,
        move: hl.constexpr,
        stores: hl.constexpr,
    ):
        for col in hl.tile(x.size(1), block_size=4):
            rows = move(hl.arange(x[:, col].size(0), dtype=torch.int32), s[0], q[0])
            here = rows < part.size(0)
            here_or_above = (here & (rows >= 0))[:, None]
            out[:, col] = hl.load(part, [rows, col], extra_mask=here_or_above)
            if stores:
                hl.store(moved, [rows, col], x[:, col], extra_mask=here[:, None])
                here = rows < last[0]
                hl.store(some, [rows, col], x[:, col], extra_mask=here[:, None])
            total[col] = x[:, col].sum(0)

    x = 1 + torch.arange(32 * 8).reshape(32, 8).to(torch.float32)
    part = 1000.0 + torch.arange(64 * 8).reshape(64, 8)
    scalars = (torch.tensor([narrow], dtype=torch.int32), torch.tensor([wide]))
    out, moved, some = torch.empty(32, 8), torch.zeros(64, 8), torch.zeros(64, 8)
    # (A mask on both sides of the tensor gives a store a pointer, and so does a range
    # that is padded to a power of two, as one of a dynamic size can be.)
    stores = static_shapes and "the front" not in form
    outputs = (out, moved, some, torch.empty(8))
    args = (x, part, *scalars, torch.tensor([30]), *outputs, move, stores)
    bound = cpu_bind(move_rows, args)
    config = bound.config_spec.default_config().config
    slots = ["tensor_descriptor"] * len(config["indexing"])
    config |= {"indexing": slots, "reduction_loops": [reduction_loop]}
    code = bound.to_code(helion.Config(**config))
    assert "part_desc.load([" in code
    assert code.count("moved_desc.store([") == code.count("some_desc.store([") == stores
    skip_unless_interpreter_stores_through_descriptors()
    # (Without the interpreter's check for an overflow: int32 sums wrap here.)
    interpret_triton_selection(code, args, tmp_path / "move_rows.py", monkeypatch)

    here = (index >= 0) & (index < 64)
    assert here.any()
    loaded = torch.where(here[:, None], part[index.clamp(0, 63)], 0.0)
    torch.testing.assert_close(out, loaded, rtol=0, atol=0)
    if stores:
        for result, rows in ((moved, here), (some, here & (index < 30))):
            expected = torch.zeros(64, 8).index_put((index[rows],), x[rows])
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "move",
    [
        # Triton has 2**32 + 8 as int64, and an int32 range has 8.
        lambda rows, begin, n, q: rows + begin + n,
        # A tile's offset is int32 in Triton, which refuses 2**32 beside it.
        lambda rows, begin, n, q: rows.to(torch.int64) + begin + 4294967296 - q,
    ],
)
def test_a_box_takes_ints_in_the_dtype_of_its_index(
    sm90_descriptors: None, tmp_path: Path, move: Callable[..., torch.Tensor]
) -> None:
    @helion.kernel(backend="triton", static_shapes=True)
    def load_rows(part, n: int, q, out, move: hl.constexpr):
        for tile, col in hl.tile(out.size(), block_size=[8, 4]):
            rows = hl.arange(tile.block_size, dtype=torch.int32)
            rows = move(rows, tile.begin, n, q[0])
            here = ((rows >= 0) & (rows < part.size(0)))[:, None]
            out[tile, col] = hl.load(part, [rows, col], extra_mask=here)

    part = 1000.0 + torch.arange(64 * 8).reshape(64, 8)
    n, wide, out = (1 << 32) + 8, torch.tensor([(1 << 32) - 8]), torch.empty(64, 8)
    args = (part, n, wide, out, move)
    bound = cpu_bind(load_rows, args)
    code = bound.to_code(_config_with_boxes_of(bound, "part"))
    assert "part_desc.load([" in code
    path = tmp_path / "load_rows.py"
    path.write_text(code)
    load_generated_module(path).load_rows(*args, _launcher=interpret_triton_kernel)
    # Both indexes are 8 rows on.
    expected = torch.cat((part[8:], torch.zeros(8, 8)))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_a_box_starts_at_the_tunable_that_its_index_rounds(
    sm90_descriptors: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dtype: torch.dtype,
) -> None:
    """The index rounds ``e * m`` in fp64, where it is 1.99..; in fp32 it is 2."""

    @helion.kernel(backend="triton", static_shapes=True)
    def load_rows(part, m: int, out, dtype: hl.constexpr):
        e = hl.register_tunable("e", EnumFragment(choices=(1 - 2**-30,)))
        for tile, col in hl.tile(out.size(), block_size=[8, 4]):
            rows = hl.arange(tile.block_size, dtype=torch.int32).to(dtype)
            rows = rows + tile.begin + 8 * math.floor(e * m)
            here = (rows < part.size(0))[:, None]
            out[tile, col] = hl.load(part, [rows, col], extra_mask=here)
        return out

    part = 1000.0 + torch.arange(64 * 8).reshape(64, 8)
    args = (part, 2, torch.empty(64, 8), dtype)
    bound = cpu_bind(load_rows, args)
    code = bound.to_code(_config_with_boxes_of(bound, "part"))
    assert "part_desc.load([" in code
    out = interpret_triton_selection(
        code, args, tmp_path / "load_rows.py", monkeypatch, libdevice=True
    )
    expected = torch.cat((part[8:], torch.zeros(8, 8)))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("move", "start"),
    [
        # A dynamic size is an int32 argument in Triton, which refuses 2**32 beside it.
        (
            lambda rows, size, s, q: rows.to(torch.int64) + size + 4294967296 - q,
            r"0 \+ tl\.cast\(\w+, tl\.int64\) \+ 4294967296 - \w+",
        ),
        # So it does with 2**31 beside an int32 scalar.
        (lambda rows, size, s, q: rows + s - 2147483648, r"0 \+ \w+ - -2147483648"),
        # The int32 sum wraps behind 4 lanes. Triton takes neither 2**32 below the first
        # row nor the 4 lanes behind the last int32 beside such a size.
        (lambda rows, size, s, q: (rows + 2147483644).long() - 2147483644, "0"),
        (lambda rows, size, s, q: (rows + 2147483644).long() + 2, "2147483646"),
    ],
)
def test_a_box_starts_at_a_sum_that_triton_takes(
    sm90_descriptors: None,
    tmp_path: Path,
    move: Callable[..., torch.Tensor],
    start: str,
) -> None:
    @helion.kernel(backend="triton", static_shapes=False)
    def load_rows(part, s, q, out, move: hl.constexpr):
        for tile, col in hl.tile(out.size(), block_size=[8, 4]):
            rows = hl.arange(tile.block_size, dtype=torch.int32)
            rows = move(rows, part.size(0), s[0], q[0])
            here = ((rows >= 0) & (rows < part.size(0)))[:, None]
            out[tile, col] = hl.load(part, [rows, col], extra_mask=here)

    scalars = torch.empty(1, dtype=torch.int32), torch.empty(1, dtype=torch.int64)
    args = (torch.empty(64, 8), *scalars, torch.empty(64, 8), move)
    bound = cpu_bind(load_rows, args)
    config = bound.config_spec.default_config().config
    slots = ["tensor_descriptor"] * len(config["indexing"])
    code = bound.to_code(helion.Config(**config | {"indexing": slots}))
    assert re.fullmatch(start, _first_row(code, "load", "part_desc")), code
    # The interpreter runs one arm of a guarded access. Triton's compile types both.
    if _get_backend() != "tileir" and compiles_for_nvidia((9, 0)):
        compile_ttgir(code, args, tmp_path / "compiled.py", capability=(9, 0))


@pytest.mark.parametrize(
    ("move", "asks"),
    [
        (lambda rows, begin, s, q: (rows + s).to(torch.int64) - q, True),
        # A tile begins at a multiple of its lanes, and so does the wrap.
        (lambda rows, begin, s, q: (rows + begin).to(torch.int64) - q, False),
        # Nothing brings the rows behind the wrap, 2**32 lower, back into the tensor.
        (lambda rows, begin, s, q: (rows + s).to(torch.int64), False),
        # Nothing is added in int32.
        (lambda rows, begin, s, q: rows.to(torch.int64) + s - q, False),
        # The last of the 8 rows is 2**31 - 5.
        (lambda rows, begin, s, q: (rows + 2147483636).to(torch.int64) - q, False),
    ],
)
def test_a_box_asks_for_a_wrap_only_where_one_can_be_inside(
    sm90_descriptors: None, move: Callable[..., torch.Tensor], asks: bool
) -> None:
    @helion.kernel(backend="triton", static_shapes=True)
    def move_rows(part, s, q, out, move: hl.constexpr):
        for tile, col in hl.tile(out.size(), block_size=[8, 4]):
            rows = hl.arange(tile.block_size, dtype=torch.int32)
            rows = move(rows, tile.begin, s[0], q[0])
            here = (rows < part.size(0))[:, None]
            out[tile, col] = hl.load(part, [rows, col], extra_mask=here)

    part, out = torch.empty(64, 8), torch.empty(64, 8)
    scalars = torch.empty(1, dtype=torch.int32), torch.empty(1, dtype=torch.int64)
    bound = cpu_bind(move_rows, (part, *scalars, out, move))
    config = bound.config_spec.default_config().config
    slots = ["tensor_descriptor"] * len(config["indexing"])
    code = bound.to_code(helion.Config(**config | {"indexing": slots}))
    assert "part_desc.load([" in code
    assert ("2147483648 - " in code) is asks
    # (Where the compiler knows the number of rows ahead of it: ``12 >= _BLOCK_SIZE_0``.)
    assert not re.search(r"(?<!\w)\d+ >= ", code), code


@pytest.mark.parametrize("start", [0, -16])
def test_a_range_over_a_rolled_reduction_dim_starts_at_its_chunk(
    sm90_descriptors: None, tmp_path: Path, start: int
) -> None:
    # Each iteration of the rolled loop reads its own rows of ``part`` and stores its own
    # rows of ``out``. Without the loop's offset in the origins of the two descriptors,
    # each one reads and stores the first rows again.
    @helion.kernel(backend="triton", static_shapes=True)
    def add_rows(x, part, out, total, start: hl.constexpr):
        for col in hl.tile(x.size(1), block_size=4):
            rows = hl.arange(x[:, col].size(0))
            moved = rows + start
            y = hl.load(part, [moved, col], extra_mask=(moved >= 0)[:, None])
            y = y + x[:, col]
            hl.store(out, [rows, col], y)
            total[col] = y.sum(0)

    x = torch.arange(48 * 8).reshape(48, 8).to(torch.float32)
    part = 1000.0 + torch.arange(48 * 8).reshape(48, 8)
    padded = torch.cat((torch.zeros(-start, 8), part))[:48]
    out, total = torch.empty_like(x), torch.empty(8)
    args = (x, part, out, total, start)
    bound = cpu_bind(add_rows, args)
    config = bound.config_spec.default_config().config | {"reduction_loops": [8]}
    slots = len(config["indexing"])
    code = bound.to_code(
        helion.Config(**config | {"indexing": ["tensor_descriptor"] * slots})
    )
    assert "for roffset_1 in" in code
    assert "part_desc.load([" in code
    assert _first_row(code, "store", "out_desc") == "tl.cast(roffset_1, tl.int32)"
    skip_unless_interpreter_stores_through_descriptors()
    path = tmp_path / "add_rows.py"
    path.write_text(code)
    load_generated_module(path).add_rows(*args, _launcher=interpret_triton_kernel)
    torch.testing.assert_close(out, x + padded, rtol=0, atol=0)
    torch.testing.assert_close(total, (x + padded).sum(0), rtol=0, atol=0)


@pytest.mark.parametrize("reduction_loop", [None, 64])
@pytest.mark.parametrize("static_shapes", [True, False])
def test_nested_loop_reads_a_scalar_of_the_rows_extent(
    static_shapes: bool, reduction_loop: int | None
) -> None:
    # The interpreter's skip stays limited to values that are exactly the
    # block size symbol: n = row.size(1) // 2 still reaches the nested loop
    # as a capture of the extent's half, the constant 100 with static shapes
    # and, with dynamic ones, the outer floordiv its record names.
    x = torch.rand(64, 200)
    kernel = helion.kernel(
        half_row_fill,
        backend="triton",
        static_shapes=static_shapes,
        autotune_effort="none",
    )
    bound = kernel._bind_isolated((x,))
    config = helion.Config(
        **(
            bound.config_spec.default_config().config
            | {"block_sizes": [16], "reduction_loops": [reduction_loop]}
        )
    )
    code = bound.to_triton_code(config)
    assert not re.search(r"(_RDIM_SIZE_1|_REDUCTION_BLOCK_1)( // |, )2\b", code), code
    if static_shapes:
        assert "tl.range(0, tl.cast(100, tl.int32))" in code, code
    else:
        assert "tl.cast(floordiv, tl.float32)" in code, code


@pytest.mark.parametrize(
    "indices", ["first", "first_copy", "last", "reused", "shifted", "paired"]
)
def test_scalar_and_vector_indices_share_a_broadcast_axis(
    sm90_descriptors: None, tmp_path: Path, indices: str
) -> None:
    @helion.kernel(backend="triton", static_shapes=True)
    def gather(x, plane, rows, out, indices: hl.constexpr):
        for row in hl.tile(rows.size(0), block_size=4):
            if indices == "first":
                out[row, :] = hl.load(x, [plane, rows[row], slice(None)])
            elif indices == "first_copy":
                p = plane
                q = p
                out[row, :] = hl.load(x, [q, rows[row], slice(None)])
            elif indices == "last":
                out[row, :] = x[rows[row], plane[()], :]
            elif indices == "paired":
                out[row, :] = x[plane[()], row.index + 1, rows[row], :]
            elif indices == "reused":
                s = plane[()]
                out[row, :] = x[s, s, rows[row], :]
            else:
                out[row, :] = x[plane[()], row.index + 1, :]

    rows = torch.tensor([3, 1, 4, 0, 2])
    plane = torch.tensor(2)
    if indices == "paired":
        x = torch.arange(3 * 8 * 8 * 8).reshape(3, 8, 8, 8)
        expected = x[plane, torch.arange(rows.numel()) + 1, rows]
    elif indices == "reused":
        x = torch.arange(3 * 5 * 8 * 8).reshape(3, 5, 8, 8)
        expected = x[plane, plane, rows]
    else:
        x = torch.arange(5 * 8 * 8).reshape(5, 8, 8)
        if indices == "shifted":
            expected = x[plane, 1 : 1 + rows.numel()]
        else:
            expected = x[plane, rows] if indices.startswith("first") else x[rows, plane]
    out = torch.empty_like(expected)
    args = (x, plane, rows, out, indices)
    code = cpu_bind(gather, args).to_code(
        helion.Config(block_sizes=[], indexing="tensor_descriptor")
    )
    skip_unless_interpreter_stores_through_descriptors()
    path = tmp_path / "gather.py"
    path.write_text(code)
    load_generated_module(path).gather(*args, _launcher=interpret_triton_kernel)
    torch.testing.assert_close(out, expected)


def test_correlated_shifted_indices_do_not_form_a_descriptor(
    sm90_descriptors: None, tmp_path: Path
) -> None:
    @helion.kernel(backend="triton", static_shapes=True)
    def diagonal(x, plane, out):
        for row in hl.tile(out.size(0), block_size=4):
            s = plane[()]
            out[row, :] = x[s, row.index + 1, row.index + 2, :]

    x = torch.arange(3 * 32 * 32 * 8).reshape(3, 32, 32, 8)
    plane = torch.tensor(2)
    out = torch.empty(8, 8, dtype=x.dtype)
    args = (x, plane, out)
    with (
        cuda_metadata_trace(),
        patch("helion._compat._supports_host_tensor_descriptor", return_value=True),
    ):
        source = cpu_bind(diagonal, args, capability=(9, 0)).to_code(
            helion.Config(
                block_sizes=[],
                indexing="tensor_descriptor",
                host_tensor_descriptors=True,
            )
        )
    assert "tl.load(x +" in source
    assert "_helion_tensor_descriptor(out," in source
    skip_unless_interpreter_stores_through_descriptors()
    path = tmp_path / "diagonal.py"
    path.write_text(source)
    load_generated_module(path).diagonal(*args, _launcher=interpret_triton_kernel)
    rows = torch.arange(out.size(0))
    torch.testing.assert_close(out, x[plane, rows + 1, rows + 2])


def test_batched_descriptor_loop_keeps_matched_axes_unconditional(
    sm90_descriptors: None,
) -> None:
    @helion.kernel(backend="triton", static_shapes=True)
    def matmul(x, y, out):
        for batch in hl.grid(x.size(0)):
            for row in hl.tile(x.size(1), block_size=16):
                acc = hl.zeros((row, 16), dtype=torch.float32)
                for k in hl.tile(x.size(2), block_size=16):
                    acc = torch.addmm(acc, x[batch, row, k], y[batch, k, :])
                out[batch, row, :] = acc

    args = (
        torch.empty((4, 32, 64), dtype=torch.float16),
        torch.empty((4, 64, 16), dtype=torch.float16),
        torch.empty((4, 32, 16)),
    )
    src = cpu_bind(matmul, args).to_code(
        helion.Config(indexing="tensor_descriptor", block_sizes=[], num_stages=3)
    )
    kernel = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    assert not any(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(kernel))
    assert src.count("_desc.load(") == 2 and src.count("_desc.store(") == 1


def test_routed_row_descriptor_load_is_branch_free() -> None:
    """A plain load of a routed row (a loaded expert id) inside a K loop takes
    the whole-box rule: one descriptor load whose origin a ``tl.where`` moves
    past the tensor for a dead box, with no native/live branches around it."""

    @helion.kernel(backend="triton", static_shapes=True)
    def routed(w, ids, out):
        for t in hl.grid(ids.size(0)):
            e = ids[t]
            acc = hl.zeros([w.size(2)], dtype=torch.float32)
            for k in hl.tile(w.size(1), block_size=16):
                acc = acc + w[e, k, :].to(torch.float32).sum(0)
            out[t, :] = acc

    args = (
        torch.empty(8, 64, 32, dtype=torch.bfloat16),
        torch.zeros(4, dtype=torch.int32),
        torch.empty(4, 32),
    )
    with (
        cuda_metadata_trace(),
        patch("helion._compat._supports_host_tensor_descriptor", return_value=True),
    ):
        src = cpu_bind(routed, args, capability=(9, 0)).to_code(
            helion.Config(
                indexing="tensor_descriptor",
                block_sizes=[],
                host_tensor_descriptors=True,
            )
        )
    kernel = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    assert not any(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(kernel))
    assert src.count("w_desc.load(") == 1
    assert re.search(r"w_desc\.load\(\[tl\.cast\(tl\.where\(", src)


@pytest.mark.parametrize(
    ("dtype", "minimum"), [(torch.float16, True), (torch.bfloat16, False)]
)
def test_shifted_half_atomic_keeps_the_native_descriptor_branch(
    sm90_descriptors: None, dtype: torch.dtype, minimum: bool
) -> None:
    @helion.kernel(backend="triton", static_shapes=False)
    def extrema(x, out, shift, minimum: hl.constexpr):
        for row, col in hl.tile([0, 32], x.size()):
            if minimum:
                hl.atomic_min(out, [row, col.index + shift], x[row, col], sem="relaxed")
            else:
                hl.atomic_max(out, [row, col.index + shift], x[row, col], sem="relaxed")

    x = torch.empty((8, 64), dtype=dtype)
    out = torch.empty_like(x)
    code = cpu_bind(extrema, (x, out, -8, minimum)).to_code(
        helion.Config(
            block_sizes=[8, 32], indexing="pointer", atomic_indexing="tensor_descriptor"
        )
    )
    op = "atomic_min" if minimum else "atomic_max"
    branches = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If)
        and any(
            isinstance(stmt, ast.Expr)
            and ast.unparse(stmt.value).startswith(f"out_desc.{op}(")
            for stmt in node.body
        )
    ]
    assert len(branches) == 1, code
    (branch,) = branches
    assert ">= 0" in ast.unparse(branch.test)
    assert "% 8 == 0" in ast.unparse(branch.test)
    assert "requires a 16-byte-aligned descriptor address" in ast.unparse(
        branch.orelse[0]
    )
    assert f"tl.{op}(" not in code


def test_half_atomic_takes_a_box_only_for_the_rows_of_its_index(
    sm90_descriptors: None,
) -> None:
    """Triton has no half-precision maximum by pointer.  So it is an error on the device if
    a row of the index is in the tensor and the box has other rows there, and only then."""

    @helion.kernel(backend="triton", static_shapes=True)
    def extrema(x, out, start, shift):
        for col in hl.tile(x.size(1)):
            rows = (hl.arange(16, dtype=torch.int32) + start[0]).to(torch.int64)
            hl.atomic_max(out, [rows + shift[0], col], x[:, col], sem="relaxed")

    x, out = (torch.empty((rows, 32), dtype=torch.float16) for rows in (16, 24))
    args = (x, out, torch.empty(1).int(), torch.empty(1).long())
    code = cpu_bind(extrema, args).to_code(
        helion.Config(
            block_sizes=[32], indexing="pointer", atomic_indexing="tensor_descriptor"
        )
    )
    (live,) = (
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If) and isinstance(node.body[0], ast.If)
    )
    native = live.body[0]
    assert ast.unparse(native.body[0]).startswith("out_desc.atomic_max(")
    assert "nonnegative coordinates without a gap" in ast.unparse(native.orelse[0])
    starts = "\n".join(re.findall(r"^ *(index_\d+ = .*)$", code, re.MULTILINE))
    tl = SimpleNamespace(cast=lambda value, dtype: value, int32=None, int64=None)
    # The row of the first lane: around the tensor, 2**32 above it, and where the row of a
    # lane behind the wrap is close to the least int64.
    least = -(2**63)
    places = (0, 2**32, least + 2**32)
    first = torch.tensor([place + row for place in places for row in range(-40, 40)])
    lanes = torch.arange(16, dtype=torch.int32)
    for start in (-3, 8, 2**31 - 17, 2**31 - 16, 2**31 - 15, 2**31 - 5, 2**31 - 1):
        shift = first - start
        index = (lanes + start).to(torch.int64) + shift[:, None]
        box = first[:, None] + lanes
        inside, covered = ((rows >= 0) & (rows < 24) for rows in (index, box))
        values = {"tl": tl, "load": torch.tensor(start), "load_1": shift}
        exec(starts, values)
        is_live, is_native = (eval(ast.unparse(n.test), values) for n in (live, native))
        assert torch.equal(is_live, inside.any(-1)), start
        same = (inside == covered) & (~inside | (index == box))
        right = (first >= 0) & same.all(-1)
        assert torch.equal(is_native[is_live], right[is_live]), start


def test_guarded_descriptor_takes_its_pointer_arm_in_a_warp_specialized_loop(
    tmp_path: Path,
) -> None:
    """A guarded descriptor access is nested branches of a TMA arm and a
    pointer arm, which Triton's sm100 PartitionLoops pass does not take in a
    warp-specialized loop. There the access is the pointer arm alone, under
    the descriptor's bounds: rows past the tensor read zero and are not
    written. A whole-box access keeps its descriptor."""

    @helion.kernel(backend="triton", static_shapes=True)
    def shifted(x, y, offsets, out, acc):
        for row_tile in hl.tile(x.size(0), block_size=16):
            row_idx = offsets[0] + row_tile.begin + hl.arange(16)
            for col_tile in hl.tile(x.size(1), block_size=16):
                val = x[row_idx, col_tile] + y[row_tile, col_tile]
                out[row_idx, col_tile] = val
                hl.atomic_add(acc, [row_idx, col_tile], val, sem="relaxed")

    # Each 32-row tensor is the head of a longer buffer, whose tail an access
    # past row 31 would reach.
    buffers = {
        name: torch.full((40, 32), fill)
        for name, fill in (("x", 1000.0), ("out", -7.0), ("acc", 0.0))
    }
    x, out, acc = (buffers[name][:32] for name in ("x", "out", "acc"))
    x.copy_(torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32))
    y = torch.ones(32, 32)
    offsets = torch.tensor([3], dtype=torch.int32)
    args = (x, y, offsets, out, acc)

    with (
        cpu_render_target(capability=(10, 0)),
        patch("helion._compat._supports_tensor_descriptor", return_value=True),
        patch("helion.language.loops._supports_warp_specialize", return_value=True),
    ):
        bound = cpu_bind(shifted, args)
        specialized, plain = (
            bound.to_code(
                helion.Config(
                    indexing="tensor_descriptor",
                    atomic_indexing="tensor_descriptor",
                    range_warp_specializes=[None, specialize],
                )
            )
            for specialize in (True, False)
        )

    assert "warp_specialize=True" in specialized
    assert "y_desc.load(" in specialized
    for name in ("x", "out", "acc"):
        assert f"{name}_desc" not in specialized, name
    kernel = next(
        node
        for node in ast.parse(specialized).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    assert not any(isinstance(node, (ast.If, ast.IfExp)) for node in ast.walk(kernel))
    # Rows 3 + 16 + 13.. of the second row tile lie past the tensors' 32 rows.
    in_bounds = "tl.arange(0, 16)[:, None] < 32)"
    for access in ("tl.load(x + ", "tl.store(out + ", "tl.atomic_add(acc + "):
        (line,) = (text for text in specialized.splitlines() if access in text)
        assert in_bounds in line, line
        assert "tl.int64) * 32" in line, line
    for access in (
        "x_desc.load(",
        "y_desc.load(",
        "out_desc.store(",
        "acc_desc.atomic_add(",
    ):
        assert access in plain, access

    path = tmp_path / "shifted.py"
    path.write_text(specialized)
    load_generated_module(path).shifted(*args, _launcher=interpret_triton_kernel)
    expected = torch.full((32, 32), -7.0)
    expected[3:] = x[3:] + 1.0
    torch.testing.assert_close(out, expected)
    summed = torch.zeros(32, 32)
    summed[3:] = x[3:] + 1.0
    torch.testing.assert_close(acc, summed)
    for name, fill in (("x", 1000.0), ("out", -7.0), ("acc", 0.0)):
        assert torch.equal(buffers[name][32:], torch.full((8, 32), fill)), name


def test_half_atomic_extrema_through_a_tiles_own_lanes(sm90_descriptors: None) -> None:
    """``tile.begin + hl.arange(tile.block_size)`` has the tile's lanes, those
    of a partial last tile masked. Along a dim that the loop ends with they
    lie past the tensor, where a descriptor's bounds drop them: the atomic
    keeps its box, which a half-precision maximum needs (Triton has it
    through TMA only). Where the loop ends short of the dim the box would
    write rows of the tensor, and the kernel is refused by name."""

    @helion.kernel(backend="triton", static_shapes=True)
    def extrema(x, out):
        for m, n in hl.tile([20, 16], block_size=[16, 16]):
            rows = m.begin + hl.arange(m.block_size)
            hl.atomic_max(out, [rows, n], x[m, n], sem="relaxed")

    x = torch.empty((32, 16), dtype=torch.float16)
    # The loop's 20 rows are all of ``ended`` and the first of ``longer``.
    ended = torch.empty((20, 16), dtype=torch.float16)
    longer = torch.empty((32, 16), dtype=torch.float16)
    config = helion.Config(indexing="pointer", atomic_indexing="tensor_descriptor")
    code = cpu_bind(extrema, (x, ended)).to_code(config)
    assert "out_desc.atomic_max(" in code, code
    assert "tl.atomic_max(" not in code, code
    with pytest.raises(helion.exc.BackendUnsupported, match="takes every lane"):
        cpu_bind(extrema, (x, longer)).to_code(config)


@pytest.mark.parametrize("operation", ["load", "store", "atomic_add"])
@pytest.mark.parametrize("index_dtype", [None, torch.int32])
def test_descriptor_fallback_widens_before_multiplying_a_large_stride(
    sm90_descriptors: None, operation: str, index_dtype: torch.dtype | None
) -> None:
    @helion.kernel(backend="triton", static_shapes=True, index_dtype=index_dtype)
    def shift_box(x, out, shift, op: hl.constexpr):
        for row, col in hl.tile([0, 32], x.size()):
            if op == "load":
                out[row, col] = x[row, col.index + shift]
            elif op == "store":
                out[row, col.index + shift] = x[row, col]
            else:
                hl.atomic_add(out, [row, col.index + shift], x[row, col], sem="relaxed")

    # Rows fit descriptor coordinates. Row 7's element offset does not fit
    # Int32. Meta tensors exercise the stride without allocating 14 GiB.
    meta = torch.device("meta")
    wide = torch.empty_strided((8, 64), (2**29, 1), device=meta)
    dense = torch.empty((8, 64), device=meta)
    pair = (wide, dense) if operation == "load" else (dense, wide)
    bound = cpu_bind(shift_box, (*pair, -8, operation))
    config = helion.Config(block_sizes=[8, 32], indexing="pointer")
    if index_dtype is None:
        assert bound.env.index_dtype == torch.int64
        assert ".to(tl.int64)" in bound.to_code(config)
    else:
        with pytest.raises(helion.exc.IndexOffsetOutOfRangeForInt32):
            bound.to_code(config)
    if operation == "atomic_add":
        config = helion.Config(
            block_sizes=[8, 32], indexing="pointer", atomic_indexing="tensor_descriptor"
        )
    else:
        indexing = ["tensor_descriptor", "pointer"]
        if operation == "store":
            indexing.reverse()
        config = helion.Config(block_sizes=[8, 32], indexing=indexing)
    source = bound.to_code(config)
    # An old device-descriptor config keeps the native branch, including
    # when only the fallback pointer needs 64 bits.
    assert "make_tensor_descriptor(" in source
    assert f"_desc.{operation}([tl.cast(offset_0, tl.int32)" in source
    assert "tl.cast(indices_0[:, None], tl.int64) * 536870912" in source


def test_device_descriptor_uses_coordinate_width(sm90_descriptors: None) -> None:
    @helion.kernel(backend="triton", static_shapes=True, index_dtype=None)
    def copy_box(x, out):
        for i, j in hl.tile(x.size()):
            out[i, j] = x[i, j]

    meta = torch.device("meta")
    config = helion.Config(block_sizes=[8, 32], indexing="tensor_descriptor")
    # Both need Int64 offsets. Only the second has an extent outside Int32.
    for shape, descriptor in [((2**20, 2048), True), ((2**31, 64), False)]:
        args = (torch.empty(shape, device=meta), torch.empty(shape, device=meta))
        bound = cpu_bind(copy_box, args)
        assert bound.env.index_dtype == torch.int64
        source = bound.to_code(config)
        assert ("_desc.load(" in source) == descriptor
        assert ("_desc.store(" in source) == descriptor


def test_device_descriptor_needs_guarded_extents(
    sm90_descriptors: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ENABLE_TILE", "1")
    config = helion.Config(block_sizes=[8, 32], indexing="tensor_descriptor")

    @helion.kernel(
        backend="tileir", config=config, static_shapes=False, index_dtype=None
    )
    def copy_box(x, out):
        for i, j in hl.tile(x.size()):
            out[i, j] = x[i, j]

    # Both calls need wide offsets and have the same layout. A device
    # descriptor chosen on the first may be reused past the Int32 row limit.
    meta = torch.device("meta")
    x = torch.empty((2**20, 2048), device=meta)
    first = copy_box.bind((x, torch.empty_like(x)))
    source = first.to_code(config)
    y = torch.empty((2**31, 64), device=meta)
    second = copy_box.bind((y, torch.empty_like(y)))
    assert second is not first or "make_tensor_descriptor(" not in source


def _copy_columns(
    x: torch.Tensor, out: torch.Tensor, start: hl.constexpr, stop: hl.constexpr
) -> None:
    for row in hl.tile(x.size(0)):
        out[row, start:stop] = x[row, start:stop] * 2


def _sum_columns(
    x: torch.Tensor, out: torch.Tensor, start: hl.constexpr, stop: hl.constexpr
) -> None:
    for row in hl.tile(x.size(0)):
        out[row, 0] = x[row, start:stop].sum(-1)


def _largest_of_columns(
    x: torch.Tensor, out: torch.Tensor, start: hl.constexpr, stop: hl.constexpr
) -> None:
    for row in hl.tile(x.size(0)):
        out[row, 0] = x[row, start:stop].amax(-1)


def _add_to_columns(
    x: torch.Tensor, out: torch.Tensor, start: hl.constexpr, stop: hl.constexpr
) -> None:
    for row in hl.tile(x.size(0)):
        hl.atomic_add(out, [row, slice(start, stop)], x[row, start:stop])


@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize(
    ("columns", "boxed"),
    [
        # A block has 32 columns, of which 17 to 31, or 49 to 63, are not the slice's.
        ((0, 17), []),
        ((32, 49), []),
        ((0, 16), [True, False]),
        # Columns 128 to 131 lie past the dim, where TMA drops them. A later call
        # with a dynamic dim can have them.
        ((100, 128), [True]),
        ((0, 128), [True, False]),
        # The slice ends with the dim whatever its size is.
        ((-32, None), [True, False]),
        # The block has the 128 columns of this call. A later call with 512 has a
        # block of 512 for 384 of them.
        ((0, 384), [True]),
    ],
)
# (These differ in what reads the load: a store, a sum without a mask of its own, a
# maximum with one, and an atomic.)
@pytest.mark.parametrize(
    "kernel", [_copy_columns, _sum_columns, _largest_of_columns, _add_to_columns]
)
def test_a_box_of_a_slice_ends_with_it(
    sm90_descriptors: None,
    kernel: Callable[..., None],
    columns: tuple[int, int | None],
    boxed: list[bool],
    static_shapes: bool,
) -> None:
    x, out = torch.zeros(64, 128), torch.zeros(64, 128)
    bound = helion.kernel(
        kernel, backend="triton", static_shapes=static_shapes
    )._bind_isolated((x, out, *columns))
    spec = bound.config_spec
    config = helion.Config(
        block_sizes=[8],
        reduction_loops=[None] * len(spec.reduction_loops),
        indexing=["tensor_descriptor"] * spec.indexing.length,
        atomic_indexing=["tensor_descriptor"] * spec.atomic_indexing.length,
    )
    code = bound.to_code(config)
    # A load whose other columns are read nowhere can take the whole box.
    reads = "x_desc.load(" in code
    writes = "out_desc.store([" in code or "out_desc.atomic_add(" in code
    whole = static_shapes in boxed
    assert reads == (whole or kernel is not _sum_columns), code
    assert writes == (whole and kernel in (_copy_columns, _add_to_columns)), code


@helion.kernel(
    backend="triton",
    config=helion.Config(
        block_sizes=[8],
        reduction_loops=[None],
        indexing=["tensor_descriptor"],
    ),
)
def _fill_no_batch(out: torch.Tensor) -> None:
    for row in hl.tile(out.size(1)):
        out[2:2, row, :] = 3.0


def test_an_empty_slice_has_no_box(sm90_descriptors: None) -> None:
    """Its block has one lane, which a descriptor would store."""
    out = torch.zeros(4, 64, 128)
    code = _fill_no_batch._bind_isolated((out,)).to_code()
    assert "make_tensor_descriptor(" not in code
