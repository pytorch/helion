"""The Triton code of a 0-d index tensor in a subscript, without a GPU:
rendered, and run in Triton's interpreter against eager PyTorch;
``test_indexing.py`` runs the kernels of an index the body loads on the
GPU.  Beside it, the scalar index entries that are no tensor: an int
argument, and a negative literal under dynamic shapes.  The last test holds
what type propagation does today with a 0-d index beside the index tensors
of two tiles (``KNOWN_GAPS.md``,
``zero-dim-index-counts-among-index-tensors``)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.indexing_strategy import SubscriptIndexing
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing import zero_dim_index_kernels
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("asserts on generated Triton code"),
]

_LOADS = ("x", "idx", "idx2", "cols", "w", "col", "cube")
_STORES = ("x", "perm", "cols")
# The code of each kernel at each size, rendered once for the module, and
# whether its backend lowers ``hl.prefetch`` (PTX); elsewhere (TileIR, HIP)
# a prefetch is dropped and its address is not printed.
_CODE: dict[tuple[str, int, int | None], str] = {}
_LOWERS_PREFETCHES: dict[tuple[str, int, int | None], bool] = {}


def _code(
    kernel: helion.Kernel,
    args: tuple[torch.Tensor, ...],
    columns: int,
    block: int | None,
) -> str:
    """The kernel's Triton code for rows of ``columns`` elements, the column
    tile in blocks of ``block`` (``None``: the default config)."""
    key = (kernel.fn.__name__, columns, block)
    if key not in _CODE:
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, args)
            config = bound.config_spec.default_config()
            if block is not None:
                sizes = config.config["block_sizes"]
                config.config["block_sizes"] = [block, *sizes[1:]]
            _CODE[key] = bound.to_code(config)
            _LOWERS_PREFETCHES[key] = bound.env.ptx_capability is not None
    return _CODE[key]


@pytest.mark.parametrize(("columns", "block"), [(64, None), (60, 16)])
def test_a_zero_dim_index_is_a_scalar_term_of_the_offset(
    columns: int, block: int | None
) -> None:
    """The 0-d index multiplies its stride like an integer index: nothing
    subscripts it, also where a column tile is masked (60 columns under a
    block of 16) and where it broadcasts with an index tensor that has
    dims, in loads, stores, atomics and prefetches: the element as it is
    (``row * 64``).  A computed index (``row % 4``) has no name of its own
    and is not counted.  A backend that drops the prefetches prints none of
    their addresses."""
    k = zero_dim_index_kernels
    t = k.inputs("cpu", columns)
    cases = [
        # Eleven of the twelve loads go through ``row``, three through
        # ``other``.
        (k.rows_loaded, _LOADS, (11, 3)),
        (k.rows_stored, _STORES, (7, 0)),
        (k.rows_accumulated, _STORES, (7, 0)),
        (k.rows_prefetched, ("x", "idx"), (3, 0)),
    ]
    for kernel, names, (through_row, through_other) in cases:
        code = _code(kernel, tuple(t[name] for name in names), columns, block)
        if (
            kernel is k.rows_prefetched
            and not _LOWERS_PREFETCHES[(kernel.fn.__name__, columns, block)]
        ):
            through_row = through_other = 0
        device_code = code[: code.index(f"def {kernel.fn.__name__}(")]
        # ``row_copy_0`` is ``row`` inside the prefetches' branch.
        found = tuple(
            len(re.findall(rf"\b{name}\w* \* ", device_code))
            for name in ("row", "other")
        )
        assert found == (through_row, through_other), device_code
        assert re.search(r"\b(row|other)\w*\[", device_code) is None, device_code


@pytest.mark.parametrize(("columns", "block"), [(64, None), (60, 16)])
def test_a_zero_dim_index_matches_eager_in_the_interpreter(
    columns: int, block: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loads, stores and atomics of the kernels, run in Triton's
    interpreter: a 0-d index beside the dims of the value, where it indexes
    like an int, and in a broadcast with an index tensor that has dims
    (``cube[tile_m, row, c]``), where it broadcasts as the scalar it is."""
    k = zero_dim_index_kernels
    t = k.inputs("cpu", columns)
    loads = tuple(t[name] for name in _LOADS)
    stores = tuple(t[name] for name in _STORES)
    expected_stores = k.stored_reference(*stores)
    for kernel, args, expected in (
        (k.rows_loaded, loads, (k.loaded_reference(*loads),)),
        (k.rows_stored, stores, expected_stores),
        (k.rows_accumulated, stores, expected_stores),
    ):
        _assert_interpreted(
            kernel, args, expected, columns, block, tmp_path, monkeypatch
        )


def _assert_interpreted(
    kernel: helion.Kernel,
    args: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    columns: int,
    block: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kernel's outputs in Triton's interpreter equal ``expected``."""
    name = kernel.fn.__name__
    code = _code(kernel, args, columns, block)
    out = interpret_triton_selection(code, args, tmp_path / f"{name}.py", monkeypatch)
    actual = out if isinstance(out, tuple) else (out,)
    assert len(actual) == len(expected), name
    for position, (got, want) in enumerate(zip(actual, expected, strict=True)):
        torch.testing.assert_close(
            got, want, rtol=0, atol=0, msg=f"{name}, output {position}"
        )


@helion.kernel(backend="triton", static_shapes=True)
def _empty_tuple_on_scalar(x: torch.Tensor) -> torch.Tensor:
    def snapshot(counter: torch.Tensor) -> torch.Tensor:
        return counter[()] + hl.subscript(counter, []) + 1

    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        i = torch.full([], 3, dtype=torch.int32, device=x.device)
        out[rows] = x[rows] + snapshot(i)
    return out


def test_empty_tuple_preserves_a_scalar_in_a_device_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(4.0)
    expected = eager_reference(_empty_tuple_on_scalar.fn, (x,))
    torch.testing.assert_close(expected, x + 7)
    _assert_interpreted(
        _empty_tuple_on_scalar,
        (x,),
        (expected,),
        x.numel(),
        None,
        tmp_path,
        monkeypatch,
    )


def _host_index_code(kernel: helion.Kernel, args: tuple[object, ...]) -> str:
    """The kernel's Triton code at its default config, bound on the CPU and
    rendered once for the module at each layout of its tensors: the cases of
    a test that differ in an int argument, or in the values of an index
    tensor, run that one code."""
    key = (
        kernel,
        tuple(
            (arg.dtype, tuple(arg.shape), arg.stride())
            if isinstance(arg, torch.Tensor)
            else type(arg)
            for arg in args
        ),
    )
    if key not in _HOST_INDEX_CODE:
        kernel.reset()
        with mock_cuda_unavailable():
            bound = cpu_bind(kernel, args)
            _HOST_INDEX_CODE[key] = bound.to_code(bound.config_spec.default_config())
    return _HOST_INDEX_CODE[key]


_HOST_INDEX_CODE: dict[tuple[object, ...], str] = {}


@helion.kernel(backend="triton", static_shapes=True)
def _rows_at_an_int_argument(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, v: torch.Tensor, i: int
) -> torch.Tensor:
    out = torch.empty_like(v)
    for tile in hl.tile(x.size(1)):
        out[tile] = x[i, tile]
        y[i, tile] = v[tile]
        hl.atomic_add(z, [i, tile], v[tile])
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _columns_at_a_host_computed_int(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, v: torch.Tensor, i: int
) -> torch.Tensor:
    out = torch.empty_like(v)
    j = i - 1
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, j]
        y[tile, j] = v[tile]
        hl.atomic_add(z, [tile, j], v[tile])
    return out


# The index and the dim it indexes: an int argument in the first dim with
# static shapes, a host statement's `i - 1` in the last dim with dynamic
# shapes.  Three values each: the two ends of the negative range and the last
# non-negative one, so a select that counted from the wrong end or changed a
# non-negative index would show.
@pytest.mark.parametrize(
    ("kernel", "dim", "value"),
    [
        (_rows_at_an_int_argument, 0, -1),
        (_rows_at_an_int_argument, 0, -3),
        (_rows_at_an_int_argument, 0, 2),
        (_columns_at_a_host_computed_int, 1, -1),
        (_columns_at_a_host_computed_int, 1, -4),
        (_columns_at_a_host_computed_int, 1, 3),
    ],
)
def test_a_negative_symbolic_int_index_counts_from_the_end(
    kernel: helion.Kernel,
    dim: int,
    value: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An int that the kernel takes as an argument, or that a host statement
    computes from one, is negative only when the kernel runs.  Inside its
    dim it counts from the dim's end, as a Python int in that place does:
    the code selects ``i + size`` for it.  Each tensor is a view of three
    rows of a larger buffer that is compared whole: before the select, row
    -1 was the buffer's row ahead of the view."""
    bases = [
        torch.arange(36, dtype=torch.float32).reshape(9, 4) + 100.0 * k
        for k in range(3)
    ]
    expected = [base.clone() for base in bases]
    views = [base[3:6] for base in bases]
    wanted = [base[3:6] for base in expected]
    loaded = wanted[0].select(dim, value).clone()
    v = torch.arange(loaded.numel(), dtype=torch.float32) + 0.5
    wanted[1].select(dim, value).copy_(v)
    wanted[2].select(dim, value).add_(v)
    args = (*views, v, value if dim == 0 else value + 1)
    code = _host_index_code(kernel, args)
    name = kernel.fn.__name__
    assert re.search(r"index_\d+ = tl\.where\(\w+ < 0, tl\.where\(", code), name
    out = interpret_triton_selection(code, args, tmp_path / f"{name}.py", monkeypatch)
    assert torch.equal(out, loaded), name
    for base, want in zip(bases, expected, strict=True):
        assert torch.equal(base, want), name


@helion.kernel(backend="triton", static_shapes=False)
def _rows_at_scalars_that_are_never_negative(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    last = x.size(0) - 1
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        out[tile_m.begin, tile_n] = x[tile_m.begin, tile_n]
        out[tile_m.id, tile_n] = x[tile_m.id, tile_n]
        out[tile_m.begin + 1, tile_n] = x[last, tile_n]
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _rows_at_coordinates_of_loops_from_zero_or_above(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_n in hl.tile(x.size(1)):
        for i in hl.grid(0, x.size(0)):
            out[i, tile_n] = x[i, tile_n]
        for outer in hl.tile(2, x.size(0), block_size=2):
            out[outer.begin, tile_n] = x[outer.id, tile_n]
            for inner in hl.tile(outer.begin, outer.end, block_size=1):
                out[inner.begin, tile_n] = x[inner.id + 1, tile_n]
    return out


@pytest.mark.parametrize(
    "kernel",
    [
        _rows_at_scalars_that_are_never_negative,
        _rows_at_coordinates_of_loops_from_zero_or_above,
    ],
)
def test_a_scalar_index_that_is_never_negative_gets_no_select(
    kernel: helion.Kernel,
) -> None:
    """The coordinates of a loop that starts at 0 or above (no begin, a
    literal, the begin of a loop around it), an expression of them that is
    non-negative when they are, a tile's extent, and a size expression that
    the environment proves non-negative keep their text: the select is for a
    scalar whose sign the compiler does not know."""
    args = (torch.zeros(6, 4), torch.zeros(6, 4))
    code = _host_index_code(kernel, args)
    assert "tl.store(out" in code
    assert "tl.where(" not in code, code
    # ``tile.id`` of such a loop is the plain quotient, in every statement
    # that computes one.
    tile_ids = re.findall(r"tile_id\w* = (.+)\n", code)
    assert tile_ids, code
    for quotient in tile_ids:
        assert re.fullmatch(r"\w+ // _BLOCK_SIZE_\d+", quotient), code


@helion.kernel(backend="triton", static_shapes=True)
def _the_one_row_at_an_int_argument(
    x: torch.Tensor, y: torch.Tensor, v: torch.Tensor, i: int
) -> torch.Tensor:
    out = torch.empty_like(v)
    for tile in hl.tile(x.size(1)):
        out[tile] = x[i, tile]
        y[i, tile] = v[tile]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _the_one_row_at_a_grid_index_from_a_tensor(
    cols: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor
) -> torch.Tensor:
    for row, col in hl.grid([lo, 0], [hi, cols.size(1)]):
        cols[row, col] = col + 5
    return cols


@pytest.mark.parametrize("row", [-1, 0])
def test_an_index_into_a_dim_of_one_element_gets_no_select(
    row: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The offset has no term for a dim of one element: every index into it
    is at its one element, which is where eager has 0 and -1.  A select of
    such an index would be a statement that nothing reads, and it would
    keep what only it reads: the int argument among the kernel's arguments,
    the statements of a loop's coordinate.  So none is written, and the
    kernel has the code it has without one.  The tensors are views of one
    row inside buffers of three, compared whole."""
    bases = [
        torch.arange(24, dtype=torch.float32).reshape(3, 8) + 100.0 * k
        for k in range(2)
    ]
    expected = [base.clone() for base in bases]
    x, y = (base[1:2] for base in bases)
    v = torch.arange(8, dtype=torch.float32) + 0.5
    expected[1][1] = v
    args = (x, y, v, row)
    code = _host_index_code(_the_one_row_at_an_int_argument, args)
    assert "tl.load(x" in code and "tl.store(y" in code, code
    assert "tl.where(" not in code, code
    (signature,) = re.findall(r"def _helion_\w+\((.*)\):", code)
    assert "i" not in signature.split(", "), signature
    out = interpret_triton_selection(code, args, tmp_path / "one_row.py", monkeypatch)
    assert torch.equal(out, expected[0][1])
    for base, want in zip(bases, expected, strict=True):
        assert torch.equal(base, want)

    # The same for the index of a root grid whose begin is a tensor's
    # element: its sign is known only when the kernel runs.
    base = torch.zeros(3, 4, dtype=torch.int64)
    args = (base[1:2], torch.tensor(row), torch.tensor(row + 1))
    code = _host_index_code(_the_one_row_at_a_grid_index_from_a_tensor, args)
    assert "tl.store(cols" in code, code
    assert "tl.where(" not in code, code
    # The row's coordinate is the begin that was loaded plus the program's
    # place in the range: with no reader it is not computed.
    assert not re.search(r"^\s*begin_\d+ = tl\.load\(lo\)$", code, re.MULTILINE), code
    # The loop's count is known when the kernel runs: a persistent launch,
    # whose host code asks for the device's SM count.
    monkeypatch.setattr(helion.runtime, "get_num_sm", lambda device: 1)
    interpret_triton_selection(code, args, tmp_path / "one_row_grid.py", monkeypatch)
    assert base.tolist() == [[0] * 4, [5, 6, 7, 8], [0] * 4]


@helion.kernel(backend="triton", static_shapes=True)
def _rows_of_a_grid_from_an_int_argument(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, begin: int
) -> torch.Tensor:
    for i in hl.grid(begin, x.size(0)):
        for tile in hl.tile(x.size(1)):
            out[i, tile] = x[i, tile] + y[i, tile]
    return out


def test_the_select_as_an_expression_has_one_text_at_every_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller that compares the index text of two accesses asks for the
    select as an expression (``select_statements=False``): torch.compile's
    prologue fusion checks so that every load of a fused input has one
    subscript.  Three accesses through the index of a grid from an int
    argument then have one index text, where the statements have three
    names, and the code stores eager's rows from a begin below zero.  The
    tensors are views of eight rows inside buffers of 24, compared whole."""
    bases = [
        torch.arange(96, dtype=torch.float32).reshape(24, 4) + 1000.0 * k
        for k in range(3)
    ]
    expected = bases[2].clone()
    expected[8:16] = bases[0][8:16] + bases[1][8:16]
    args = (*(base[8:16] for base in bases), -2)
    kernel = _rows_of_a_grid_from_an_int_argument
    named = _host_index_code(kernel, args)
    assert len(set(re.findall(r"(index_\d+) = tl\.where\(", named))) == 3, named

    statements = SubscriptIndexing.compute_per_dim_indexing

    def expressions(*call_args: object, **kwargs: object) -> object:
        kwargs["select_statements"] = False
        return statements(*call_args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        SubscriptIndexing, "compute_per_dim_indexing", staticmethod(expressions)
    )
    kernel.reset()
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.default_config())
    assert not re.search(r"index_\d+ = ", code), code
    selects = re.findall(
        r"tl\.where\(\w+ < 0, tl\.where\(\w+ \+ 8 < 0, \w+, \w+ \+ 8\), \w+\)", code
    )
    assert len(selects) == 3 and len(set(selects)) == 1, code
    # The loop's count is known when the kernel runs: a persistent launch,
    # whose host code asks for the device's SM count.
    monkeypatch.setattr(helion.runtime, "get_num_sm", lambda device: 1)
    interpret_triton_selection(code, args, tmp_path / "expressions.py", monkeypatch)
    assert torch.equal(bases[2], expected)


@helion.kernel(backend="triton", static_shapes=True)
def _rows_of_a_grid_that_starts_below_zero(
    x: torch.Tensor, y: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(v)
    for i in hl.grid(-3, 0):
        for tile in hl.tile(x.size(1)):
            out[i + 3, tile] = x[i + 1, tile]
            y[i, tile] = v[i + 3, tile]
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _rows_of_a_tile_between_two_int_arguments(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    v: torch.Tensor,
    begin: int,
    end: int,
) -> torch.Tensor:
    out = torch.zeros_like(v)
    for tile in hl.tile(x.size(1)):
        for own in hl.tile(begin, end, block_size=2):
            out[own.begin - begin, tile] = x[own.begin, tile]
            y[own.id, tile] = v[own.begin - begin, tile]
            hl.atomic_add(z, [own.end - 1, tile], v[own.begin - begin, tile])
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _elements_of_a_grid_from_minus_four(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for i in hl.grid(-4, 0):
        out[i + 4] = x[i]
    return out


def _whole_buffers(
    count: int, rows: int, columns: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """``count`` buffers of three times ``rows`` rows, and their copies for
    the expected values: a kernel gets the middle ``rows`` of each as a view,
    and the buffers are compared whole."""
    bases = [
        torch.arange(3 * rows * columns, dtype=torch.float32).reshape(3 * rows, columns)
        + 1000.0 * k
        for k in range(count)
    ]
    return bases, [base.clone() for base in bases]


def test_the_index_of_a_grid_that_starts_below_zero_counts_from_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``hl.grid`` takes a begin of either sign, and its index starts there:
    in ``for i in hl.grid(-3, 0)`` the entries ``i`` and ``i + 1`` are the
    rows -3 .. -1 and -2 .. 0, counted from the end as a Python int is.
    Before, the index of a loop was taken as never negative, and row -1 was
    the buffer's row ahead of the view."""
    bases, expected = _whole_buffers(2, 3, 4)
    views = [base[3:6] for base in bases]
    wanted = [base[3:6] for base in expected]
    v = torch.arange(12, dtype=torch.float32).reshape(3, 4) + 0.5
    loaded = torch.zeros_like(v)
    for i in range(-3, 0):
        loaded[i + 3] = wanted[0][i + 1]
        wanted[1][i] = v[i + 3]
    args = (*views, v)
    code = _host_index_code(_rows_of_a_grid_that_starts_below_zero, args)
    for access in ("tl.load(x", "tl.store(y"):
        (line,) = [text for text in code.splitlines() if access in text]
        assert re.search(r"\(index_\d+ \* ", line), line
    name = "rows_of_a_grid_that_starts_below_zero"
    out = interpret_triton_selection(code, args, tmp_path / f"{name}.py", monkeypatch)
    assert torch.equal(out, loaded)
    for base, want in zip(bases, expected, strict=True):
        assert torch.equal(base, want)


# The loop's bounds are known when the kernel runs: one code for a loop
# below 0, for one that crosses it and for one at 0, where the select has to
# leave every index as it is.  The three cases run the one code that the
# module keeps for the kernel, which takes both bounds as arguments.
@pytest.mark.parametrize(("begin", "end"), [(-4, 0), (-2, 2), (0, 4)])
def test_the_coordinates_of_a_tile_between_int_arguments_count_from_the_end(
    begin: int, end: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tile.begin``, ``tile.id`` and ``tile.end - 1`` of
    ``hl.tile(begin, end)`` with int arguments have the sign of the begin,
    which the compiler does not know: each gets the select."""
    bases, expected = _whole_buffers(3, 4, 4)
    views = [base[4:8] for base in bases]
    wanted = [base[4:8] for base in expected]
    v = torch.arange(16, dtype=torch.float32).reshape(4, 4) + 0.5
    loaded = torch.zeros_like(v)
    for start in range(begin, end, 2):
        loaded[start - begin] = wanted[0][start]
        wanted[1][start // 2] = v[start - begin]
        wanted[2][min(start + 2, end) - 1] += v[start - begin]
    args = (*views, v, begin, end)
    code = _host_index_code(_rows_of_a_tile_between_two_int_arguments, args)
    assert re.search(r"def _helion_\w+\(.*\bbegin\b.*\bend\b.*\):", code), code
    for access in ("tl.load(x", "tl.store(y", "tl.atomic_add(z"):
        (line,) = [text for text in code.splitlines() if access in text]
        assert re.search(r"\(index_\d+ \* ", line), line
    name = f"rows_of_a_tile_from_{begin + 4}"
    out = interpret_triton_selection(code, args, tmp_path / f"{name}.py", monkeypatch)
    assert torch.equal(out, loaded)
    for base, want in zip(bases, expected, strict=True):
        assert torch.equal(base, want)


@helion.kernel(backend="triton", static_shapes=False)
def _ids_of_a_tile_between_two_int_arguments(
    out: torch.Tensor, begin: int, end: int
) -> torch.Tensor:
    for own in hl.tile(begin, end, block_size=2):
        out[own.begin - begin] = own.id
    return out


def test_the_id_of_a_tile_that_starts_below_zero_is_floored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tile.id`` is ``tile.begin // block size`` as Python floors it: -2
    and -1 for the tiles from -3 and from -1 of ``hl.tile(-3, 1)`` in blocks
    of two.  Triton's ``//`` rounds toward zero, which gave -1 and 0: where
    the loop may start below 0 the begin is taken down to its multiple of
    the block size first."""
    out = torch.zeros(4, dtype=torch.int64)
    args = (out, -3, 1)
    code = _host_index_code(_ids_of_a_tile_between_two_int_arguments, args)
    name = "ids_of_a_tile_between_two_int_arguments"
    interpret_triton_selection(code, args, tmp_path / f"{name}.py", monkeypatch)
    assert out.tolist() == [-2, 0, -1, 0]


def test_the_elements_of_a_grid_from_minus_four_are_the_tensors_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``for i in hl.grid(-4, 0): out[i + 4] = x[i]`` copies ``x``: with
    ``x`` the last four elements of a buffer of twelve, the elements 8 .. 11
    and not the four ahead of them."""
    base = torch.arange(12, dtype=torch.float32)
    out = torch.zeros(4)
    args = (base[8:], out)
    code = _host_index_code(_elements_of_a_grid_from_minus_four, args)
    name = "elements_of_a_grid_from_minus_four"
    interpret_triton_selection(code, args, tmp_path / f"{name}.py", monkeypatch)
    assert torch.equal(out, base[8:])


@helion.kernel(backend="triton", static_shapes=False)
def _negative_literals_ahead_of_two_tiles(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(v)
    for tile_m, tile_n in hl.tile([x.size(1), x.size(2)]):
        out[tile_m, tile_n] = x[-1, tile_m, tile_n]
        y[-2, tile_m, tile_n] = v[tile_m, tile_n]
        hl.atomic_add(z, [-1, tile_m, tile_n], v[tile_m, tile_n])
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _negative_literals_between_two_tiles(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(v)
    for tile_m, tile_n in hl.tile([x.size(0), x.size(2)]):
        out[tile_m, tile_n] = x[tile_m, -1, tile_n]
        y[tile_m, -2, tile_n] = v[tile_m, tile_n]
        hl.atomic_add(z, [tile_m, -1, tile_n], v[tile_m, tile_n])
    return out


@helion.kernel(backend="triton", static_shapes=False)
def _negative_literals_behind_two_tiles(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(v)
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        out[tile_m, tile_n] = x[tile_m, tile_n, -1]
        y[tile_m, tile_n, -2] = v[tile_m, tile_n]
        hl.atomic_add(z, [tile_m, tile_n, -1], v[tile_m, tile_n])
    return out


@pytest.mark.parametrize(
    ("kernel", "dim"),
    [
        (_negative_literals_ahead_of_two_tiles, 0),
        (_negative_literals_between_two_tiles, 1),
        (_negative_literals_behind_two_tiles, 2),
    ],
    ids=["first", "middle", "last"],
)
def test_a_negative_literal_index_counts_from_the_end_under_dynamic_shapes(
    kernel: helion.Kernel,
    dim: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A negative literal is counted from its dim's end when the subscript
    is lowered.  With dynamic shapes the sum is an expression of the size,
    and the stride multiplies the whole of it: ``(-1 + x_size_0) *
    x_stride_0``.  Without the parentheses the stride took the size alone,
    and a load, a store and an atomic started at the tensor's last element.
    Each tensor is a view of three planes of a larger buffer with a step in
    its last dim, so no stride is 1 and such an access shows in the buffer."""
    bases = [
        torch.arange(360, dtype=torch.float32).reshape(9, 4, 10) + 1000.0 * k
        for k in range(3)
    ]
    expected = [base.clone() for base in bases]
    views = [base[3:6, :, ::2] for base in bases]
    wanted = [base[3:6, :, ::2] for base in expected]
    loaded = wanted[0].select(dim, -1).clone()
    v = torch.arange(loaded.numel(), dtype=torch.float32).reshape(loaded.shape) + 0.5
    wanted[1].select(dim, -2).copy_(v)
    wanted[2].select(dim, -1).add_(v)
    args = (*views, v)
    code = _host_index_code(kernel, args)
    name = kernel.fn.__name__
    size, stride = f"x_size_{dim}", f"x_stride_{dim}"
    assert f"(-1 + {size}) * {stride}" in code, name
    out = interpret_triton_selection(code, args, tmp_path / f"{name}.py", monkeypatch)
    assert torch.equal(out, loaded), name
    for base, want in zip(bases, expected, strict=True):
        assert torch.equal(base, want), name


@helion.kernel(backend="triton", static_shapes=True)
def _zero_dim_index_beside_two_tile_indices(
    x: torch.Tensor, idx: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([rows.size(0), cols.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(out.shape):
        row = idx[0]
        out[tile_m, tile_n] = x[row, rows[tile_m], cols[tile_n]]
    return out


def test_a_zero_dim_index_counts_among_the_tile_index_tensors() -> None:
    """``zero-dim-index-counts-among-index-tensors``: two index tensors
    of two tiles index independently (``x[1, rows[tile_m], cols[tile_n]]``
    is the [m, n] block); with a 0-d index beside them type propagation
    broadcasts the three like PyTorch, and the store of the block fails."""
    generator = torch.Generator().manual_seed(0)
    args = (
        torch.arange(2 * 16 * 16, dtype=torch.float32).reshape(2, 16, 16),
        torch.ones(8, dtype=torch.int64),
        torch.randperm(16, generator=generator),
        torch.randperm(16, generator=generator),
    )
    _zero_dim_index_beside_two_tile_indices.reset()
    with mock_cuda_unavailable(), pytest.raises(exc.RankMismatch):
        cpu_bind(_zero_dim_index_beside_two_tile_indices, args)


@helion.kernel(backend="triton", static_shapes=True)
def _row_stored_through_a_zero_dim_index_and_two_tile_indexes(
    out: torch.Tensor, rows: torch.Tensor, yr: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        out[rows[0], tile_r.index, tile_c.index] = yr[tile_r]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _number_stored_through_a_zero_dim_index_and_two_tile_indexes(
    out: torch.Tensor, rows: torch.Tensor, yr: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        out[rows[0], tile_r.index, tile_c.index] = 1
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _columns_stored_by_hl_store_through_a_zero_dim_index_and_two_tile_indexes(
    out: torch.Tensor, rows: torch.Tensor, yc: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        hl.store(out, [rows[0], tile_r.index, tile_c.index], yc[tile_c])
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _row_stored_through_a_zero_dim_index_a_tile_index_and_a_gathered_one(
    out: torch.Tensor, rows: torch.Tensor, yr: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        out[rows[0], tile_r.index, rows[tile_c]] = yr[tile_r]
    return out


@helion.kernel(backend="triton", static_shapes=True)
def _row_loaded_through_a_zero_dim_index_and_two_tile_indexes(
    out: torch.Tensor, rows: torch.Tensor, yr: torch.Tensor
) -> torch.Tensor:
    loaded = torch.zeros_like(yr)
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        loaded[tile_r] = out[rows[0], tile_r.index, tile_c.index]
    return loaded


def test_a_tensor_assigned_through_paired_tile_indexes_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``zero-dim-index-counts-among-index-tensors``, in a store through the
    tiles' own indexes: type propagation pairs the three index tensors, so an
    assigned value of one dim passes where the same assignment with an int is
    a ``RankMismatch``; the lowering has made the tile indexes tiles and
    addresses their block.  With the 0-d index an int in the address the
    tensor would be broadcast into the block from the right, to elements
    that can change with the block sizes: the lowering's refusal of a value
    typed for a paired region stands ahead of that, for the assignment
    through two tile indexes, through one beside a gathered index tensor,
    and for a load.  A number is stored to the block, as beside an int; and
    so is the value of an ``hl.store`` call, which nothing compared with a
    region and which has the result it has beside an int."""
    out = torch.zeros(2, 2, 3)
    rows = torch.tensor([1, 0, 1])
    _number_stored_through_a_zero_dim_index_and_two_tile_indexes.reset()
    _columns_stored_by_hl_store_through_a_zero_dim_index_and_two_tile_indexes.reset()
    row_args = (out, rows, torch.arange(2, dtype=torch.float32))
    column_args = (out, rows, torch.arange(3, dtype=torch.float32) + 30)
    with mock_cuda_unavailable():
        for kernel in (
            _row_stored_through_a_zero_dim_index_and_two_tile_indexes,
            _row_stored_through_a_zero_dim_index_a_tile_index_and_a_gathered_one,
            _row_loaded_through_a_zero_dim_index_and_two_tile_indexes,
        ):
            kernel.reset()
            bound = cpu_bind(kernel, row_args)
            with pytest.raises(exc.BackendUnsupported, match="is not decided"):
                bound.to_code(bound.config_spec.default_config())
        bound = cpu_bind(
            _number_stored_through_a_zero_dim_index_and_two_tile_indexes, row_args
        )
        code = bound.to_code(bound.config_spec.default_config())
        bound = cpu_bind(
            _columns_stored_by_hl_store_through_a_zero_dim_index_and_two_tile_indexes,
            column_args,
        )
        stored = bound.to_code(helion.Config(block_sizes=[2, 2]))
    # The loaded element is the address's first term.
    assert re.search(
        r"tl\.store\(out \+ \(load \* 6 \+ indices_0\[:, None\] \* 3 \+ "
        r"indices_1\[None, :\] \* 1\), 1, ",
        code,
    ), code
    expected = torch.zeros(2, 2, 3)
    expected[1] = column_args[2]
    torch.testing.assert_close(
        interpret_triton_selection(
            stored, column_args, tmp_path / "columns_stored.py", monkeypatch
        ),
        expected,
        rtol=0,
        atol=0,
    )
