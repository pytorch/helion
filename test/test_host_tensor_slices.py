from __future__ import annotations

from dataclasses import dataclass

import pytest
import sympy
import torch

import helion
from helion import exc
from helion._compiler.utils import host_subscript_geometry
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing.tunable_fragments import load_host_function
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _assert_traced_geometry(bound, args, expected, *, layout=False):
    replacements = {}
    for fake, actual in zip(bound.fake_args, args, strict=True):
        if isinstance(fake, torch.Tensor):
            symbolic_values = (*fake.shape, fake.storage_offset())
            actual_values = (*actual.shape, actual.storage_offset())
            if layout:
                symbolic_values += fake.stride()
                actual_values += actual.stride()
        else:
            symbolic_values, actual_values = (fake,), (actual,)
        for symbolic, value in zip(symbolic_values, actual_values, strict=True):
            if isinstance(symbolic, torch.SymInt):
                replacements[symbolic.node.expr] = sympy.Integer(value)
    traced = bound.host_function.local_types["created"].fake_value
    metadata = tuple(traced.shape)
    expected_metadata = tuple(expected.shape)
    if layout:
        metadata += (*traced.stride(), traced.storage_offset())
        expected_metadata += (*expected.stride(), expected.storage_offset())
    for value, actual in zip(metadata, expected_metadata, strict=True):
        if isinstance(value, torch.SymInt):
            value = value.node.expr.xreplace(replacements)
        assert int(value) == actual


@skipIfRefEager("checks compiled basic views and CPU host launches")
@pytest.mark.parametrize(
    "form", ("first", "last", "argument", "tuple", "empty", "ellipsis", "axis")
)
def test_host_row_preserves_pytorch_view_geometry(form):
    @helion.kernel(static_shapes=False)
    def select(x, at: int, mode: hl.constexpr):
        coordinate = (at,)
        empty = ()
        if mode == "first":
            row = x[0]
        elif mode == "last":
            row = x[-1]
        elif mode == "argument":
            row = x[at]
        elif mode == "tuple":
            row = x[coordinate]
        elif mode == "empty":
            row = x[empty]
        elif mode == "ellipsis":
            row = x[...]
        else:
            row = x[None]
        out = torch.empty(row.numel(), dtype=x.dtype, device=x.device)
        for t in hl.tile(out.size(0), block_size=1):
            out[t] = 1
        return row, out

    x = torch.empty_strided((3, 8), (20, 2))
    with cpu_render_target():
        bound = select.bind((x, 0, form))
        grids = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kw: grids.append(grid),
        )
        for at in (0, 2, -1):
            key = {
                "first": 0,
                "last": -1,
                "argument": at,
                "tuple": (at,),
                "empty": (),
                "ellipsis": ...,
                "axis": None,
            }[form]
            expected = x[key]
            actual, out = host(x, at, form)
            assert (
                actual.size() == expected.size()
                and actual.stride() == expected.stride()
            )
            assert actual.storage_offset() == expected.storage_offset()
            assert actual.untyped_storage() is x.untyped_storage()
            assert grids[-1] == (out.numel(),) == (expected.numel(),)


@skipIfRefEager("checks runtime integer arithmetic, tuple fields and a tuple() result")
def test_row_indices_derived_from_unmodified_arguments_use_the_actual_values():
    @helion.kernel(static_shapes=False)
    def select(x, at: int, dims):
        at: int
        offset = at - 1
        a = x[offset]
        b = x[-at]
        d = x[dims[-1]]
        empty = tuple()  # noqa: C408 - preserve the return type of a call
        for t in hl.tile(x.size(1)):
            x[0, t] += 1
        return a, b, d, empty

    x = torch.arange(32).reshape(4, 8)
    with cpu_render_target():
        bound = select.bind((x, 1, (2,)))
        host = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        for at, dims in ((1, (2,)), (3, (1,))):
            *actual, empty = host(x, at, dims)
            assert type(empty) is tuple and not empty
            for value, reference in zip(
                actual, (x[at - 1], x[-at], x[dims[0]]), strict=True
            ):
                torch.testing.assert_close(value, reference)


@skipIfRefEager("checks first direct host lookups of shaped integer data")
def test_first_tensor_and_shape_indices_keep_native_geometry():
    @helion.kernel(static_shapes=False)
    def advanced(x, idx):
        """Select rows by the unchanged integer index."""
        idx: torch.Tensor
        marker: int
        offset = -1
        rows: torch.Tensor = x[idx]
        marker = offset
        for t in hl.tile(x.size(1)):
            x[0, t] += 1
        return rows, marker

    @helion.kernel(static_shapes=False)
    def tail(x):
        row = x[x.shape[-2] - 1]
        for t in hl.tile(x.size(1)):
            x[0, t] += 1
        return row

    x = torch.arange(32).reshape(4, 8)
    idx = torch.tensor([0, 2], dtype=torch.int64)
    with cpu_render_target():
        bound = tail.bind((x,))
        host = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        torch.testing.assert_close(host(x), x[-1])
        bound = advanced.bind((x, idx))
        host = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        for selected in (idx, idx.flip(0)):
            result, marker = host(x, selected)
            assert marker == -1
            torch.testing.assert_close(result, x[selected])
            assert result.untyped_storage() is not x.untyped_storage()


@dataclass
class _SqueezingIndexRecord:
    index: torch.Tensor

    def __iter__(self):
        self.index.squeeze_(0)
        yield self.index


@skipIfRefEager("checks repeated and protocol-dependent host index uses")
def test_static_repetition_and_starred_protocols_cannot_borrow_entry_rank():
    @helion.kernel(static_shapes=False)
    def unrolled(x, idx, axis: int):
        for _ in (0, 1):
            rows = x[idx]
            idx.squeeze_(axis)
        for t in hl.tile(x.size(1)):
            x[0, t] += 1
        return rows

    @helion.kernel(static_shapes=False)
    def starred(x, idx, record):
        kept = [*record]
        rows = x[idx]
        for t in hl.tile(x.size(1)):
            x[0, t] += 1
        return rows, kept

    x = torch.empty(4, 8)
    idx = torch.tensor([1])
    with cpu_render_target():
        with pytest.raises(exc.InternalError, match="AssertionError"):
            unrolled.bind((x, torch.tensor([[0], [1]]), 0))
        with pytest.raises(exc.InternalError, match="AssertionError"):
            starred.bind((x, idx, _SqueezingIndexRecord(idx)))


@skipIfRefEager("checks symbolic row geometry after a literal integer choice")
def test_runtime_choice_of_integer_literals_has_an_in_bounds_row_witness():
    @helion.kernel(static_shapes=False)
    def select(x, choose: bool):
        at = -1 if choose else +1
        row = x[at]
        out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
        for t in hl.tile(out.size(0), block_size=1):
            out[t] = 1
        return row, out

    with cpu_render_target():
        for x in (torch.arange(4), torch.arange(32).reshape(4, 8)):
            bound = select.bind((x, True))
            host = load_host_function(
                bound, bound.config_spec.default_config(), lambda *a, **kw: None
            )
            for choose in (False, True):
                expected = x[-1 if choose else +1]
                actual, _out = host(x, choose)
                torch.testing.assert_close(actual, expected)
                assert actual.untyped_storage() is x.untyped_storage()
                assert actual.storage_offset() == expected.storage_offset()


def _squeeze_index_when(idx, n):
    if n:
        idx.squeeze_(0)


@skipIfRefEager("a host call can change an advanced index on a reused binding")
@pytest.mark.parametrize("native", [False, True])
def test_host_effect_does_not_admit_a_tensor_as_an_unchanged_index(native):
    @helion.kernel(static_shapes=False)
    def select(x, idx, n: int, method: hl.constexpr):
        if method:
            idx.squeeze_(n)
        else:
            _squeeze_index_when(idx, n)
        row = x[idx]
        out = torch.empty(row.dim(), device=x.device)
        for t in hl.tile(out.numel(), block_size=1):
            out[t] = 1
        return out

    idx = torch.tensor([[0], [1]]) if native else torch.tensor([1])
    with cpu_render_target(), pytest.raises(exc.InternalError, match="AssertionError"):
        select.bind((torch.empty(4, 8), idx, 0, native))


@skipIfRefEager("checks the existing diagnostic for a written tuple")
def test_host_written_tuple_preserves_too_many_indices_diagnostic():
    @helion.kernel(static_shapes=True)
    def select(x):
        row = x[0, 0, ...]
        for t in hl.tile(x.size(0)):
            x[t] += 1
        return row

    with (
        cpu_render_target(),
        pytest.raises(exc.TypeInferenceError, match="too many indices"),
    ):
        select.bind((torch.empty(4),))


@skipIfRefEager("checks the launch produced by a named literal tuple")
def test_named_literal_tuple_in_host_grid_bound_selects_one_row():
    @helion.kernel(static_shapes=True)
    def fill(x):
        coordinate = (0,)
        out = torch.empty(x.size(1), device=x.device)
        for t in hl.tile(x[coordinate].size(0), block_size=1):
            out[t] = 1
        return out

    with cpu_render_target():
        x = torch.empty(4, 8)
        bound = fill.bind((x,))
        launches = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kw: launches.append(grid),
        )
        host(x)
    assert launches == [(8,)]


@skipIfRefEager("checks Python host stores and augmented assignment")
def test_host_literal_row_store_and_augassign_preserve_neighboring_rows():
    @helion.kernel(static_shapes=True)
    def copy(x):
        out = x.clone()
        out[0] = x[-1]
        out[-1] += 1
        for t in hl.tile(x.size(1)):
            out[1, t] += 0
        return out

    with cpu_render_target():
        x = torch.arange(32).reshape(4, 8)
        expected = x.clone()
        expected[0] = x[-1]
        expected[-1] += 1
        bound = copy.bind((x,))
        host = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        torch.testing.assert_close(host(x), expected)


@skipIfRefEager("pins the remaining host indexing gap with a computed key")
def test_computed_host_tuple_index_still_requires_index_kind_provenance():
    @helion.kernel(static_shapes=False)
    def select(x, choose: bool):
        coordinate = (0,) if choose else (1,)
        row = x[coordinate]
        for t in hl.tile(x.size(1)):
            x[0, t] += 1
        return row

    with cpu_render_target(), pytest.raises(exc.InternalError, match="AssertionError"):
        select.bind((torch.empty(4, 8), True))


@skipIfRefEager("checks host advanced indexing allocates independent storage")
def test_written_integer_list_is_a_copy():
    @helion.kernel(static_shapes=True)
    def fill(x):
        rows = x[[0]]
        for t in hl.tile(x.size(1)):
            rows[0, t] = 1
        return rows

    with cpu_render_target():
        x = torch.arange(32).reshape(4, 8)
        bound = fill.bind((x,))
        host = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        result = host(x)
    torch.testing.assert_close(result, x[[0]])
    assert result.untyped_storage() is not x.untyped_storage()


@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4, 8]))
def _slice_copy(x: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
    if kind == "prefix":
        created = x[:, :4]
    elif kind == "tail":
        created = x[:, 4:]
    elif kind == "negative":
        created = x[:, -4:]
    else:
        created = x[:, 1:4:2]
    out = torch.empty_like(created)
    for rows, columns in hl.tile(created.shape):
        out[rows, columns] = created[rows, columns]
    return out


@pytest.mark.parametrize(
    "kind,slice_",
    [
        ("prefix", slice(None, 4)),
        ("tail", slice(4, None)),
        ("negative", slice(-4, None)),
        ("stepped", slice(1, 4, 2)),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_host_slice_bounds_match_runtime_geometry(kind, slice_, reverse):
    kernel = helion.kernel(
        _slice_copy.fn,
        static_shapes=False,
        config=helion.Config(block_sizes=[4, 8]),
    )
    widths = [3, 5, 0, 1, 4, 7]
    if reverse:
        widths.reverse()
    widths.append(widths[0])
    with cpu_render_target():
        for width in widths:
            x = torch.empty(4, width)
            bound = kernel.bind((x, kind))
            config = bound.config_spec.default_config()
            launches = []
            host = load_host_function(
                bound,
                config,
                lambda *args, records=launches, **kwargs: records.append(args),
            )
            out = host(x, kind)
            expected = x[:, slice_]
            assert out.shape == expected.shape
            assert launches
            # Compare the compiler's actual tile extent against the view the
            # generated wrapper produced, including reused dynamic bindings.
            _assert_traced_geometry(bound, (x, kind), expected)


@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4, 8]))
def _bounded_copy(x: torch.Tensor, start: int, stop: int, step: int) -> torch.Tensor:
    created = x[:, start:stop:step]
    out = torch.empty_like(created)
    for rows, columns in hl.tile(created.shape):
        out[rows, columns] = created[rows, columns]
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_host_symbolic_slice_bounds_and_steps():
    kernel = helion.kernel(
        _bounded_copy.fn,
        static_shapes=False,
        config=helion.Config(block_sizes=[4, 8]),
    )
    x = torch.empty_strided((4, 7), (32, 2))
    with cpu_render_target():
        for start, stop, step in ((1, 4, 1), (-4, 20, 2), (20, 30, 1), (-20, -2, 3)):
            args = (x, start, stop, step)
            bound = kernel.bind(args)
            host = load_host_function(
                bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
            )
            expected = x[:, start:stop:step]
            assert host(*args).shape == expected.shape
            _assert_traced_geometry(bound, args, expected, layout=True)


@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[1, 4, 8]))
def _composed_copy(x: torch.Tensor) -> torch.Tensor:
    created = x[1, None, ..., -4:]
    out = torch.empty_like(created)
    for tile in hl.tile(created.shape):
        out[tile] = created[tile]
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_host_basic_index_rank_and_offset():
    kernel = helion.kernel(
        _composed_copy.fn,
        static_shapes=False,
        config=helion.Config(block_sizes=[1, 4, 8]),
    )
    with cpu_render_target():
        for width in (3, 7, 0, 1, 5):
            # Fixed noncanonical input strides make the view's full metadata
            # independently replayable even at size zero or one.
            x = torch.empty_strided((3, 2, width), (64, 16, 2))
            bound = kernel.bind((x,))
            host = load_host_function(
                bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
            )
            expected = x[1, None, ..., -4:]
            assert host(x).shape == expected.shape
            _assert_traced_geometry(bound, (x,), expected, layout=True)


def test_host_slice_keeps_python_index_conversion():
    class Index:
        calls = 0

        def __index__(self):
            self.calls += 1
            return 3

    x = torch.empty(7)
    index = Index()
    custom = slice(None, index)
    assert x[custom].shape == (3,)
    assert index.calls == 1
    assert host_subscript_geometry(x, custom) is None
    assert index.calls == 1
    # Python accepts and saturates an arbitrarily large literal step. The
    # metadata repair must leave that conversion to PyTorch.
    huge = slice(None, None, 10**100)
    x[huge]
    assert host_subscript_geometry(x, huge) is None


@pytest.mark.parametrize("as_list", [False, True])
@skipIfRefEager("checks a compile-time error, which ref mode does not raise")
def test_host_repeated_ellipsis_is_rejected_before_torch_indexing(as_list):
    @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4, 8]))
    def copy(x: torch.Tensor, as_list: hl.constexpr) -> torch.Tensor:
        if as_list:
            index = [..., ..., slice(None)]
        else:
            index = (..., ..., slice(None))
        created = x[index]
        out = torch.empty_like(created)
        for rows, columns in hl.tile(created.shape):
            out[rows, columns] = created[rows, columns]
        return out

    with cpu_render_target():
        x = torch.empty_strided((4, 3), (32, 2))
        # Repeated ellipses can pass an invalid dimension to PyTorch's slice
        # implementation, making even FakeTensor inference order-dependent.
        with pytest.raises(exc.TypeInferenceError, match="at most one ellipsis"):
            copy.bind((x, as_list))
        index = [..., ..., slice(None)] if as_list else (..., ..., slice(None))
        assert host_subscript_geometry(x, index) is None


@pytest.mark.cuda
@pytest.mark.parametrize(
    "kind,slice_", [("prefix", slice(None, 4)), ("tail", slice(4, None))]
)
def test_host_slice_native_crosses_clamp(kind, slice_):
    kernel = helion.kernel(
        _slice_copy.fn,
        static_shapes=False,
        config=helion.Config(block_sizes=[4, 8]),
    )
    for width in (3, 5, 0, 1, 4, 7, 3):
        x = torch.randn(4, width, device=DEVICE)
        torch.testing.assert_close(kernel(x, kind), x[:, slice_])


@pytest.mark.cuda
def test_host_symbolic_slice_native_changes_bounds_and_step():
    kernel = helion.kernel(
        _bounded_copy.fn,
        static_shapes=False,
        config=helion.Config(block_sizes=[4, 8]),
    )
    x = torch.randn(4, 7, device=DEVICE)
    for start, stop, step in (
        (1, 4, 1),
        (-4, 20, 2),
        (20, 30, 1),
        (-20, -2, 3),
        (1, 4, 1),
    ):
        torch.testing.assert_close(kernel(x, start, stop, step), x[:, start:stop:step])
