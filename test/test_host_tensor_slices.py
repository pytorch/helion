from __future__ import annotations

import ast
from dataclasses import dataclass
import re

import pytest
import sympy
import torch

import helion
from helion import exc
from helion._compiler._dynamo.variables import infer_output_spec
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
        for r, t in hl.tile(x.shape):
            x[r, t] += 1
        return rows

    @helion.kernel(static_shapes=False)
    def starred(x, idx, record):
        kept = [*record]
        rows = x[idx]
        for r, t in hl.tile(x.shape):
            x[r, t] += 1
        return rows, kept

    x = torch.empty(4, 8)
    idx = torch.tensor([1])
    with cpu_render_target():
        for kernel, args, changed in (
            (
                unrolled,
                (x, torch.tensor([[0], [1]]), 0),
                (x, torch.tensor([[0], [1]]), 1),
            ),
            (
                starred,
                (x, idx, _SqueezingIndexRecord(idx)),
                (x, idx, _SqueezingIndexRecord(idx)),
            ),
        ):
            bound = kernel.bind(args)
            launches = []
            host = load_host_function(
                bound,
                bound.config_spec.default_config(),
                lambda *a, records=launches, **kw: records.append(a),
            )
            with pytest.raises(
                RuntimeError, match="Host tensor subscript changed rank"
            ):
                host(*changed)
            assert not launches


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
@pytest.mark.parametrize("method", ["helper", "native", "selection"])
def test_host_effect_does_not_admit_a_tensor_as_an_unchanged_index(method):
    @helion.kernel(static_shapes=False)
    def select(x, idx, other, choose: bool, n: int, method: hl.constexpr):
        if method == "selection":
            selected = idx if choose else other
            selected.squeeze_(n)
        elif method == "native":
            idx.squeeze_(n)
        else:
            _squeeze_index_when(idx, n)
        row = x[idx]
        out = torch.empty(row.dim(), device=x.device)
        for t in hl.tile(out.numel(), block_size=1):
            out[t] = 1
        return out

    idx = torch.tensor([[0], [1]]) if method != "helper" else torch.tensor([1])
    x = torch.empty(4, 8)
    with cpu_render_target():
        bound = select.bind((x, idx, idx.clone(), True, 0, method))
        launches = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda kernel, grid, *a, **kw: launches.append(grid),
        )
        assert (
            host(x, idx.clone(), idx.clone(), True, 0, method).numel() == idx.ndim + 1
        )
        assert launches.pop() == (idx.ndim + 1,)
        with pytest.raises(RuntimeError, match="Host tensor subscript changed rank"):
            host(x, idx.clone(), idx.clone(), True, 1, method)
        assert not launches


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


@skipIfRefEager("checks static output shape inference for host views")
@pytest.mark.parametrize("form", ["module", "name", "tuple"])
def test_host_newaxis_keeps_the_static_output_size(form):
    @helion.kernel(static_shapes=True)
    def copy(x, kind: hl.constexpr):
        axis = None
        dots = ...
        alias = torch.newaxis
        key = (dots, alias)
        if kind == "module":
            view = x[:, torch.newaxis]
        elif kind == "name":
            view = x[:, axis]
        else:
            view = x[key]
        out = torch.empty(view.size(0), device=x.device)
        for t in hl.tile(view.size(0), block_size=4):
            out[t] = view[t, 0]
        return out

    with cpu_render_target():
        spec = infer_output_spec(copy, (torch.arange(4.0), form))
        assert spec["leaf_specs"][0]["shape"] == [4]


@skipIfRefEager("checks host view geometry inside a nested function")
def test_host_helper_newaxis_preserves_view_geometry():
    @helion.kernel(static_shapes=False)
    def copy(x):
        def expand(dim):
            dots = ...
            return x[1:, dim, dots]

        created = expand(torch.newaxis)
        out = torch.empty_like(created)
        for tile in hl.tile(created.shape):
            out[tile] = created[tile]
        return out

    with cpu_render_target():
        x = torch.empty_strided((4, 3), (10, 2))
        bound = copy.bind((x,))
        _assert_traced_geometry(bound, (x,), x[1:, None, ...], layout=True)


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


@skipIfRefEager("checks both the host view and the root header")
def test_computed_host_tuple_selects_one_row():
    @helion.kernel(static_shapes=False)
    def select(x, choose: bool):
        coordinate = (0,) if choose else (-1,)
        row = x[coordinate]
        out = torch.empty(row.size(0), device=x.device)
        for t in hl.tile(x[coordinate].size(0), block_size=1):
            out[t] = row[t]
        return row, out

    with cpu_render_target():
        x = torch.arange(32).reshape(4, 8)
        bound = select.bind((x, True))
        launches = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: launches.append(grid),
        )
        for choose in (True, False):
            row, out = host(x, choose)
            assert row.untyped_storage() is x.untyped_storage()
            torch.testing.assert_close(row, x[0 if choose else -1])
            assert launches.pop() == out.shape == (8,)


def _chosen_indices(choose):
    return [1, 2] if choose else [0]


@skipIfRefEager("checks call results and selected coordinates")
def test_computed_host_keys_replay_actual_geometry():
    @helion.kernel(static_shapes=True)
    def select(x, choose: int, at: int):
        coords = ((0,), (2,))
        selected = x[coords[at]]
        rows = x[_chosen_indices(choose)]
        out = torch.empty_like(rows)
        for i, j in hl.tile(rows.size(), block_size=[1, 1]):
            out[i, j] = rows[i, j] + selected[j]
        return selected, rows, out

    x = torch.arange(32).reshape(4, 8)
    with cpu_render_target():
        bound = select.bind((x, 1, 1))
        launches = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: launches.append(grid),
        )
        for choose in (True, False):
            row, rows, out = host(x, int(choose), int(choose))
            torch.testing.assert_close(row, x[2 if choose else 0])
            assert row.untyped_storage() is x.untyped_storage()
            torch.testing.assert_close(rows, x[_chosen_indices(choose)])
            assert rows.untyped_storage() is not x.untyped_storage()
            assert rows.size() == out.size()
            expected_grid = (
                tuple(rows.shape)
                if bound.settings.backend == "pallas"
                else (rows.numel(),)
            )
            assert launches.pop() == expected_grid


@skipIfRefEager("checks that a Python bool index inserts an axis")
def test_computed_host_bool_index_preserves_the_mask_dimension():
    @helion.kernel(static_shapes=True)
    def select(x, keep: bool):
        selected = x[keep]
        out = torch.empty(selected.numel() + 1, device=x.device)
        for tile in hl.tile(out.size(0), block_size=1):
            out[tile] = selected.dim()
        return selected, out

    x = torch.arange(8).reshape(2, 4)
    with cpu_render_target():
        bound = select.bind((x, True))
        grids = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: grids.append(grid),
        )
        for keep in (False, True):
            selected, out = host(x, keep)
            torch.testing.assert_close(selected, x[keep])
            assert grids.pop() == out.shape == (x[keep].numel() + 1,)


@skipIfRefEager("checks rank at the point of indexing, before a metadata change")
def test_computed_host_view_can_change_rank_after_selection():
    @helion.kernel(static_shapes=True)
    def select(x, at: int):
        choices = ((0,), (1,))
        row = x[choices[at]]
        row.unsqueeze_(0)
        out = torch.empty(row.size(1), device=x.device)
        for tile in hl.tile(out.size(0), block_size=1):
            out[tile] = 1
        return row, out

    x = torch.arange(8).reshape(2, 4)
    with cpu_render_target():
        bound = select.bind((x, 1))
        grids = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: grids.append(grid),
        )
        for at in (1, 0):
            row, out = host(x, at)
            torch.testing.assert_close(row, x[at : at + 1])
            assert grids.pop() == out.shape == (4,)


@skipIfRefEager("checks captured host tensor metadata in a root header")
@pytest.mark.parametrize("inline", [False, True])
def test_computed_host_key_in_root_header_observes_storage_offset(inline):
    @helion.kernel(static_shapes=True)
    def from_condition(x, at: int):
        out = torch.empty(x.numel(), device=x.device)
        for tile in hl.tile(
            x[(-1,) if at else (0,)].storage_offset() + 1, block_size=1
        ):
            out[tile] = 1
        return out

    @helion.kernel(static_shapes=True)
    def from_container(x, at: int):
        coordinates = ((0,), (-1,))
        out = torch.empty(x.numel(), device=x.device)
        for tile in hl.tile(x[coordinates[at]].storage_offset() + 1, block_size=1):
            out[tile] = 1
        return out

    x = torch.empty(4, 8)
    with cpu_render_target():
        select = from_condition if inline else from_container
        bound = select.bind((x, 1))
        grids = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: grids.append(grid),
        )
        for at in (0, 1):
            host(x, at)
            assert grids.pop() == (x[-at].storage_offset() + 1,)


@skipIfRefEager("checks the same host diagnostics as a rank-one source")
@pytest.mark.parametrize("mask", [True, False])
def test_short_data_dependent_index_is_refused_at_the_host_subscript(mask):
    @helion.kernel(static_shapes=True)
    def select(x, index):
        created = x[index]
        for tile in hl.tile(x.size(1)):
            x[0, tile] += 1
        return created

    index = torch.tensor([True, False]) if mask else torch.tensor(0)
    error = exc.DataDependentOutputShapeNotSupported if mask else exc.TypeInferenceError
    match = "Boolean mask indexing" if mask else "depends on a value"
    with cpu_render_target(), pytest.raises(error, match=match):
        select.bind((torch.empty(2, 4), index))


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


def _lone_index_host(x: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
    """One host-code subscript of a three-dimensional ``x`` that leaves dims
    of ``x`` without an index: a single key, or a tuple with an ``...``,
    among them tuples with an entry that indexes no dim (a bool, a None by
    another name) or that runs code; the device loop only copies the
    result."""
    nothing = None
    flag = True
    dots = ...
    counter = x.clone()

    def first_row(row):
        def unused(value):
            value.add_(0)

        return row

    def increment():
        counter.add_(1)
        return ...

    if kind == "integer":
        created = x[1]
    elif kind == "new_axis":
        created = x[None]
    elif kind == "ellipsis":
        created = x[...]
    elif kind == "literal_tuple":
        created = x[-1, ..., 1:]
    elif kind == "ellipsis_bool":
        created = x[..., True]
    elif kind == "ellipsis_bool_name":
        created = x[..., flag, 0]
    elif kind == "ellipsis_none_name":
        created = x[..., nothing, 0]
    elif kind == "ellipsis_name":
        created = x[dots, 0]
    elif kind == "starred":
        pair = (1, 0)
        created = x[(*pair,)]
    elif kind == "slice_binds_entry_reads":
        created = x[: (bound := 2), bound]
    elif kind == "entry_binds_slice_reads":
        bound = 0
        created = x[(bound := bound + 1), :bound]
    elif kind == "entry_calls_a_function":
        created = x[first_row(1), ...]
    elif kind == "entry_with_an_effect":
        created = counter[increment(), 0]
    elif kind == "entry_binds_an_ellipsis":
        created = x[(every := ...), 0]
        created = created + x[every, 1]
    elif kind == "list":
        created = x[[2, 0]]
    else:
        created = x.clone()
        if kind == "store_integer":
            created[1] = 1.5
        elif kind == "store_ellipsis":
            created[...] = 1.5
        elif kind == "store_ellipsis_none_name":
            created[..., nothing, 0] = 1.5
    flat = created.reshape(-1)
    out = torch.empty_like(flat)
    for tile in hl.tile(flat.size(0)):
        out[tile] = flat[tile]
    return out


def _branch_of_kind(code: str, kind: str) -> list[str]:
    """The statements of the branch that ``_lone_index_host`` takes for
    ``kind``, as the generated wrapper has them; the other branches are in
    the wrapper as the kernel writes them."""
    statements = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            sides = [node.test.left, *node.test.comparators]
            if all(
                isinstance(side, ast.Constant) and side.value == kind for side in sides
            ):
                for statement in node.body:
                    # Compare the exact indexing expression, looking
                    # through the rank check on a computed tuple.
                    if (
                        isinstance(statement, ast.Assign)
                        and isinstance(statement.value, ast.NamedExpr)
                        and isinstance(call := statement.value.value, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == "_helion_check_rank"
                    ):
                        statement.value = call.args[0]
                    statements.append(ast.unparse(statement))
    return statements


def _lone_index_expected(x: torch.Tensor, kind: str):
    loads = {
        "integer": lambda: x[1],
        "new_axis": lambda: x[None],
        "ellipsis": lambda: x,
        "literal_tuple": lambda: x[-1, :, 1:],
        "ellipsis_bool": lambda: x[..., True],
        "ellipsis_bool_name": lambda: x[..., True, 0],
        "ellipsis_none_name": lambda: x[..., None, 0],
        "ellipsis_name": lambda: x[..., 0],
        "starred": lambda: x[1, 0],
        "slice_binds_entry_reads": lambda: x[:2, 2],
        "entry_binds_slice_reads": lambda: x[1, :1],
        "entry_calls_a_function": lambda: x[1],
        "entry_with_an_effect": lambda: (x + 1)[..., 0],
        "entry_binds_an_ellipsis": lambda: x[..., 0] + x[..., 1],
        "list": lambda: x[[2, 0]],
    }
    if kind in loads:
        return loads[kind]()
    expected = x.clone()
    if kind == "store_integer":
        expected[1] = 1.5
    elif kind == "store_ellipsis":
        expected[...] = 1.5
    elif kind == "store_ellipsis_none_name":
        expected[..., None, 0] = 1.5
    return expected


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_host_lone_index_leaves_dims_without_one():
    """A host-code subscript that leaves dims of the tensor without an index
    compiles, and the generated wrapper indexes as PyTorch does.  The rewrite
    into the form with an entry for every dim reads the syntax only.  A tuple
    of slices and literals gets its ``...`` written out and its missing dims
    added, a literal bool taking none.  A tuple with any other entry stays
    as written, whole: the value of a name or a call decides what it indexes
    (a None, a bool, an ``...``, ``*entries``), and its code has to run where
    it stands (a ``:=`` that another entry reads, a call with an effect).  A
    lone key always stays as written."""
    kernel = helion.kernel(
        _lone_index_host,
        static_shapes=True,
        config=helion.Config(block_sizes=[8]),
        ignore_warnings=[exc.TensorOperationInWrapper],
    )
    x = torch.arange(24.0).reshape(4, 3, 2)
    # The statement in the generated wrapper, in the branch of the kind;
    # None where only the result is checked (two texts depend on the Python
    # version's unparser).
    kinds = {
        "integer": "created = x[1]",
        "new_axis": "created = x[None]",
        "ellipsis": "created = x[...]",
        "literal_tuple": "created = x[-1, :, 1:]",
        "ellipsis_bool": "created = x[:, :, :, True]",
        "ellipsis_bool_name": "created = x[..., flag, 0]",
        "ellipsis_none_name": "created = x[..., nothing, 0]",
        "ellipsis_name": "created = x[dots, 0]",
        "starred": None,
        "slice_binds_entry_reads": "created = x[:(bound := 2), bound]",
        "entry_binds_slice_reads": None,
        "entry_calls_a_function": "created = x[first_row(1), ...]",
        "entry_with_an_effect": "created = counter[increment(), 0]",
        "entry_binds_an_ellipsis": "created = x[(every := ...), 0]",
        "list": "created = x[[2, 0]]",
        "store_integer": "created[1] = 1.5",
        "store_ellipsis": "created[...] = 1.5",
        "store_ellipsis_none_name": "created[..., nothing, 0] = 1.5",
    }
    with cpu_render_target():
        for kind, statement in kinds.items():
            expected = _lone_index_expected(x, kind)
            bound = kernel.bind((x, kind))
            created = bound.host_function.local_types["created"].fake_value
            assert tuple(created.shape) == expected.shape, kind
            config = bound.config_spec.default_config()
            if statement is not None:
                written = _branch_of_kind(bound.to_code(config), kind)
                assert statement in written, (kind, written)
            launches = []
            host = load_host_function(
                bound,
                config,
                lambda *args, records=launches, **kwargs: records.append(args),
            )
            host(x, kind)
            (launch,) = launches
            # The wrapper hands the device kernel what PyTorch indexed.
            assert any(
                isinstance(arg, torch.Tensor)
                and arg.shape == (expected.numel(),)
                and torch.equal(arg, expected.reshape(-1))
                for arg in launch
            ), kind


@pytest.mark.parametrize("ellipsis", [False, True])
@skipIfRefEager("checks a compile-time error, which ref mode does not raise")
def test_host_subscript_with_too_many_indices_is_refused(ellipsis):
    """PyTorch's refusal of a host subscript is the kernel's error, with or
    without an ``...`` in the index."""

    @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[8]))
    def copy(x: torch.Tensor, ellipsis: hl.constexpr) -> torch.Tensor:
        if ellipsis:
            created = x[..., 0, 0, 0]
        else:
            created = x[0, 0, 0]
        out = torch.empty_like(created)
        for tile in hl.tile(created.size(0)):
            out[tile] = created[tile]
        return out

    with (
        cpu_render_target(),
        pytest.raises(exc.TypeInferenceError, match="too many indices"),
    ):
        copy.bind((torch.empty(4, 3), ellipsis))


# What PyTorch refuses in a host subscript, by what the kernel wrote: an index
# outside the tensor (read, counted from the end, assigned, a size), a float
# as the index, a mask of another shape, a float tensor as the index and a
# slice of a 0-dim tensor.  PyTorch raises RuntimeError for the last, and for
# the float tensor in some of its versions; the kernel's error is the same.
_REFUSED_BY_PYTORCH = {
    "outside": "index 100 is out of bounds",
    "from_the_end": "index -5 is out of bounds",
    "assigned": "index 100 is out of bounds",
    "size": "index 4 is out of bounds",
    "float": "only integers, slices",
    "mask": "shape of the mask",
    "float_tensor": "tensors used as indices must be long",
    "slice_of_0_dim": "slice() cannot be applied to a 0-dim tensor",
}


@pytest.mark.parametrize("form", list(_REFUSED_BY_PYTORCH))
@skipIfRefEager("checks a compile-time error, which ref mode does not raise")
def test_host_subscript_that_pytorch_refuses_is_the_kernels_error(form):
    """PyTorch's refusal of a host subscript is the kernel's error, in
    PyTorch's words and with the subscript; it was an internal error."""

    @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
    def copy(x: torch.Tensor, y: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
        if form == "outside":
            created = x[100]
        elif form == "from_the_end":
            created = x[-5]
        elif form == "assigned":
            x[100] = 0
            created = x
        elif form == "size":
            created = x[x.size(0)]
        elif form == "float":
            created = x[1.5]
        elif form == "mask":
            created = x[y > 0]
        elif form == "float_tensor":
            created = x[y]
        else:
            created = y[0][1:]
        out = torch.empty_like(created)
        for tile in hl.tile(created.size(0)):
            out[tile] = created[tile]
        return out

    with (
        cpu_render_target(),
        pytest.raises(
            exc.TypeInferenceError, match=re.escape(_REFUSED_BY_PYTORCH[form])
        ) as refusal,
    ):
        copy.bind((torch.empty(4), torch.empty(3), form))
    assert "(subscript of TensorType(" in str(refusal.value)


@pytest.mark.parametrize("whole", [False, True])
@skipIfRefEager("checks a compile-time error, which ref mode does not raise")
def test_starred_entry_in_a_device_subscript_is_refused(whole):
    """A device subscript takes no starred entry.  One that is the whole
    index was counted as the index of one dim, given a slice for the dim
    that seemed to lack one, and failed inside the compiler."""

    @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2]))
    def copy(x: torch.Tensor, whole: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            if whole:
                entries = (tile, 1)
                out[tile, 1] = x[(*entries,)]
            else:
                rest = (1,)
                out[tile, 1] = x[(tile, *rest)]
        return out

    with (
        cpu_render_target(),
        pytest.raises(exc.StatementNotSupported, match="Starred"),
    ):
        copy.bind((torch.empty(4, 3), whole))


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_helper_lone_index_on_device_compiles():
    """A helper defined in host code and called in the device loop, whose
    subscript gets its missing dims there: the host statements, the helper's
    definition among them, are walked again when the kernel is lowered."""

    @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2]))
    def copy_rows(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)

        def rows(source, tile):
            return source[tile]

        for tile in hl.tile(x.size(0)):
            out[tile] = rows(x, tile)
        return out

    x = torch.arange(12.0).reshape(4, 3)
    with cpu_render_target():
        bound = copy_rows.bind((x,))
        launches = []
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda *args, records=launches, **kwargs: records.append(args),
        )
        assert host(x).shape == x.shape
        assert launches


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


@skipIfRefEager("checks the scope of a host temporary")
@pytest.mark.parametrize("nested", [True, False])
def test_computed_host_index_must_be_visible_to_the_launch(nested):
    @helion.kernel(static_shapes=True)
    def pick_row(x, choose: bool, use_function: hl.constexpr):
        def pick(i):
            return x[i]

        if use_function:
            row = pick(0 if choose else 1)
            out = torch.empty_like(row)
        else:
            dims = [d + 0 for d in x[0 if choose else 1].shape]
            out = torch.empty(dims, device=x.device)
        for t in hl.tile(out.size(0)):
            out[t] = 1.0
        return out

    with cpu_render_target():
        x = torch.ones(2, 4)
        bound = pick_row.bind((x, True, nested))
        if nested:
            with pytest.raises(exc.TypeInferenceError, match="outer function"):
                bound.to_code(bound.config_spec.default_config())
        else:
            # Only the shape is used. The choice changes the storage
            # offset, which no launch argument needs to read.
            entry = load_host_function(
                bound, bound.config_spec.default_config(), lambda *a, **kw: None
            )
            for choose in (True, False):
                assert entry(x, choose, nested).shape == (4,)


@skipIfRefEager("checks host subscript typing")
def test_constant_inline_index_needs_no_nested_temporary():
    @helion.kernel(static_shapes=True)
    def pick_row(x, choose: hl.constexpr):
        def pick():
            return x[0 if choose else 1]

        row = pick()
        dims = [d + 0 for d in x[0 if choose else 1].shape]
        out = torch.empty(dims, device=x.device)
        for t in hl.tile(row.size(0)):
            out[t] = row[t]
        return out

    with cpu_render_target():
        pick_row.bind((torch.ones(2, 4), True))


@skipIfRefEager("executes the generated wrapper")
def test_host_only_nested_subscript_needs_no_launch_observation():
    @helion.kernel(static_shapes=True)
    def select(x):
        def take(rows):
            return x[rows]

        picked = take([0, 2])
        out = torch.empty_like(x)
        for t in hl.tile(x.size()):
            out[t] = x[t] + 1
        return picked, out

    x = torch.arange(32.0).reshape(4, 8)
    with cpu_render_target():
        bound = select.bind((x,))
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        picked, _ = entry(x)
        torch.testing.assert_close(picked, x[[0, 2]])


def _integer_or_axis(choose):
    return 0 if choose else None


@skipIfRefEager("checks the wrapper's rank guard")
def test_computed_tuple_entry_checks_its_rank():
    @helion.kernel(static_shapes=True)
    def select(x, choose: int):
        row = x[_integer_or_axis(choose), :]
        out = torch.empty_like(x)
        for t in hl.tile(x.size()):
            out[t] = x[t] + 1
        return row, out

    x = torch.arange(32.0).reshape(4, 8)
    with cpu_render_target():
        bound = select.bind((x, 1))
        run = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        assert run(x, 1)[0].shape == (8,)
        with pytest.raises(RuntimeError, match="subscript changed rank"):
            run(x, 0)


@skipIfRefEager("checks a sampled None both as an axis and as a slice bound")
def test_host_newaxis_keeps_computed_keys_dynamic():
    @helion.kernel(static_shapes=True)
    def select(x, choose: int, stop: int):
        axis = _integer_or_axis(choose)
        view = x[..., axis, torch.newaxis]
        rows = x[: _integer_or_axis(stop), torch.newaxis]
        out = torch.empty(rows.size(0) + 1, device=x.device)
        for t in hl.tile(rows.size(0) + 1, block_size=1):
            out[t] = 1
        return view, out

    x = torch.arange(4.0)
    with cpu_render_target():
        bound = select.bind((x, 0, 0))
        grids = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: grids.append(grid),
        )
        for stop in (0, 1):
            view, out = run(x, 0, stop)
            assert view.shape == (4, 1, 1)
            assert grids.pop() == out.shape == (1 if stop else 5,)
        with pytest.raises(RuntimeError, match="subscript changed rank"):
            run(x, 1, 0)


def _full_or_short(flag):
    return (0, 1) if flag else (0,)


@skipIfRefEager("checks input layout stability")
@pytest.mark.parametrize("starred", [False, True])
def test_computed_key_changing_from_a_full_rank_index_requires_a_guard(starred):
    @helion.kernel(static_shapes=True)
    def select(x, choose: int, expand: hl.constexpr):
        if expand:
            row = x[(*_full_or_short(choose),)]
        else:
            row = x[_full_or_short(choose)]
        out = torch.empty_like(x)
        for t in hl.tile(x.size()):
            out[t] = x[t] + 1
        return row, out

    x = torch.arange(32.0).reshape(4, 8)
    with cpu_render_target():
        bound = select.bind((x, 1, starred))
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        row, _ = entry(x, 1, starred)
        torch.testing.assert_close(row, x[0, 1])
        with pytest.raises(RuntimeError, match="subscript changed rank"):
            entry(x, 0, starred)


@skipIfRefEager("checks the scope of a host temporary")
@pytest.mark.parametrize("mixed", [False, True])
def test_computed_keys_in_a_dict_cannot_share_the_last_read(mixed):
    @helion.kernel(static_shapes=True)
    def pick(x, y, different_rank: hl.constexpr):
        if different_rank:
            rows = {i: (x, y)[i][i] for i in range(2)}
        else:
            rows = {i: x[i * 2] for i in range(2)}
        out = torch.empty_like(y)
        for t in hl.tile(out.size(0)):
            out[t] = rows[0][t]
        return out

    with cpu_render_target():
        args = (torch.arange(32.0).reshape(4, 8), torch.ones(8), mixed)
        if mixed:
            with pytest.raises(exc.TracedArgNotSupported, match="rank"):
                pick.bind(args)
        else:
            bound = pick.bind(args)
            arguments = []
            run = load_host_function(
                bound,
                bound.config_spec.default_config(),
                lambda fn, grid, *a, **kw: arguments.extend(a),
            )
            run(*args)
            # This is the address passed to the kernel, not the last
            # temporary assigned while Python constructs the dictionary.
            pointers = {a.data_ptr() for a in arguments if isinstance(a, torch.Tensor)}
            assert args[0][0].data_ptr() in pointers
            assert args[0][2].data_ptr() not in pointers


@skipIfRefEager("executes the generated wrapper")
def test_nested_comprehension_with_only_host_consumers():
    @helion.kernel(static_shapes=True)
    def read(x, w):
        def inner():
            return sum(w[i] for i in range(2))

        scale = sum(w[i] for i in range(2))
        also = inner()
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0)):
            out[t] = x[t]
        return scale, also, out

    args = torch.arange(8.0), torch.tensor([2.0, 3.0])
    with cpu_render_target():
        bound = read.bind(args)
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        a, b, _ = entry(*args)
        assert a == b == 5
