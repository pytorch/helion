"""Structural record proxies must not hide comparison protocol effects."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import matchesBackends
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.triton_codegen import interpret_triton_selection
from helion._testing.tunable_fragments import load_host_function
from helion.autotuner.logger import HINT_BUCKET_REFUSAL
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads compiler state, which ref mode does not build"),
]
_events: list[str] = []


@pytest.mark.parametrize("form", ["min", "max", "iterable"])
@forbid_cuda_work()
def test_host_extremum_uses_the_selected_records_length_and_fields(
    form, tmp_path, monkeypatch
):
    @helion.kernel(static_shapes=True)
    def select(x, choose: bool, operation: hl.constexpr):
        p = 0 if choose else 2
        if operation == "min":
            record = min((p, True), (1, 0, 0))
        elif operation == "max":
            record = max((p, True), (1, 0, 0))
        else:
            record = min([[p, True], [1, 0, 0]])
        out = torch.empty(len(record), device=x.device)
        first = record[0]
        last = record[-1]
        fields = torch.empty(first * 3 + last + 2, device=x.device)
        if operation == "iterable":
            extent = fields.size(0)
        else:
            extent = len(record)
        chosen = torch.empty(extent, device=x.device)
        for row in hl.tile(extent, block_size=1):
            chosen[row] = record[0] + len(record)
        return out, fields, chosen

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(select, (x, True, form))
        launches = []
        entry = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kwargs: launches.append(grid),
        )
        for choose in (True, False, True):
            record = (max if form == "max" else min)(
                (0 if choose else 2, True), (1, 0, 0)
            )
            out, fields, chosen = entry(x, choose, form)
            assert out.shape == (len(record),)
            assert fields.shape == (record[0] * 3 + record[-1] + 2,)
            assert chosen.shape == (fields if form == "iterable" else out).shape
            assert launches == [chosen.shape]
            launches.clear()
        if bound.settings.backend == "triton":
            code = bound.to_code(bound.config_spec.default_config())
            for choose in (True, False):
                record = (max if form == "max" else min)(
                    (0 if choose else 2, True), (1, 0, 0)
                )
                _, _, chosen = interpret_triton_selection(
                    code,
                    (x, choose, form),
                    tmp_path / f"{form}_{choose}.py",
                    monkeypatch,
                )
                torch.testing.assert_close(
                    chosen, torch.full_like(chosen, record[0] + len(record))
                )


@forbid_cuda_work()
def test_unpack_selected_record_uses_runtime_fields(monkeypatch, tmp_path):
    @helion.kernel(static_shapes=True)
    def select(x, choose: bool):
        p = 0 if choose else 2
        a, b, c = max((p, 1), (2, 3, 4), (5, 6, 7))
        first, *rest = min((p, True), (1, 0, 0))
        *start, last = min((p, True), (1, 0, 0))
        out = torch.empty(a, device=x.device)
        for t in hl.tile(a, block_size=1):
            out[t] = b + c + first + 2 * len(rest) + len(start) + last
        return out

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(select, (x, True))
        config = bound.config_spec.default_config()
        launches = []
        entry = load_host_function(
            bound, config, lambda fn, grid, *args, **kwargs: launches.append(grid)
        )
        for choose in (True, False):
            assert entry(x, choose).shape == (5,)
            assert launches.pop() == (5,)
            if bound.settings.backend == "triton":
                values = interpret_triton_selection(
                    bound.to_code(config),
                    (x, choose),
                    tmp_path / f"select_{choose}.py",
                    monkeypatch,
                )
                torch.testing.assert_close(
                    values, torch.full((5,), 17.0 if choose else 20.0)
                )


@forbid_cuda_work()
def test_constant_length_key_keeps_an_exact_allocation_shape():
    @helion.kernel(static_shapes=True)
    def allocate(x):
        shape = min((8,), (9, 10), key=len)
        out = torch.empty(shape, device=x.device)
        first, *rest = min((0, 2), (1, 3, 4), key=len)
        for t in hl.tile(out.size(0), block_size=1):
            out[t] = first + len(rest)
        return out

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(allocate, (x,))
        launch = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        assert launch(x).shape == (8,)


def _record_key(record):
    _events.append("key")
    return record[0]


@forbid_cuda_work()
def test_inline_record_length_reads_the_keyed_selection_once():
    @helion.kernel(static_shapes=True)
    def fill(out, choose: bool):
        p = 0 if choose else 2
        for row in hl.tile(
            len(min((p, "x"), (1, 0, 0), key=_record_key)), block_size=1
        ):
            out[row] = 1
        return out

    out = torch.empty(3)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(fill, (out, True))
        launches = []
        entry = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kwargs: launches.append(grid),
        )
        for choose in (True, False):
            _events.clear()
            entry(out, choose)
            assert launches.pop() == (2 if choose else 3,)
            assert _events == ["key", "key"]
        _events.clear()


@dataclasses.dataclass(eq=False)
class ComparisonRecord:
    x: torch.Tensor

    def __contains__(self, item):
        _events.append("contains")
        self.x.t_()
        return True

    def __eq__(self, other):
        _events.append("eq")
        self.x.t_()
        return True


def _comparison_copy(x, record, other, form: hl.constexpr):
    if form == "record_in":
        member = 0 in record
    elif form == "record_not_in":
        member = 0 not in record
    elif form == "nested_in":
        member = 0 in [record]  # noqa: FURB171 - exercise containment, not direct equality
    elif form == "sequence_eq":
        member = [record] == [other]
    elif form == "identity":
        member = record is other
    elif form == "not_identity":
        member = record is not other
    elif form == "empty_list":
        member = record in []
    elif form == "empty_tuple":
        member = record not in ()
    elif form == "different_lengths":
        member = [record] == []
    else:
        member = "value" in {"value": record}
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    for row, col in hl.tile(x.shape):
        out[row, col] = x[row, col] + 1
    return out, member


@pytest.mark.parametrize(
    "form", ["record_in", "record_not_in", "nested_in", "sequence_eq"]
)
@forbid_cuda_work()
def test_untraced_membership_and_equality_are_refused(form):
    _events.clear()
    reference_x = torch.empty(4, 8)
    record = ComparisonRecord(reference_x)
    if form == "record_in":
        assert 0 in record
    elif form == "record_not_in":
        assert not (0 not in record)
    elif form == "nested_in":
        assert 0 in [record]  # noqa: FURB171 - exercise element equality via containment
    else:
        assert [record] == [ComparisonRecord(reference_x)]
    assert _events == (["contains"] if form.startswith("record_") else ["eq"])
    assert reference_x.shape == (8, 4)
    _events.clear()
    x = torch.empty(4, 8)
    args = (x, ComparisonRecord(x), ComparisonRecord(x), form)
    kernel = helion.kernel(_comparison_copy, static_shapes=True)
    with (
        cpu_render_target(fake_device_sm_count=148),
        pytest.raises(
            helion.exc.TypeInferenceError,
            match="Host operations with custom record or container protocols",
        ),
    ):
        cpu_bind(kernel, args)
    assert not _events
    assert x.shape == (4, 8)


@pytest.mark.parametrize(
    "form,expected",
    [
        ("identity", False),
        ("not_identity", True),
        ("empty_list", False),
        ("empty_tuple", True),
        ("different_lengths", False),
        ("dict_values", True),
    ],
)
@forbid_cuda_work()
def test_proved_builtin_comparisons_do_not_invoke_record_protocols(form, expected):
    _events.clear()
    x = torch.empty(4, 8)
    args = (x, ComparisonRecord(x), ComparisonRecord(x), form)
    kernel = helion.kernel(_comparison_copy, static_shapes=True)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(kernel, args)
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        out, member = entry(*args)
    assert member is expected
    assert out.shape == x.shape == (4, 8)
    assert not _events


@forbid_cuda_work()
def test_iteration_over_a_selected_record_uses_runtime_fields():
    @helion.kernel(static_shapes=True)
    def select(x, choose: bool):
        p = 0 if choose else 2
        out = torch.empty_like(x)
        for value in max((p, 1), (2, 2, 2), (5, 5, 5)):
            out = torch.empty(value, device=x.device)
        for t in hl.tile(out.size(0), block_size=1):
            out[t] = 1
        return out

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(select, (x, True))
        launches = []
        entry = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kwargs: launches.append(grid),
        )
        for choose in (True, False):
            assert entry(x, choose).shape == (5,)
            assert launches.pop() == (5,)


def _first(record):
    return record[0] + 1


@forbid_cuda_work()
def test_plain_keys_keep_the_exact_record_even_with_symbolic_fields():
    @helion.kernel(static_shapes=True)
    def allocate(x, choose: bool):
        p = 3 if choose else 4
        a = torch.empty(min((8,), (9, 10), key=sum), device=x.device)
        b = torch.empty(min((8,), (9, p), key=_first), device=x.device)
        c = torch.empty(min((8,), (p, 2), key=len), device=x.device)
        for t in hl.tile(8, block_size=1):
            a[t] = 1
            b[t] = 2
            c[t] = 3
        return a, b, c

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(allocate, (x, True))
        launch = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        for choose in (True, False):
            assert [v.shape for v in launch(x, choose)] == [(8,)] * 3


def _lexicographic_key(record):
    return record[0], len(record)


def _proxy_sensitive_key(record):
    return 0 if type(record[0]) is int else 1


@forbid_cuda_work()
def test_non_numeric_keys_on_plain_shapes_keep_the_selected_record():
    @helion.kernel(static_shapes=True)
    def allocate(x):
        a = torch.empty(min((8,), (9, 10), key=str), device=x.device)
        b = torch.empty(min((8,), (9, 10), key=_lexicographic_key), device=x.device)
        for t in hl.tile(a.size(0), block_size=1):
            a[t] = 1
            b[t] = 1
        return a, b

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(allocate, (x,))
        launch = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        assert [v.shape for v in launch(x)] == [(8,), (8,)]


@forbid_cuda_work()
def test_numeric_keys_do_not_prove_a_choice_over_symbolic_records():
    @helion.kernel(static_shapes=True)
    def select(x, choose: bool):
        p = 0 if choose else 2
        record = min((p, 1), (1, 0, 0), key=_proxy_sensitive_key)
        out = torch.empty(len(record), device=x.device)
        for t in hl.tile(len(record), block_size=1):
            out[t] = 1
        return out

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(select, (x, True))
        launches = []
        launch = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: launches.append(grid),
        )
        for choose in (True, False):
            assert launch(x, choose).shape == (2,)
            assert launches.pop() == (2,)


@forbid_cuda_work()
def test_record_choice_changing_allocation_rank_stops_before_launch():
    @helion.kernel(static_shapes=True)
    def allocate(x, choose: bool):
        p = 2 if choose else 4
        dims = min((p,), (3, 5), key=_proxy_sensitive_key)
        out = torch.empty(dims, device=x.device)
        # The sample has two axes. Index both so this tests the rank
        # guard without requiring a dynamic full-slice reduction.
        for t in hl.tile(out.size(0)):
            out[t, 0] = 1
        return out

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(allocate, (x, True))
        launch = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda *a, **kw: pytest.fail("unexpected launch"),
        )
        with pytest.raises(RuntimeError, match="Host tensor allocation changed rank"):
            launch(x, False)


@forbid_cuda_work()
def test_factory_methods_read_the_executed_record_shape():
    @helion.kernel(static_shapes=True)
    def allocate(x, choose: bool):
        p = 3 if choose else 4
        dims = min((8,), (9, p), key=_first)
        rows = min((8, p), (9, 10, 11), key=_first)
        a = x.new_empty(dims)
        b = x.new_ones(rows)
        c = x.new_full(size=rows, fill_value=1)
        d = torch.zeros(rows, device=x.device)
        height = a.size(0)
        width = d.size(1)
        for i, j in hl.tile([height, width], block_size=[1, 1]):
            b[i, j] = c[i, j] + d[i, j]
        return a, b, c, d

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(allocate, (x, True))
        grids = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kwargs: grids.append(grid),
        )
        for flag, p in ((True, 3), (False, 4)):
            assert [t.shape for t in run(x, flag)] == [(8,), (8, p), (8, p), (8, p)]
            assert math.prod(grids.pop()) == 8 * p


@forbid_cuda_work()
def test_tensor_view_methods_use_the_selected_shape():
    @helion.kernel(static_shapes=True)
    def create(x, choose: bool):
        p = 3 if choose else 4
        dims = min((2, 4), (8, p, 1), key=_first)
        a = x.view(dims)
        b = x.reshape(dims)
        c = x[:1].expand(dims)
        result = torch.empty_like(a)
        for i, j in hl.tile(a.size(), block_size=[1, 1]):
            result[i, j] = a[i, j] + b[i, j] + c[i, j]
        return result

    x = torch.arange(8.0)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(create, (x, True))
        grids = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kwargs: grids.append(grid),
        )
        for choose in (True, False):
            assert run(x, choose).shape == (2, 4)
            assert math.prod(grids.pop()) == 8


@forbid_cuda_work()
def test_selected_reshape_can_be_a_copy_or_view_on_the_same_binding():
    @helion.kernel(static_shapes=False)
    def make(a, b, c, d, p: int):
        dims = min((p, 3, 2), (4, 2, 3), key=_first)[1:]
        # getattr produces a CallableType holding a bound tensor method.
        reshape = getattr(a, "reshape")  # noqa: B009
        first = reshape(dims)
        second = torch.Tensor.reshape(b, dims)
        third = torch.reshape(x1=c, shape=dims)
        fresh = d.new_empty(dims)
        for t in hl.tile(first.size(0), block_size=1):
            first[t, 0] = 1
            second[t, 0] = 2
            third[t, 0] = 3
            fresh[t, 0] = 4
        return first, second, third, fresh

    inputs = tuple(torch.zeros(3, 2).t() for _ in range(4))
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(make, (*inputs, 3))
        assert bound.written_arg_indices((*inputs, 3)) == {0, 1, 2}
        grids = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kwargs: grids.append(grid),
        )
        for p in (3, 5, 3):
            shape = (3, 2) if p == 3 else (2, 3)
            results = run(*inputs, p)
            assert math.prod(grids.pop()) == shape[0]
            for i, (source, dst) in enumerate(zip(inputs, results, strict=True)):
                assert dst.shape == shape
                assert (dst.untyped_storage() == source.untyped_storage()) == (
                    p == 5 and i < 3
                )


@forbid_cuda_work()
def test_equal_length_records_read_the_selected_field():
    @helion.kernel(static_shapes=True)
    def select(x, choose: bool):
        p = 0 if choose else 2
        record = min((p, 2), (1, 3), key=_proxy_sensitive_key)
        out = torch.empty(record[1], device=x.device)
        for t in hl.tile(out.size(0), block_size=1):
            out[t] = record[0]
        return out

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(select, (x, True))
        grids = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kwargs: grids.append(grid),
        )
        for choose in (True, False):
            assert run(x, choose).shape == (2,)
            assert grids.pop() == (2,)


@forbid_cuda_work()
def test_a_literal_prefix_decides_the_record_before_symbolic_fields():
    @helion.kernel(static_shapes=True)
    def access(x, choose: bool):
        p = 0 if choose else 2
        dims = min((8, 2), (9, p))
        coord = min((0, 0), (1, p))
        order = min((0, 1), (1, p))
        out = torch.empty(*dims, device=x.device)
        view = x.permute(order)
        first = x[coord]
        for t in hl.tile(out.size()):
            out[t] = view[t] + first[()]
        return out

    x = torch.arange(16.0).reshape(8, 2)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(access, (x, True))
        run = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        for choose in (True, False):
            assert run(x, choose).shape == x.shape


@forbid_cuda_work()
def test_list_tuple_conversion_preserves_a_selected_shape():
    @helion.kernel(static_shapes=True)
    def make(x, choose: bool):
        p = 3 if choose else 4
        dims = min((9, 3), (8, p), key=_first)
        a = x.new_empty(tuple(dims))
        b = torch.ones(list(dims), device=x.device)
        for i, j in hl.tile(a.size(), block_size=[1, 1]):
            a[i, j] = b[i, j] + 1
        return a

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(make, (x, True))
        launches = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kwargs: launches.append(grid),
        )
        for choose, size in ((True, 3), (False, 4)):
            assert run(x, choose).shape == (8, size)
            assert math.prod(launches.pop()) == 8 * size


@forbid_cuda_work()
def test_grid_reads_the_selected_records_actual_extents():
    @helion.kernel(static_shapes=True)
    def allocate(x, choose: bool):
        p = 3 if choose else 4
        dims = min((9, 3), (8, p), key=_first)
        for i, j in hl.tile(dims, block_size=[1, 1]):
            x[i, j] = 1
        return x

    x = torch.empty(8, 4)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(allocate, (x, True))
        launches = []
        entry = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: launches.append(grid),
        )
        for choose, columns in ((True, 3), (False, 4)):
            entry(x, choose)
            assert math.prod(launches.pop()) == 8 * columns


@forbid_cuda_work()
def test_grid_reads_the_selected_records_keyword_steps():
    @helion.kernel(static_shapes=True)
    def write(x, choose: bool):
        p = 3 if choose else 4
        steps = min((1, p), (2, 3), key=_first)
        for i, j in hl.grid((6, 7), step=steps):
            x[i, j] = 1
        return x

    x = torch.empty(6, 7)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(write, (x, True))
        launches = []
        entry = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: launches.append(grid),
        )
        for choose, step in ((True, 3), (False, 4)):
            entry(x, choose)
            assert math.prod(launches.pop()) == 6 * len(range(0, 7, step))


@forbid_cuda_work()
def test_selected_shapes_work_for_additional_factories_and_methods():
    @helion.kernel(static_shapes=False)
    def make(x, y):
        dims = max(x.shape, y.shape)
        rand = torch.rand(dims, device=x.device)
        normal = torch.randn(size=dims, device=x.device)
        empty = torch.empty_strided(dims, (8, 1), device=x.device)
        repeated = x[:1, :1].repeat(dims)
        for m, n in hl.tile(rand.size(), block_size=[1, 1]):
            empty[m, n] = rand[m, n] + normal[m, n] + repeated[m, n]
        return rand, normal, empty, repeated

    x = torch.empty(4, 5)
    y = torch.empty(3, 6)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(make, (x, y))
        launches = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: launches.append(grid),
        )
        for rows in (3, 6):
            y = torch.empty(rows, 6)
            expected = max(x.shape, y.shape)
            assert all(t.shape == expected for t in run(x, y))
            assert math.prod(launches.pop()) == math.prod(expected)


@forbid_cuda_work()
def test_filtered_shape_on_host_can_still_construct_a_tensor():
    @helion.kernel(static_shapes=False)
    def keep(x):
        lengths = x.new_tensor([s for s in x.shape if s > 1])
        out = torch.empty_like(x)
        for m, n in hl.tile(out.size()):
            out[m, n] = x[m, n]
        return lengths, out

    x = torch.empty(4, 5)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(keep, (x,))
        run = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        lengths, _ = run(x)
        torch.testing.assert_close(lengths, torch.tensor([4.0, 5.0]))


@pytest.mark.parametrize("form", ["slice", "sort", "comp"])
@forbid_cuda_work()
def test_derived_record_factory_uses_the_actual_extent(form):
    @helion.kernel(static_shapes=False)
    def create(x, y, kind: hl.constexpr):
        dims = max(x.shape, y.shape)
        if kind == "slice":
            a = x.new_zeros(dims[1:])
        elif kind == "sort":
            a = x.new_zeros(sorted(dims))
        else:
            a = x.new_zeros([s + 0 for s in dims])
        for t in hl.tile(a.size(0), block_size=1):
            if kind == "slice":
                a[t] = 1.0
            else:
                a[t, 0] = 1.0
        return a

    x, y = torch.empty(4, 5), torch.empty(3, 6)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(create, (x, y, form))
        launches = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: launches.append(grid),
        )
        for other in (y, torch.empty(6, 3)):
            dims = max(x.shape, other.shape)
            expected = (
                dims[1:]
                if form == "slice"
                else sorted(dims)
                if form == "sort"
                else dims
            )
            assert tuple(run(x, other, form).shape) == tuple(expected)
            assert math.prod(launches.pop()) == expected[0]


@forbid_cuda_work()
def test_dict_comprehension_keeps_selected_fields_distinct():
    @helion.kernel(static_shapes=False)
    def create(x, y):
        sizes = {i: max(x.shape, y.shape)[i] for i in range(2)}
        out = x.new_zeros(x.size(0))
        for t in hl.tile(sizes[0], block_size=1):
            out[t] = 1.0
        return out

    x, y = torch.empty(4, 2), torch.empty(3, 6)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(create, (x, y))
        launches = []
        run = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *a, **kw: launches.append(grid),
        )
        for cols in (2, 5):
            run(torch.empty(4, cols), y)
            assert math.prod(launches.pop()) == 4


def _load_selected_width(kernel, args, launch):
    # Both backends require a fixed width for a full-row store. A host
    # selection must not silently specialize to the first record's width.
    if matchesBackends(["pallas"]):
        with pytest.raises(helion.exc.ShapeSpecializingAllocation):
            cpu_bind(kernel, args)
        return None
    bound = cpu_bind(kernel, args)
    config = bound.config_spec.default_config()
    if matchesBackends(["metal"]):
        with pytest.raises(
            helion.exc.BackendUnsupported, match="dimension of runtime extent"
        ):
            load_host_function(bound, config, launch)
        return None
    return load_host_function(bound, config, launch)


@forbid_cuda_work()
def test_sliced_shape_uses_the_selected_reduction_width():
    @helion.kernel(static_shapes=True)
    def create(x, p: int):
        dims = min((3, 2, p), (2, 3, 0), key=_first)[:2]
        out = x.new_zeros(dims)
        for t in hl.tile(out.size(0), block_size=1):
            out[t, :] = 1
        return out

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        launches = []
        run = _load_selected_width(
            create, (x, 4), lambda fn, grid, *a, **kw: launches.append(grid)
        )
        if run is None:
            return
        # The first record would size CuTe's reduction bucket for
        # two lanes, too small even for the original call.
        assert run(x, 4).shape == (2, 3)
        assert math.prod(launches.pop()) == 2


@forbid_cuda_work()
def test_comprehension_tensor_metadata_belongs_to_each_element():
    @helion.kernel(static_shapes=True)
    def fill(x, y, field: hl.constexpr):
        if field == "size":
            values = {i: (x, y)[i][0 * i].size(0) for i in range(2)}
        else:
            values = {i: x[i * 2].storage_offset() for i in range(2)}
        first = values[0]
        out = x.new_empty(values[1])
        for t in hl.tile(values[1], block_size=1):
            out[t] = first
        return out

    with cpu_render_target(fake_device_sm_count=148):
        for field, length in (("size", 5), ("offset", 16)):
            args = (torch.empty(4, 8), torch.empty(3, 5), field)
            bound = cpu_bind(fill, args)
            launches = []
            run = load_host_function(
                bound,
                bound.config_spec.default_config(),
                lambda fn, grid, *a, record=launches, **kw: record.append(grid),
            )
            assert run(*args).numel() == math.prod(launches.pop()) == length


@forbid_cuda_work()
def test_selected_reduction_width_can_grow_on_reuse():
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def create(x, y):
        dims = max(x.shape, y.shape)[:]
        out = x.new_zeros(dims)
        for t in hl.tile(out.size(0), block_size=1):
            out[t, :] = 1
        return out

    @helion.kernel(static_shapes=True)
    def ordered(x, p: int):
        dims = min((4, 2, 2, p), (3, 2, 3, 0), key=_first)[1:3]
        out = x.new_zeros(sorted(dims))
        for t in hl.tile(out.size(0), block_size=1):
            out[t, :] = 1
        return out

    x, y = torch.empty(3, 3), torch.empty(4, 2)
    with cpu_render_target(fake_device_sm_count=148):
        for kernel, args, calls in (
            (ordered, (x, 4), [((x, 4), (2, 3))]),
            (
                create,
                (x, y),
                [
                    ((x, y), (4, 2)),
                    ((torch.empty(5, 3), y), (5, 3)),
                    ((torch.empty(6, 65), y), (6, 65)),
                ],
            ),
        ):
            run = _load_selected_width(kernel, args, lambda *a, **kw: None)
            if run is None:
                continue
            for call, shape in calls:
                assert run(*call).shape == shape


@onlyBackends(["cute"])
@forbid_cuda_work()
def test_computed_width_keeps_a_persistent_override_on_reuse():
    @helion.kernel(
        static_shapes=False,
        autotune_effort="none",
        autotune_config_overrides={"reduction_loops": [None]},
    )
    def permuted(x, order, out):
        perm = torch.argsort(order)
        g = x[perm]
        for t in hl.tile(g.size(0), block_size=1):
            out[t] = g[t, :].sum(-1)
        return out

    order = torch.arange(8).flip(0)
    out = torch.empty(8)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(permuted, (torch.empty(8, 64), order, out))
        config = bound.config_spec.default_config()
        assert config.reduction_loops == [None]
        source = bound.to_code(config)
        assert "for roffset_" not in source
        for width in (64, 1000, 3):
            x = torch.arange(8 * width, dtype=torch.float32).reshape(8, width) % 13
            run = execute_thread_program(source, (x, order, out))
            torch.testing.assert_close(run.result, x[order].sum(-1))


@onlyBackends(["cute"])
@forbid_cuda_work()
def test_sorted_shape_uses_the_selected_sample_for_a_persistent_reduction():
    @helion.kernel(static_shapes=True)
    def ordered(x, p: int):
        dims = min((4, 2, 2, p), (3, 2, 3, 0), key=_first)[1:3]
        values = x.new_ones(sorted(dims))
        out = x.new_empty(values.size(0))
        for t in hl.tile(values.size(0), block_size=1):
            out[t] = hl.reduce(torch.add, values[t, :], dim=1, other=1.0)
        return out

    args = (torch.empty(1), 4)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(ordered, args)
        assert not bound.config_spec.reduction_loops
        values = bound.host_function.local_types["values"].fake_value
        assert bound.env.size_hint(values.size(1)) == 3
        launches = []
        entry = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda fn, grid, *args, **kw: launches.append((grid, kw["block"])),
        )
        assert entry(*args).shape == (2,)
        assert launches == [((2,), (4, 1, 1))]


@onlyBackends(["cute"])
@pytest.mark.parametrize("fields", [False, True])
@forbid_cuda_work()
def test_persistent_fill_counts_only_the_selected_shapes_padding(fields):
    @helion.kernel(static_shapes=False)
    def ordered(x, y, rebuild: hl.constexpr):
        dims = max(x.shape, y.shape)
        if rebuild:
            values = x.new_ones((dims[0], dims[1]))
        else:
            values = x.new_ones(sorted(dims))
        out = x.new_empty(values.size(0))
        for t in hl.tile(values.size(0), block_size=1):
            out[t] = hl.reduce(torch.add, values[t, :], dim=1, other=1.0)
        return out

    x, y = torch.empty(4, 5), torch.empty(3, 2)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(ordered, (x, y, fields))
        source = bound.to_code(bound.config_spec.default_config())
        # The row grows past the launch's threads, then shrinks below them.
        # Each sum includes padding to its own next power of two.
        for arg in (x, torch.empty(6, 129), torch.empty(2, 4)):
            dims = max(arg.shape, y.shape)
            rows, width = dims if fields else sorted(dims)
            padded = 1 << (width - 1).bit_length()
            run = execute_thread_program(source, (arg, y, fields))
            torch.testing.assert_close(run.result, torch.full((rows,), float(padded)))


@onlyBackends(["cute"])
@pytest.mark.parametrize("form", ["record", "slice", "list", "dict"])
@forbid_cuda_work()
def test_persistent_fill_uses_the_runtime_collection_length(form):
    @helion.kernel(static_shapes=False)
    def total(x, choose: bool, kind: hl.constexpr):
        p = 0 if choose else 2
        if kind == "record":
            record = min((p, 1), (1, 0, 0))
        elif kind == "slice":
            # The four-element candidate gives the shorter slice.
            record = min((p, 1, 0, 0), (1, 0, 0))[-3:3]
        elif kind == "list":
            record = [i for i in (0, 1, 2) if i <= p + 1]
        else:
            record = {i: i for i in (0, 1, 2) if i <= p + 1}
        values = x.new_ones((2, len(record)))
        # Aliasing forces a fixed layout that must fit both slices.
        out = values[:, 0] if kind == "slice" else x.new_empty(2)
        for t in hl.tile(2, block_size=1):
            out[t] = hl.reduce(torch.add, values[t, :], dim=1, other=1.0)
        return values, out

    x = torch.empty(1)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(total, (x, True, form))
        assert not bound.config_spec.reduction_loops
        source = bound.to_code(bound.config_spec.default_config())
        for choose, width, padded in ((False, 3, 4.0), (True, 2, 2.0)):
            values, out = execute_thread_program(source, (x, choose, form)).result
            assert values.shape == (2, width)
            torch.testing.assert_close(out, torch.full((2,), padded))


@onlyBackends(["cute"])
@forbid_cuda_work()
def test_only_a_computed_width_needs_a_reduction_loop():
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def total(x, y, computed: hl.constexpr):
        if computed:
            values = x.new_zeros(max(x.shape, y.shape))
        else:
            values = x.new_zeros(x.shape)
        out = x.new_empty(values.size(0))
        for t in hl.tile(values.size(0), block_size=1):
            out[t] = values[t, :].sum(-1)
        return out

    x, y = torch.empty(8, 64), torch.empty(4, 3)
    with cpu_render_target(fake_device_sm_count=148):
        for computed, expected in ((True, 64), (False, None)):
            spec = cpu_bind(total, (x, y, computed)).config_spec
            assert spec.default_config().reduction_loops == [expected]
            given = spec.normalized_config({"reduction_loops": [16]})
            assert given.reduction_loops == [16]


@onlyBackends(["cute"])
@forbid_cuda_work()
def test_computed_stride_can_size_a_persistent_row():
    @helion.kernel(static_shapes=False)
    def reduce_stride(x, order):
        g = x[torch.argsort(order)]
        values = x.new_ones((2, g.stride(0)))
        out = x.new_empty(2)
        for row in hl.tile(2, block_size=1):
            out[row] = hl.reduce(torch.add, values[row, :], dim=1, other=1.0)
        return out

    order = torch.arange(2)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(reduce_stride, (torch.empty(2, 4), order))
        source = bound.to_code(bound.config_spec.default_config())
        run = execute_thread_program(source, (torch.empty(2, 65), order))
        torch.testing.assert_close(run.result, torch.full((2,), 128.0))


def _take_maximum(left, left_index, right, right_index):
    take_left = left > right
    return (
        torch.where(take_left, left, right),
        torch.where(take_left, left_index, right_index),
    )


@onlyBackends(["cute"])
@forbid_cuda_work()
def test_computed_row_lets_the_fill_supply_the_winning_position():
    @helion.kernel(static_shapes=False)
    def winning(x, order):
        g = x[torch.argsort(order)]
        out = x.new_empty((g.size(0), 2))
        for t in hl.tile(g.size(0), block_size=1):
            row = g[t, :]
            out[t, 0], out[t, 1] = hl.reduce(
                _take_maximum, (row, row), dim=1, other=(9.0, 17.0)
            )
        return out

    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(winning, (torch.full((2, 3), 2.0), torch.arange(2)))
        source = bound.to_code(bound.config_spec.default_config())
        # A winning fill lives past the tensor mask, but inside the bucket.
        for prefix in ("last_nan_input_", "reduced_position_input_"):
            (candidate,) = (
                line for line in source.splitlines() if line.lstrip().startswith(prefix)
            )
            assert "< _RDIM_SIZE_" in candidate


@onlyBackends(["cute"])
@forbid_cuda_work()
def test_pinned_computed_row_snapshots_the_live_lanes_once():
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def center(x, order):
        g = x[torch.argsort(order)]
        out = torch.empty_like(g)
        for row in hl.tile(g.size(0), block_size=1):
            value = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=f,f", [g[row, :]], torch.float32, False, 1
            )
            out[row, :] = value - value.sum(-1, keepdim=True)
        return out

    order = torch.arange(2)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(center, (torch.empty(2, 16), order))
        (slot,) = bound.config_spec.reduction_loops
        assert slot.pinned
        config = bound.config_spec.default_config()
        assert config.reduction_loops == [None]
        source = bound.to_code(config)
        assert source.count("_cute_inline_asm_elementwise(") == 1
        assert source.count("cutlass.range_constexpr((_RDIM_SIZE_") == 3
        (extent,) = bound._cute_reduction_extents[config]
        assert extent.extent == bound.fake_args[0].size(1)._sympy_()
        launches = []
        entry = load_host_function(
            bound, config, lambda fn, grid, *a, **kw: launches.append(a[-1])
        )
        for width in (16, 1000, 3):
            entry(torch.empty(2, width), order)
        with pytest.raises(RuntimeError, match="256 lanes") as error:
            entry(torch.empty(2, 4097), order)
        assert HINT_BUCKET_REFUSAL in str(error.value)
        with pytest.raises(RuntimeError, match="256 lanes") as error:
            entry(torch.empty(2, 8193), order)
        assert HINT_BUCKET_REFUSAL not in str(error.value)
        assert launches == [16, 1024, 4]

        wide = cpu_bind(center, (torch.empty(2, 64), order))
        config = wide.config_spec.default_config()
        wide.to_code(config)
        assert not wide._cute_reduction_extents[config]


@onlyBackends(["cute"])
@pytest.mark.parametrize("form", ["alias", "gram", "dot"])
@forbid_cuda_work()
def test_computed_row_with_a_fixed_layout_keeps_its_input_bucket(form):
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def total(x, order):
        g = x[torch.argsort(order)]
        for t in hl.tile(g.size(0), block_size=1):
            x[t, 0] = hl.reduce(torch.add, g[t, :], dim=1, other=1.0)
        return x

    @helion.kernel(static_shapes=False, autotune_effort="none")
    def gram(x, order):
        g = x[torch.argsort(order)]
        out = x.new_empty(g.size(0), g.size(0))
        for i, j in hl.tile(out.shape, block_size=[1, 1]):
            out[i, j] = g[i, :] @ g[j, :].T
        return out

    @helion.kernel(
        static_shapes=False, autotune_config_overrides={"reduction_loops": [None]}
    )
    def dot(x, order):
        g = x[torch.argsort(order)]
        out = x.new_empty(g.size(0), g.size(0))
        for i, j in hl.tile(out.shape, block_size=[1, 1]):
            out[i, j] = hl.dot(g[i, :], g[j, :].T)
        return out

    order = torch.arange(2)
    with cpu_render_target(fake_device_sm_count=148):
        kernel = {"alias": total, "gram": gram, "dot": dot}[form]
        bound = cpu_bind(kernel, (torch.empty(2, 16), order))
        config = bound.config_spec.default_config()
        source = bound.to_code(config)
        # A possible alias prevents splitting the reduction into several
        # sweeps. A matmul has its own K fold. Retain the fixed layout
        # and key the input size behind its hint in both cases.
        (extent,) = bound._cute_reduction_extents[config]
        assert extent.extent == bound.fake_args[0].size(1)._sympy_()
        x = torch.full((2, 3), 2.0)
        run = execute_thread_program(source, (x, order))
        if form == "alias":
            torch.testing.assert_close(run.result[:, 0], torch.full((2,), 7.0))
        else:
            torch.testing.assert_close(run.result, x @ x.T)
        with pytest.raises(RuntimeError, match="fixed layout"):
            execute_thread_program(source, (torch.empty(2, 64), order))

        # A new binding at that width has to compute the full dot.
        if form == "dot":
            wider = torch.ones(2, 64)
            rebound = cpu_bind(kernel, (wider, order))
            run = execute_thread_program(
                rebound.to_code(rebound.config_spec.default_config()), (wider, order)
            )
            torch.testing.assert_close(run.result, wider @ wider.T)


@onlyBackends(["cute"])
@forbid_cuda_work()
def test_fixed_layout_retry_reconsiders_the_scan_direction():
    from helion._compiler.cute.kernel_generators import CuteRegeneration
    from helion._compiler.cute.kernel_generators import FragmentLayoutDeclined
    from helion._compiler.cute.lane_loops.row_copies import LanesTurned
    from helion._compiler.cute.state import cute_env_state

    @helion.kernel(static_shapes=False)
    def total(x):
        out = x.new_empty(x.size(0))
        for t in hl.tile(x.size(0), block_size=1):
            out[t] = x[t, :].sum(dim=1)
        return out

    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(total, (torch.ones(4, 16),))
        config = bound.config_spec.default_config()
        policy = CuteRegeneration()
        state = cute_env_state(bound.env)
        with bound.env, policy.scope():
            # The retry can change which loop owns the row. A reverse
            # scan needs to be able to turn it again under the new layout.
            state.runtime_reduction_lanes = True
            turn = LanesTurned({(0, 0)})
            assert policy.repair(turn, config, caller_graphs=False) is config
            assert state.turned_lane_loops == turn.loops
            refused = FragmentLayoutDeclined("aliasing write")
            assert policy.repair(refused, config, caller_graphs=False) is config
            assert not state.turned_lane_loops
            assert state.runtime_reduction_lanes is False
            assert policy.repair(turn, config, caller_graphs=False) is config
        assert not state.turned_lane_loops
        assert state.runtime_reduction_lanes is None


@onlyBackends(["cute"])
@pytest.mark.parametrize("packed", [False, True])
@forbid_cuda_work()
def test_computed_alias_retries_after_a_fragment_decline(packed, monkeypatch):
    @helion.kernel(static_shapes=False)
    def total(x, order):
        g = x[torch.argsort(order)]
        for t in hl.tile(4, block_size=1):
            x[t, 0] = hl.reduce(torch.add, g[t, :], dim=1, other=1.0)
        return x

    with cpu_render_target(fake_device_sm_count=148):
        x, order = torch.full((4, 16), 2.0), torch.arange(4)
        bound = cpu_bind(total, (x, order))
        backend = bound.env.backend
        explain = backend.explain_root_failure
        refusals = []

        def declined(codegen, error):
            # Model an earlier optional fragment owner declining this root.
            # The scalar lowering must still get its normal retry.
            plans = codegen.device_function.cute_state.root_plans
            if packed:
                plans.fragment_packed_decline = True
            else:
                plans.fragment_capacity_decline = (262144, 232448)
            refusals.append(error)
            return explain(codegen, error)

        monkeypatch.setattr(backend, "explain_root_failure", declined)
        config = dict(bound.config_spec.default_config())
        if packed:
            config.update(pid_type="flat", cute_tiles_per_block=2)
        source = bound.to_code(helion.Config.from_dict(config))
        (refusal,) = refusals
        assert "potentially aliasing write" in str(refusal)
        run = execute_thread_program(source, (x, order))
        torch.testing.assert_close(run.result[:, 0], torch.full((4,), 32.0))


@onlyBackends(["cute"])
@pytest.mark.parametrize("sliced", [False, True])
@forbid_cuda_work()
def test_computed_scan_keys_the_input_width_through_a_second_selection(sliced):
    @helion.kernel(static_shapes=False)
    def scan(x, a, b, trim: hl.constexpr):
        g = x[torch.argsort(a)]
        selected = g[torch.argsort(b)]
        if trim:
            h = selected[:, 1:]
        else:
            h = selected
        out = torch.empty_like(h)
        for t in hl.tile(h.size(0), block_size=1):
            out[t, :] = torch.cumsum(h[t, :], dim=1)
        return out

    with cpu_render_target(fake_device_sm_count=148):
        a = torch.arange(4)
        bound = cpu_bind(scan, (torch.ones(4, 64), a, a.flip(0), sliced))
        config = bound.config_spec.default_config()
        bound.to_code(config)
        (extent,) = bound._cute_reduction_extents[config]
        width = bound.fake_args[0].size(1)._sympy_()
        assert extent.symbols == (width,)
        assert extent.extent.xreplace({width: 200}) == 200 - int(sliced)
