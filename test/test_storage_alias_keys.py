"""Bound kernels keyed by argument overlap on Triton and Gluon.

Their barrier walks order accesses through tensor arguments that overlap at
runtime as accesses of one storage (``Backend.orders_overlapping_inputs``),
so the cache key partitions tensor arguments by overlap: a call passing a
view of another argument's elements gets its own binding.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.fake_tensor import unset_fake_temporarily

import helion
from helion import _storage
from helion._compat import gluon_api_available
from helion._compiler.compile_environment import CompileEnvironment
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessTritonBarriers
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.triton_codegen import gluon_cpu_codegen
from helion._utils import _compiled_guard_source
from helion.autotuner.kernel_args import _clone_args
import helion.language as hl
from helion.runtime.kernel import _input_tensor_aliases
from helion.runtime.kernel import _make_prepared_arg_guard
from helion.runtime.settings import _get_backend

pytestmark = pytest.mark.cpu_only


def _store_then_load_argument(scratch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(scratch)
    for tile_m in hl.tile(scratch.size(0)):
        scratch[tile_m, :] = scratch[tile_m, :] * 2.0
        half = hl.arange(64)
        out[tile_m, half] = x[tile_m, half + 64]
        out[tile_m, half + 64] = x[tile_m, half]
    return out


def _call_args(
    scratch: torch.Tensor, other: torch.Tensor, aliased: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    s = scratch.clone()
    return (s, s.view_as(s)) if aliased else (s, other)


@skipUnlessTritonBarriers
def test_the_partition_keys_runtime_overlap() -> None:
    @dataclasses.dataclass
    class Inputs:
        first: torch.Tensor
        second: torch.Tensor

    x = torch.randn(4, 8)
    y = torch.nn.Parameter(torch.randn(4, 8))
    cases = (
        ((x, y, 1e-5, None), None),
        # Disjoint slices of one storage key as distinct tensors, row or
        # column slices alike.
        ((x[:2], x[2:]), None),
        (tuple(x.split(2, dim=-1)), None),
        ((x[:, ::2], x[:, 1::2]), None),
        ((x[:, :4].T, x[:, 4:].T), None),
        # (overlap class, tensor class) per tensor.
        ((x, x.view_as(x)), ((0, 0), (0, 1))),
        ((x, y.T, x[1:]), ((0, 0), (1, 1), (0, 2))),
        ((x, [y, x.view_as(x)]), ((0, 0), (1, 1), (0, 2))),
        # Overlap only by identity keys as the identity partition.
        ((x, 1e-5, x, y), (0, 0, 1)),
        ((Inputs(x, y), x), (0, 1, 0)),
    )
    for other in (
        torch.empty(4, device=torch.device("meta")),
        torch._efficientzerotensor((4,)),
    ):
        assert _input_tensor_aliases(
            (x, torch.from_dlpack(x), other), by_storage=True
        ) == ((0, 0), (0, 1), (1, 2))
    for args, expected in cases:
        assert _input_tensor_aliases(args, by_storage=True) == expected, args

    def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Dynamo keys tensor identity alone.
        assert _input_tensor_aliases((x.T, y.T), by_storage=True) is None
        assert _input_tensor_aliases((x, y, x), by_storage=True) == (0, 1, 0)
        return x + y

    compiled = torch.compile(fn, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x, x.view_as(x)), x + x)


@skipUnlessTritonBarriers
def test_overlap_across_storage_wrappers() -> None:
    kernel = helion.kernel(_store_then_load_argument, static_shapes=True)
    x = torch.empty(64, 128)
    y = torch.empty_like(x)
    same = torch.from_dlpack(x)
    assert x.untyped_storage() is not same.untyped_storage()
    distinct = _make_prepared_arg_guard(kernel, (x, y))
    aliased = _make_prepared_arg_guard(kernel, (x, same))
    assert not distinct((x, same))
    assert aliased((x, x.view_as(x)))
    assert not aliased((x, y))
    # The two storage objects have the same sizes and relative tensor
    # offsets in both cases. Only their locations differ.
    left = torch.arange(128 * 128).float().view(128, 128)
    partial = torch.from_dlpack(left[32:96])
    adjacent = torch.from_dlpack(left[64:])
    assert distinct((left[:64], adjacent))
    assert not distinct((left[:64], partial))
    assert aliased((left[:64], partial))
    assert not aliased((left[:64], adjacent))
    for _ in range(2):
        assert _input_tensor_aliases((x, y), by_storage=True) is None
        assert _input_tensor_aliases((x, same), by_storage=True) == ((0, 0), (0, 1))
        assert _input_tensor_aliases((x, same, x), by_storage=True) == (
            (0, 0),
            (0, 1),
            (0, 0),
        )
    columns = torch.empty(64, 256)
    assert (
        _input_tensor_aliases(
            (columns[:, :128], torch.from_dlpack(columns[:, 128:])), by_storage=True
        )
        is None
    )
    with cpu_render_target():
        separate = kernel.bind((x, y))
        shared = kernel.bind((x, same))
        assert shared is not separate
        assert shared is kernel.bind((x, x.view_as(x)))
        config = helion.Config(block_sizes=[1], num_warps=4)
        assert "tl.debug_barrier()" in shared.to_code(config)


@skipUnlessTritonBarriers
@pytest.mark.parametrize("arity", [2, 3, 5])
def test_prepared_span_checks_share_code_across_allocation_orders(arity: int) -> None:
    kernel = helion.kernel(_store_then_load_argument, static_shapes=True)
    kernel._annotations = [None] * arity
    args = tuple(torch.ones(16) for _ in range(arity))
    reverse = args[::-1]
    guard = _make_prepared_arg_guard(kernel, args)
    misses = _compiled_guard_source.cache_info().misses
    other = _make_prepared_arg_guard(kernel, reverse)
    assert _compiled_guard_source.cache_info().misses == misses
    assert guard(reverse) and other(args)
    for left in range(arity):
        for right in range(left):
            values = list(args)
            values[left] = torch.from_dlpack(values[right])
            assert not guard(tuple(values)) and not other(tuple(values))


def test_storage_compatibility_for_a_dispatch_subclass(monkeypatch) -> None:
    class Derived(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            with torch._C._DisableTorchDispatch():
                return func(*args, **(kwargs or {}))

    monkeypatch.setattr(_storage, "_has_data", None)
    x = torch.arange(8.0)
    derived = torch.Tensor._make_subclass(Derived, x)
    assert _input_tensor_aliases((derived, x), by_storage=True) == ((0, 0), (0, 1))
    a, b, c = _clone_args((derived, x, torch.from_dlpack(x)), None, idx_to_clone=(2,))
    assert a.data_ptr() == b.data_ptr() == c.data_ptr() != x.data_ptr()


@skipUnlessTritonBarriers
def test_guard_uses_the_physical_span_of_a_strided_view() -> None:
    kernel = helion.kernel(_store_then_load_argument, static_shapes=True)
    a, b = torch.empty(8)[::2], torch.empty(8)[::2]
    a.numel = lambda: 0
    guard = _make_prepared_arg_guard(kernel, (a, b))
    v = torch.empty(8)[::2]
    assert not guard((v, v.view_as(v)))


@skipUnlessTritonBarriers
def test_the_prepared_guard_checks_overlap_relations() -> None:
    kernel = helion.kernel(_store_then_load_argument, static_shapes=True)
    x = torch.empty(64, 128)
    distinct = _make_prepared_arg_guard(kernel, (x, torch.empty(64, 128)))
    viewed = _make_prepared_arg_guard(kernel, (x, x.view_as(x)))
    same = _make_prepared_arg_guard(kernel, (x, x))

    scratch = torch.empty(64, 128)
    other = torch.empty(64, 128)
    halves = torch.empty(128, 128)
    columns = torch.empty(64, 256)
    assert distinct((scratch, other))
    assert distinct((halves[:64], halves[64:]))
    distinct_columns = _make_prepared_arg_guard(
        kernel, (torch.empty(64, 256)[:, :128], torch.empty(64, 256)[:, :128])
    )
    assert distinct_columns((columns[:, :128], columns[:, 128:]))
    # Two empty parameters at one offset overlap nothing, but one passed
    # twice keys apart.
    empty = torch.nn.Parameter(torch.empty(0, 128))
    empties = _make_prepared_arg_guard(
        kernel, (empty, torch.nn.Parameter(empty.view_as(empty)))
    )
    assert not empties((empty, empty))
    assert not distinct((scratch, scratch.view_as(scratch)))
    assert viewed((scratch, scratch.view_as(scratch)))
    assert not viewed((scratch, other))
    assert not viewed((scratch, scratch))
    assert same((scratch, scratch))
    assert not same((scratch, scratch.view_as(scratch)))
    assert not same((scratch, other))


@skipUnlessTritonBarriers
@pytest.mark.parametrize("static_shapes", [True, False])
def test_a_view_of_another_argument_binds_apart_and_orders_its_load(
    static_shapes: bool,
) -> None:
    # ``(scratch, scratch.view_as(scratch))`` gets a binding whose walk orders
    # the loads of ``x`` after the store to ``scratch``, as does one tensor
    # passed twice; two distinct tensors get none and share their binding
    # with two disjoint halves of one storage, row or column halves, under
    # static shapes.  Without them every binding also orders the update of
    # ``scratch`` (a write after a read), an argument whose strides may map
    # elements together; ``out``, allocated from the symbolic sizes, has
    # strides that nest, so its second store (a write after a write) needs
    # no barrier.
    kernel = helion.kernel(_store_then_load_argument, static_shapes=static_shapes)
    scratch = torch.randn(64, 128)
    other = torch.randn(64, 128)
    halves = torch.randn(128, 128)
    columns = torch.randn(64, 256)
    config = helion.Config(block_sizes=[1], num_warps=4)
    with cpu_render_target():
        distinct = kernel.bind(_call_args(scratch, other, aliased=False))
        aliased = kernel.bind(_call_args(scratch, other, aliased=True))
        twice = kernel.bind((scratch, scratch))
        assert len({distinct, aliased, twice}) == 3
        update = 0 if static_shapes else 1
        assert distinct.to_code(config).count("tl.debug_barrier()") == update
        assert aliased.to_code(config).count("tl.debug_barrier()") == update + 1
        assert twice.to_code(config).count("tl.debug_barrier()") == update + 1
        if static_shapes:
            assert kernel.bind((halves[:64], halves[64:])) is distinct
            assert kernel.bind((columns[:, :128], columns[:, 128:])) is kernel.bind(
                (torch.randn(64, 256)[:, :128], torch.randn(64, 256)[:, :128])
            )


@skipUnlessTritonBarriers
@pytest.mark.parametrize("move", ["storage", "offset"])
def test_view_moved_during_trace_cannot_lose_a_later_barrier(move: str) -> None:
    storage = torch.empty(128, 128)
    scratch = storage[:64]
    target = torch.empty_like(scratch) if move == "storage" else storage[64:]

    class MoveEarlierView(torch.Tensor):
        def size(self, *args):
            # The first input is already fake, but the trace has yet to
            # merge overlapping inputs. Keep the size and stride intact.
            if CompileEnvironment.has_current():
                with unset_fake_temporarily():
                    scratch.set_(target)
            return super().size(*args)

    x = scratch.as_subclass(MoveEarlierView)
    kernel = helion.kernel(_store_then_load_argument, static_shapes=True)
    config = helion.Config(block_sizes=[1], num_warps=4)
    with cpu_render_target():
        moved = kernel.bind((scratch, x))
        assert scratch.data_ptr() == target.data_ptr()
        assert x.data_ptr() == storage.data_ptr()
        assert not moved.env.input_storage_aliases
        assert "tl.debug_barrier()" not in moved.to_code(config)
        overlap = kernel.bind((storage[:64], storage[:64]))
        assert overlap is not moved
        assert overlap.env.input_storage_aliases
        assert overlap.to_code(config).count("tl.debug_barrier()") == 1
        assert kernel.bind((scratch, scratch.view_as(scratch))) is overlap


def _store_then_load_with_a_constant(
    scratch: torch.Tensor, x: torch.Tensor, constant: hl.constexpr
) -> torch.Tensor:
    out = torch.empty_like(scratch)
    for tile_m in hl.tile(scratch.size(0)):
        scratch[tile_m, :] = scratch[tile_m, :] * 2.0
        out[tile_m, :] = x[tile_m, :]
    return out


@skipUnlessTritonBarriers
def test_a_constexpr_holding_a_tensor_binds() -> None:
    # The key skips the constexpr; its fake holds the tensor unwrapped.
    kernel = helion.kernel(_store_then_load_with_a_constant, static_shapes=True)
    scratch = torch.randn(64, 128)
    constant = hl.constexpr((torch.empty(1),))
    config = helion.Config(block_sizes=[1], num_warps=4)
    with cpu_render_target():
        bound = kernel.bind((scratch, scratch.view_as(scratch), constant))
        assert "tl.debug_barrier()" in bound.to_code(config)


class _Source(NamedTuple):
    x: torch.Tensor


def _store_then_load_a_field(scratch: torch.Tensor, source: _Source) -> torch.Tensor:
    out = torch.empty_like(scratch)
    for tile_m in hl.tile(scratch.size(0)):
        scratch[tile_m, :] = scratch[tile_m, :] * 2.0
        out[tile_m, :] = source.x[tile_m, :]
    return out


@skipUnlessTritonBarriers
def test_a_view_in_a_named_tuple_binds() -> None:
    # A named tuple's field overlaps the first argument.
    kernel = helion.kernel(_store_then_load_a_field, static_shapes=True)
    scratch = torch.randn(64, 128)
    config = helion.Config(block_sizes=[1], num_warps=4)
    with cpu_render_target():
        bound = kernel.bind((scratch, _Source(scratch.view_as(scratch))))
        assert "tl.debug_barrier()" in bound.to_code(config)


class _AddRow(NamedTuple):
    """A callable record: the kernel lifts ``fn``, whose cell the field
    fills."""

    row: torch.Tensor

    @property
    def fn(self):
        row = self.row

        def add_row(t: torch.Tensor, tile: object) -> torch.Tensor:
            return t + row[tile]

        return add_row

    def __call__(self, t: torch.Tensor, tile: object) -> torch.Tensor:
        return self.fn(t, tile)

    @property
    def __closure__(self):
        return self.fn.__closure__


def _add_through_a_record(
    x: torch.Tensor, y: torch.Tensor, epilogue: _AddRow
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = epilogue(x[tile] + y[tile], tile)
    return out


@onlyBackends(["triton", "cute"])
@skipIfRefEager("ref-eager mode binds per call")
def test_direct_calls_of_a_callable_record_kernel_go_to_the_cache() -> None:
    # The fast key reads the fields of a record that the kernel calls, so
    # the call registers no per-call guard for it.  That guard was a
    # specialization extra, which sent the direct calls of every binding of
    # the kernel through its cache.  They still go there: a call whose
    # inputs alias otherwise than the binding's (here one tensor twice) runs
    # the binding of its own partition, also a binding of the kernel that
    # takes a plain function, and the binding's prepared call, which checks
    # the partition, serves the repeats.
    kernel = helion.kernel(_add_through_a_record, static_shapes=True)
    x, y = torch.randn(64), torch.randn(64)
    epilogue = _AddRow(torch.randn(64))

    def plain(t: torch.Tensor, tile: object) -> torch.Tensor:
        return t

    with cpu_render_target():
        for name, last in (("record", epilogue), ("function", plain)):
            distinct = kernel.bind((x, y, last))
            twice = kernel.bind((x, x, last))
            assert distinct is not twice, name
            assert distinct.env.call_input_records_keyed == (last is epilogue)
            assert kernel._has_keyed_call_records
            assert not any(
                key.startswith("fragment_call_input:")
                for key in distinct.env.runtime_input_specializations
            )
            # (in the place of each binding's compiled wrapper)
            distinct._run = lambda *args: "distinct"
            twice._run = lambda *args: "twice"
            for _repeat in range(3):
                assert distinct(x, y, last) == "distinct", name
                assert distinct(x, x, last) == "twice", name
            assert distinct._direct_prepared_call is not None, name
        fresh = (torch.randn(64), torch.randn(64), _AddRow(torch.randn(64)))
        distinct = kernel.bind((x, y, epilogue))
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(kernel, "bind", None)
            assert distinct(*fresh) == "distinct"
        kernel.reset()
        assert not kernel._has_keyed_call_records


def _add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out


@skipIfRefEager("ref-eager mode binds per call")
def test_a_direct_call_goes_to_the_binding_of_its_alias_partition() -> None:
    # A binding is traced for the alias partition of its inputs (which are
    # one tensor and, under Triton, which share storage: there the code
    # orders a load behind the store that can overlap it).  Called directly
    # with inputs of another partition it ran its own code, where the
    # kernel has no specialization extras (plain tensors under Triton);
    # docs/deployment_autotuning.md promises the binding of the call's own
    # partition.  A call of the binding's partition asks no cache.
    kernel = helion.kernel(_add, static_shapes=True)
    x, y = torch.randn(64), torch.randn(64)
    with cpu_render_target():
        distinct = kernel.bind((x, y))
        twice = kernel.bind((x, x))
        assert distinct is not twice
        distinct._run = lambda *args: "distinct"
        twice._run = lambda *args: "twice"
        assert distinct(x, x) == "twice"
        assert twice(x, y) == "distinct"
        if kernel._keys_storage_aliases:
            view = kernel.bind((x, x.view_as(x)))
            assert view is not distinct
            view._run = lambda *args: "view"
            assert distinct(y, y.view_as(y)) == "view"
        if not kernel._has_specialization_extras:
            with pytest.MonkeyPatch.context() as monkeypatch:
                monkeypatch.setattr(kernel, "bind", None)
                assert distinct(torch.randn(64), torch.randn(64)) == "distinct"
                assert twice(y, y) == "twice"


@skipIfFn(
    lambda: _get_backend() != "triton" or not gluon_api_available(),
    "the gluon backend runs in the triton lane on Triton >= 3.8",
)
@skipIfRefEager("ref-eager mode generates no code")
def test_gluon_binds_a_view_of_another_argument_apart() -> None:
    kernel = helion.kernel(
        _store_then_load_argument, backend="gluon", static_shapes=True
    )
    scratch = torch.randn(64, 128)
    config = helion.Config(block_sizes=[1], num_warps=4)
    with gluon_cpu_codegen():
        aliased = kernel.bind(_call_args(scratch, scratch, aliased=True))
        distinct = kernel.bind(_call_args(scratch, torch.randn(64, 128), False))
        assert aliased is not distinct
        assert kernel.bind((scratch, torch.from_dlpack(scratch))) is aliased
        aliased_code = aliased.to_triton_code(config)
        distinct_code = distinct.to_triton_code(config)
    assert aliased_code.count("barrier()") > distinct_code.count("barrier()")


@skipUnlessTritonBarriers
def test_a_backend_change_keys_by_the_new_backend_after_reset() -> None:
    # A kernel built for a backend whose walks see no overlap, switched to
    # Triton: reset() drops the old bindings and keys by overlap again.
    kernel = helion.kernel(
        _store_then_load_argument, backend="metal", static_shapes=True
    )
    kernel.settings.backend = "triton"
    kernel.reset()
    scratch = torch.randn(64, 128)
    config = helion.Config(block_sizes=[1], num_warps=4)
    with cpu_render_target():
        aliased = kernel.bind(_call_args(scratch, scratch, aliased=True))
        assert aliased is not kernel.bind(_call_args(scratch, scratch, aliased=False))
        assert "tl.debug_barrier()" in aliased.to_code(config)


@skipUnlessTritonBarriers
def test_fake_arguments_bind_by_identity() -> None:
    # Fake tensors have no addresses: a view of another fake argument keys
    # and compiles as a distinct tensor, apart from eager views.
    kernel = helion.kernel(_store_then_load_argument, static_shapes=True)
    with FakeTensorMode():
        fake = torch.empty(64, 128)
        fake_view = fake.view_as(fake)
    assert _input_tensor_aliases((fake, fake_view), by_storage=True) is None
    real = torch.ones(16)
    assert _input_tensor_aliases(
        (fake, fake, real, real.view_as(real)), by_storage=True
    ) == ((0, 0), (0, 0), (1, 1), (1, 2))
    scratch = torch.randn(64, 128)
    with cpu_render_target():
        assert kernel.bind((fake, fake_view)) is not kernel.bind(
            _call_args(scratch, scratch, aliased=True)
        )
        config = helion.Config(block_sizes=[1], num_warps=4)
        assert "tl.debug_barrier()" in kernel.bind((fake, fake)).to_code(config)


@skipUnlessTritonBarriers
@pytest.mark.cuda
def test_eager_calls_keep_the_two_bindings_apart() -> None:
    # The fast key, then the prepared call, in either order.
    kernel = helion.kernel(
        _store_then_load_argument,
        config=helion.Config(block_sizes=[1], num_warps=4),
    )
    scratch = torch.randn(64, 128, device=DEVICE)
    other = torch.randn(64, 128, device=DEVICE)
    for kind in (
        "other",
        "other",
        "view",
        "dlpack",
        "other",
        "dlpack",
        "dlpack",
        "other",
    ):
        left, right = _call_args(scratch, other, kind == "view")
        args = (left, torch.from_dlpack(left) if kind == "dlpack" else right)
        read = other if kind == "other" else left * 2.0
        torch.testing.assert_close(
            kernel(*args), torch.cat([read[:, 64:], read[:, :64]], dim=-1)
        )
        assert kernel._prepared_call is not None
        assert kernel._prepared_call.bound is kernel.bind(args)
    assert kernel.bind(_call_args(scratch, other, True)) is not kernel.bind(
        _call_args(scratch, other, False)
    )


def _update_then_copy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(b)
    for tile in hl.tile(a.size(0)):
        a[tile] = a[tile] + 1
    for tile in hl.tile(b.size(0)):
        out[tile] = b[tile]
    return out


def _overlapping(t: torch.Tensor, offset: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = t.numel() // 2
    return t[:n], t[offset : offset + n]


@skipUnlessTritonBarriers
def test_overlapping_arguments_order_the_roots_that_access_them() -> None:
    # Arguments that overlap at run time are one allocation whose offsets the
    # binding does not fix: the root that reads b waits for the root that
    # updates a (a grid barrier; in a static pipeline a root barrier, not a
    # continuation of the task at its own offset).  Distinct tensors get none.
    kernel = helion.kernel(_update_then_copy, static_shapes=True)
    t = torch.zeros(512)
    static = helion.Config(
        block_sizes=[16, 16],
        pid_type="persistent_blocked",
        cross_loop_pipeline="static",
    )
    with cuda_metadata_trace():
        distinct = kernel.bind((t[:256], torch.zeros(256)))
        code = distinct.to_triton_code(distinct.config_spec.default_config())
        assert "grid_barrier(" not in code, code
        for offset in (0, 128):
            bound = kernel.bind(_overlapping(t, offset))
            assert bound is not distinct
            code = bound.to_triton_code(bound.config_spec.default_config())
            assert "grid_barrier(" in code, code
            code = bound.to_triton_code(static)
            assert "tile_dependency_root_barrier_wait" in code, code
            assert "tile_dependency_continuation_task" not in code, code


@skipUnlessTritonBarriers
@skipIfNotCUDA()
@pytest.mark.cuda
def test_overlapping_arguments_run_their_roots_in_order() -> None:
    # Overlapping and distinct calls alternate (the fast key, then the
    # prepared call).
    kernel = helion.kernel(
        _update_then_copy, static_shapes=True, autotune_effort="none"
    )
    n = 1 << 16
    other = torch.randn(n, device=DEVICE)
    for offset in (None, 0, n // 2, None, n // 2):
        t = torch.randn(2 * n, device=DEVICE)
        expected = t.clone()
        expected[:n] += 1
        if offset is None:
            args, read = (t[:n], other), other
        else:
            args, read = _overlapping(t, offset), expected[offset : offset + n]
        torch.testing.assert_close(kernel(*args), read)
