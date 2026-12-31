"""Positive native host allocation facts without executing device arithmetic."""

from __future__ import annotations

from functools import cache
from types import ModuleType

import pytest
import torch

import helion
from helion._compiler._dynamo.variables import infer_output_spec
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEagerMark
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.tunable_fragments import load_host_function
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads compiler state, which ref mode does not build"),
]
_GLOBAL_RESULT = torch.empty(8, 8)
_options = ModuleType("options")


@onlyBackends(["triton", "cute"])
@forbid_cuda_work()
def test_fixed_local_factories_keep_traced_geometry():
    @helion.kernel(static_shapes=True)
    def allocate(x, mode: hl.constexpr):
        make = torch.empty
        first = make((4,), device=x.device)
        like = torch.zeros_like if mode == "zeros" else torch.empty_like
        second = like(first)
        zero = mode == "zeros"
        if zero:
            alloc = torch.zeros
        else:
            alloc = make
        third = alloc((4,))
        for t in hl.tile(4, block_size=4):
            first[t] = x[t]
            second[t] = x[t]
            third[t] = x[t]
        return first, second, third

    with cpu_render_target():
        args = (torch.arange(4.0), "empty")
        spec = infer_output_spec(allocate, args)
        assert not spec["mutated_inputs"]
        bound = cpu_bind(allocate, args)
        for name in ("first", "second", "third"):
            result = bound.host_function.local_types[name].fake_value
            assert not bound.env.tensor_has_runtime_layout(result)
            assert result.shape == (4,) and result.stride() == (1,)


@onlyBackends(["triton", "cute"])
@forbid_cuda_work()
def test_fixed_factory_lookups_keep_traced_geometry():
    @helion.kernel(static_shapes=True)
    def allocate(x, mode: hl.constexpr):
        make = (torch.empty, torch.zeros)[0]
        first = make((4,), device=x.device)
        slot = 0 if mode == "empty" else 1
        second = [torch.empty_like, torch.zeros_like][slot - 2](x[:4])
        third = {"zeros": torch.zeros, "empty": torch.empty}[mode]((4,))
        factories = (getattr(torch, mode), torch.zeros)
        fourth = factories[slot]((4,))
        fifth = getattr(x, "new_" + mode)((4,))
        fill = (torch.full, torch.zeros)[0]
        sixth = fill((4,), 1.0 if x.size(0) == 4 else 2.0, device=x.device)
        seventh = fill((4,), +1.0 if x.size(0) == 4 else -1.0, device=x.device)
        for t in hl.tile(4, block_size=4):
            first[t] = x[t]
            second[t] = x[t]
            third[t] = x[t]
            fourth[t] = x[t]
            fifth[t] = x[t]
        return first, second, third, fourth, fifth, sixth, seventh

    with cpu_render_target():
        args = (torch.arange(4.0), "empty")
        spec = infer_output_spec(allocate, args)
        assert not spec["mutated_inputs"]
        bound = cpu_bind(allocate, args)
        for name in ("first", "second", "third", "fourth", "fifth", "sixth", "seventh"):
            result = bound.host_function.local_types[name].fake_value
            assert not bound.env.tensor_has_runtime_layout(result)
            assert result.shape == (4,) and result.stride() == (1,)


@forbid_cuda_work()
def test_runtime_factory_lookups_keep_possible_aliases():
    @helion.kernel(static_shapes=True)
    def write(x, y, z, a, b):
        slot = x.storage_offset()
        first = (torch.clone, torch.detach)[slot](x)
        second = {1: torch.detach, slot: torch.clone}[1](y)
        field = "clone" if slot == 0 else "detach"
        third = getattr(torch, field)(z)
        receiver = x if slot == 0 else a
        fourth = (receiver.detach, x.clone)[0]()
        fifth = (torch.detach, torch.clone)[0](x if slot == 0 else b)
        for t in hl.tile(4, block_size=4):
            first[t] = 1
            second[t] = 2
            third[t] = 3
            fourth[t] = 4
            fifth[t] = 5

    with cpu_render_target():
        args = (
            torch.zeros(4),
            torch.zeros(4),
            torch.zeros(4),
            torch.zeros(8)[::2],
            torch.zeros(8)[::2],
        )
        bound = cpu_bind(write, args)
        assert bound.written_arg_indices(args) == {0, 1, 2, 3, 4}
        for name in ("first", "second", "third", "fourth", "fifth"):
            result = bound.host_function.local_types[name].fake_value
            assert bound.env.tensor_has_runtime_layout(result)


@forbid_cuda_work()
def test_nested_direct_factory_uses_the_outer_device():
    @helion.kernel(static_shapes=True)
    def allocate(x):
        def apply(_helion_device_source):
            # Shadow both the parameter and the wrapper's preferred name.
            x = torch.empty((_helion_device_source,))
            assert x.size(0) == _helion_device_source
            return x

        result = apply(7)
        for t in hl.tile(x.numel()):
            x[t] = 1
        return result

    x = torch.empty(4)
    with cpu_render_target():
        bound = allocate.bind((x,))
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        with torch.device("meta"):
            result = entry(x)
        assert result.device == x.device and result.shape == (7,)


@forbid_cuda_work()
def test_host_calls_the_selected_factory_or_bound_method(monkeypatch):
    @helion.kernel(static_shapes=True)
    def choose(x, out):
        resize = torch.empty if _options.start == 0 else x.resize_
        result = resize((7,))
        for row in hl.tile(out.size(0)):
            out[row] = 1
        return result

    x, out = torch.empty(8), torch.empty(7)
    with cpu_render_target(fake_device_sm_count=148):
        monkeypatch.setattr(_options, "start", 0, raising=False)
        bound = choose.bind((x, out))
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        with torch.device("meta"):
            allocated = entry(x, out)
        assert allocated.device == x.device and allocated is not x
        assert x.shape == (8,)
        monkeypatch.setattr(_options, "start", 1)
        assert choose.bind((x, out)) is bound
        assert entry(x, out) is x
        assert x.shape == (7,)


@forbid_cuda_work()
def test_nested_host_call_keeps_the_runtime_callee(monkeypatch):
    @helion.kernel(static_shapes=True)
    def choose(x, out):
        def apply(t):
            op = torch.clone if _options.start == 0 else torch.detach
            x = op(t)  # Shadow the outer device source.
            assert x.ndim == t.ndim
            return x

        result = apply(x)
        for row in hl.tile(out.size(0)):
            out[row] = 1
        return result

    x, out = torch.empty(8), torch.empty(7)
    with cpu_render_target():
        monkeypatch.setattr(_options, "start", 0, raising=False)
        bound = choose.bind((x, out))
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        assert entry(x, out).data_ptr() != x.data_ptr()
        monkeypatch.setattr(_options, "start", 1)
        assert entry(x, out).data_ptr() == x.data_ptr()


@forbid_cuda_work()
def test_selected_factory_uses_the_runtime_device_default(monkeypatch):
    @helion.kernel(static_shapes=True)
    def choose(x, out):
        make = x.new_empty if _options.start else torch.empty
        a = make((7,))
        b = (torch.empty if _options.start else tuple)((7,))
        options = {"device": x.device}
        c = torch.empty((7,), **options)
        for row in hl.tile(out.size(0)):
            out[row] = 1
        return a, b, c

    x, out = torch.empty(8), torch.empty(7)
    with cpu_render_target():
        monkeypatch.setattr(_options, "start", 1, raising=False)
        bound = choose.bind((x, out))
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        with torch.device("meta"):
            assert all(t.device == x.device for t in entry(x, out))
            monkeypatch.setattr(_options, "start", 0)
            a, b, c = entry(x, out)
            assert a.device == c.device == x.device
            assert b == (7,)


@forbid_cuda_work()
def test_factory_on_a_selected_module(monkeypatch):
    @helion.kernel(static_shapes=True)
    def choose(x, out):
        module = torch if _options.start else _options
        result = module.empty((7,))
        for row in hl.tile(out.size(0)):
            out[row] = 1
        return result

    x, out = torch.empty(8), torch.empty(7)
    with cpu_render_target():
        monkeypatch.setattr(_options, "start", 1, raising=False)
        monkeypatch.setattr(_options, "empty", tuple, raising=False)
        bound = choose.bind((x, out))
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        with torch.device("meta"):
            assert entry(x, out).device == x.device
            monkeypatch.setattr(_options, "start", 0)
            assert entry(x, out) == (7,)


@onlyBackends(["triton", "cute"])
@forbid_cuda_work()
@pytest.mark.parametrize("start", [0, 1])
def test_device_reads_the_layout_of_the_selected_result(start, tmp_path, monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(x, out):
        def apply(t):
            op = torch.clone if _options.start == 0 else torch.detach
            return op(t)

        result = apply(x)
        for row in hl.tile(out.size(0)):
            out[row] = result[row]
        return out

    x, out = torch.arange(16.0)[::2], torch.empty(8)
    with cpu_render_target():
        monkeypatch.setattr(_options, "start", start, raising=False)
        bound = choose.bind((x, out))
        code = bound.to_code(helion.Config(block_sizes=[8]))
        assert bound.env.tensor_has_runtime_layout(
            bound.host_function.local_types["result"].fake_value
        )
        # The CuTe thread model has no source module for user globals.
        if _get_backend() == "triton":
            for choice in (start, 1 - start):
                monkeypatch.setattr(_options, "start", choice)
                out.fill_(float("nan"))
                result = run_on_cpu(
                    _get_backend(), code, (x, out), tmp_path, monkeypatch
                )
                torch.testing.assert_close(result, x)


@forbid_cuda_work()
def test_indirect_host_calls_keep_the_runtime_receiver(monkeypatch, tmp_path):
    @helion.kernel(static_shapes=True)
    def choose(x, y):
        transform = _options.transform
        first = transform(x)
        receiver = x if _options.start else y
        method = receiver.detach
        second = method()
        for t in hl.tile(4, block_size=4):
            first[t] = 1
            second[t] = 2

    x, y = torch.zeros(8), torch.zeros(8)
    args = (x[::2], y[:4])
    with cpu_render_target():
        monkeypatch.setattr(_options, "transform", torch.clone, raising=False)
        monkeypatch.setattr(_options, "start", 1, raising=False)
        bound = cpu_bind(choose, args)
        assert bound.written_arg_indices(args) == {0, 1}
        for name in ("first", "second"):
            result = bound.host_function.local_types[name].fake_value
            assert bound.env.tensor_has_runtime_layout(result)
        if _get_backend() == "triton":
            code = bound.to_code(bound.config_spec.default_config())
            monkeypatch.setattr(_options, "transform", torch.detach)
            monkeypatch.setattr(_options, "start", 0)
            run_on_cpu("triton", code, args, tmp_path, monkeypatch)
            torch.testing.assert_close(x, torch.tensor([1.0, 0.0] * 4))
            torch.testing.assert_close(y, torch.tensor([2.0] * 4 + [0.0] * 4))


@forbid_cuda_work()
def test_selected_callable_grid_uses_the_live_shape(monkeypatch):
    @helion.kernel(static_shapes=True)
    def choose(x):
        op = torch.clone if _options.start == 0 else torch.t
        result = op(x)
        for row in hl.grid(result.size(0)):
            result[row, 0] = 1
        return result

    x = torch.zeros(3, 4)
    grids = []
    with cpu_render_target():
        monkeypatch.setattr(_options, "start", 0, raising=False)
        bound = choose.bind((x,))
        host = load_host_function(
            bound,
            bound.config_spec.default_config(),
            lambda kernel, grid, *args, **kwargs: grids.append(grid),
        )
        assert host(x).shape == (3, 4)
        monkeypatch.setattr(_options, "start", 1)
        assert host(x).shape == (4, 3)
    assert grids == [(3,), (4,)]


def _user_allocation(x):
    return torch.empty_like(x)


def _global_result(x):
    return _GLOBAL_RESULT


# A Python helper does not become native by claiming the torch module name.
_user_allocation.__module__ = "torch"


def _host_result(x: torch.Tensor, mode: hl.constexpr):
    if mode == "binary":
        out = x + 1
    elif mode == "compare":
        out = x > 0
    elif mode == "unary":
        out = -x
    elif mode == "function":
        out = torch.add(x, 1)
    elif mode == "method":
        out = x.add(1)
    elif mode == "cast" or mode == "cast_alias":
        out = x.float()
    elif mode == "view":
        out = x.view_as(x)
    elif mode == "contiguous_copy" or mode == "contiguous_alias":
        out = x.contiguous()
    elif mode == "reshape_copy":
        out = x.reshape(4, 16)
    elif mode == "out":
        out = torch.add(x, 1, out=x)
    elif mode == "augmented":
        out = x
        out += 1
    elif mode == "user_allocation":
        out = _user_allocation(x)
    else:
        out = _global_result(x)
    scratch = torch.empty_like(x)
    for rows, cols in hl.tile(x.shape):
        scratch[rows, cols] = x[rows, cols]
    return out, scratch


@cache
def _case(mode):
    dtype = torch.float32 if mode == "cast_alias" else torch.float16
    x = torch.arange(64, dtype=dtype).reshape(8, 8)
    if mode in ("contiguous_copy", "reshape_copy"):
        x = x.t()
    kernel = helion.kernel(_host_result, static_shapes=True)
    with cpu_render_target(fake_device_sm_count=148):
        bound = cpu_bind(kernel, (x, mode))
    return bound, x


def _run_host(bound, x, mode):
    with cpu_render_target(fake_device_sm_count=148):
        entry = load_host_function(
            bound, bound.config_spec.default_config(), lambda *args, **kwargs: None
        )
        result, _scratch = entry(x, mode)
    return result


@pytest.mark.parametrize(
    "mode", ["binary", "compare", "unary", "function", "method", "cast"]
)
@forbid_cuda_work()
def test_native_host_result_has_allocation_proof(mode):
    bound, x = _case(mode)
    out = bound.host_function.local_types["out"].fake_value
    assert bound.env.tensor_storage_is_compiler_allocated(out)
    assert not bound.env.tensor_storage_is_zero_filled_allocation(out)
    assert out.untyped_storage() not in bound.env._symbolically_exact_layout_storages
    result = _run_host(bound, x, mode)
    assert result.untyped_storage() is not x.untyped_storage()
    expected = (
        x > 0
        if mode == "compare"
        else -x
        if mode == "unary"
        else x.float()
        if mode == "cast"
        else x + 1
    )
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize(
    "mode, copies",
    [
        ("cast_alias", False),
        ("view", False),
        ("contiguous_alias", False),
        ("contiguous_copy", True),
        ("reshape_copy", True),
    ],
)
@forbid_cuda_work()
def test_conditional_copy_or_view_does_not_prove_allocation(mode, copies):
    bound, x = _case(mode)
    out = bound.host_function.local_types["out"].fake_value
    assert not bound.env.tensor_storage_is_compiler_allocated(out)
    result = _run_host(bound, x, mode)
    assert (result.untyped_storage() is not x.untyped_storage()) is copies


@pytest.mark.parametrize("mode", ["out", "augmented"])
@forbid_cuda_work()
def test_in_place_host_result_does_not_prove_allocation(mode):
    bound, x = _case(mode)
    out = bound.host_function.local_types["out"].fake_value
    assert not bound.env.tensor_storage_is_compiler_allocated(out)
    result = _run_host(bound, x, mode)
    assert result.untyped_storage() is x.untyped_storage()


@pytest.mark.parametrize("mode", ["user_allocation", "global_result"])
@forbid_cuda_work()
def test_python_helper_result_is_not_native_allocation_provenance(mode):
    bound, x = _case(mode)
    out = bound.host_function.local_types["out"].fake_value
    assert not bound.env.tensor_storage_is_compiler_allocated(out)
    if mode == "user_allocation":
        # Its fake result really is distinct; native identity is still required.
        assert (
            out.untyped_storage()
            is not bound.host_function.local_types["x"].fake_value.untyped_storage()
        )
