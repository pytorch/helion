from __future__ import annotations

import inspect
import operator
from unittest import mock

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch._dynamo.testing import CompileCounterWithBackend

import helion
from helion import exc
from helion._compat import requires_torch_version
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler._dynamo.variables import _EFFECTFUL
from helion._compiler._dynamo.variables import infer_output_spec
from helion._compiler._dynamo.variables import torch_compile_captures_kernel_hop
from helion._compiler.compile_environment import CompileEnvironment
from helion._testing import DEVICE
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.triton_codegen import use_triton_cpu_interpreter
import helion.language as hl
from helion.runtime.kernel import BoundKernel

if requires_torch_version("2.11"):
    from helion._compiler._dynamo.higher_order_ops import (
        helion_kernel_wrapper_mutation_fake,
    )

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("examines the compiled kernel"),
]


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2, 4]))
def _strided_copy(x: torch.Tensor, out: torch.Tensor, alias: hl.constexpr):
    for r in hl.tile(x.size(0)):
        if alias:
            src = x
            dst = out
            for c in hl.tile(x.size(1)):
                hl.store(
                    tensor=dst, index=[r, c], value=hl.load(src, [r, c]) + src.stride(1)
                )
        else:
            for c in hl.tile(x.size(1)):
                hl.store(
                    tensor=out, index=[r, c], value=hl.load(x, [r, c]) + x.stride(1)
                )


@helion.kernel(static_shapes=True, autotune_effort="none")
def _increment(x: torch.Tensor, aliases: hl.constexpr):
    for r in hl.tile(x.size(0)):
        if aliases:
            dst = x
            for c in hl.tile(x.size(1)):
                hl.store(tensor=dst, index=[r, c], value=hl.load(dst, [r, c]) + 1)
        else:
            for c in hl.tile(x.size(1)):
                x[r, c] = x[r, c] + 1


def test_a_stable_reference_has_the_same_pointer_and_non_dense_stride() -> None:
    x = torch.arange(32, dtype=torch.float32).view(4, 8)[:, ::2]
    out = torch.empty_like(x)
    with cpu_render_target():
        for flag in (False, True):
            bound = cpu_bind(_strided_copy, (x, out, flag))
            assert len(bound.host_function.stable_alias_sources) == (2 if flag else 0)
            source = bound.to_code(
                helion.Config(block_sizes=[2, 4]), output_origin_lines=False
            )
            assert "_host_tensor" not in source


@helion.kernel(static_shapes=True, autotune_effort="none")
def _write_selected_call(x):
    op = torch.clone if x.storage_offset() == 0 else torch.detach
    dst = op(x)
    out = torch.empty_like(x)
    for t in hl.tile(x.numel(), block_size=4):
        dst[t] = 9.0
        out[t] = 1.0
    return out


def test_selected_call_keeps_possible_storage_owners() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(x, y, z, fallback, other):
        def apply(a, b):
            op = a.clone if a.storage_offset() == 0 else b.detach
            return op()

        dst = apply(x, y)
        fn = torch.clone if other.storage_offset() == 0 else torch.detach
        operand = z if other.storage_offset() == 0 else fallback
        kw = fn(input=operand)
        private = fn(other.clone())
        for t in hl.tile(x.numel(), block_size=4):
            dst[t] = 1.0
            kw[t] = 2.0
            private[t] = 3.0

    with cpu_render_target():
        args = tuple(torch.zeros(4) for _ in range(5))
        bound = cpu_bind(write, args)
        # Neither the predicate nor a write to a private clone writes other.
        assert bound.written_arg_indices(args) == {0, 1, 2, 3}
        for name in ("dst", "kw"):
            result = bound.host_function.local_types[name].fake_value
            assert result.untyped_storage() not in bound.env.host_layout_bases
        spec = infer_output_spec(_write_selected_call, (args[0],))
        assert spec["mutated_inputs"] == ["x"]
        assert spec[_EFFECTFUL]


def test_selected_call_can_receive_a_tensor_in_the_other_arm() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(x):
        op = torch.empty if x.storage_offset() == 0 else torch.detach
        dst = op(4 if x.storage_offset() == 0 else x)
        out = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            dst[t] = 9.0
            out[t] = 1.0
        return out

    with cpu_render_target():
        spec = infer_output_spec(write, (torch.zeros(5)[1:],))
        assert spec["mutated_inputs"] == ["x"]
        assert spec[_EFFECTFUL]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_each(x, y):
    for t in hl.tile(x.numel()):
        for dst in (x, y):
            dst[t] = 9.0


@helion.kernel(static_shapes=True, autotune_effort="none")
def _fill_each_selected(x, y):
    op = torch.clone if x.storage_offset() == 0 else torch.detach
    a, b = op(x), op(y)
    for t in hl.tile(x.numel()):
        for dst in (a, b):
            dst[t] = 9.0


@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
@pytest.mark.parametrize("fill", [_fill_each, _fill_each_selected])
def test_a_graph_keeps_a_store_to_a_tensor_named_by_a_loop(fill, monkeypatch) -> None:
    """A graph must retain the writes even when the call returns nothing."""
    if _get_backend() != "cute":
        use_triton_cpu_interpreter(monkeypatch)
    else:

        def compile_on_cpu(bound, config, **kwargs):
            source = bound.to_code(config)
            return lambda *args: execute_thread_program(source, args).result

        monkeypatch.setattr(BoundKernel, "compile_config", compile_on_cpu)

    def step(x, y):
        fill(x, y)
        return y + 1

    with cpu_render_target():
        compiled = torch.compile(step, backend="aot_eager", fullgraph=True)
        for call in (step, compiled):
            for offset in (0, 1):
                x, y = (torch.zeros(4 + offset)[offset:] for _ in range(2))
                # The selected call clones at offset zero and aliases otherwise.
                expected = torch.full_like(x, 9 if fill is _fill_each or offset else 0)
                torch.testing.assert_close(call(x, y), expected + 1)
                torch.testing.assert_close(x, expected)
                torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("split", [False, True])
def test_selected_call_follows_views_to_possible_input_owners(split: bool) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(x, y, z, through_tuple: hl.constexpr):
        op = torch.clone if x.storage_offset() == 0 else torch.detach
        operand = x.clone() if x.storage_offset() == 0 else x
        if through_tuple:
            dst = op(torch.split(operand, 4)[0])
        else:
            dst = op(operand.detach())
        private = op(torch.detach(y.clone()))
        matrix = z.t() if x.storage_offset() == 0 else z
        flat = op(torch.reshape(input=matrix, shape=(4,)))
        out = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            dst[t] = 9.0
            private[t] = 2.0
            flat[t] = 3.0
            out[t] = 1.0
        return out

    with cpu_render_target():
        args = (torch.zeros(4), torch.zeros(4), torch.zeros(2, 2))
        spec = infer_output_spec(write, (*args, split))
        # Both detaches view clones at bind, and reshape copies. On reuse
        # the first detach and the reshape can alias inputs.
        assert spec["mutated_inputs"] == ["x", "z"]
        assert spec[_EFFECTFUL]


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
def test_selected_call_write_survives_discarded_output(monkeypatch) -> None:
    def step(x):
        before = x.clone()
        _write_selected_call(x)
        return before, x.clone()

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        run = torch.compile(step, backend="aot_eager", fullgraph=True, dynamic=False)
        for offset in (0, 1):
            backing = torch.arange(8.0)
            x = backing[offset::2]
            expected = backing.clone()
            if offset:
                expected[1::2] = 9
            before, after = run(x)
            torch.testing.assert_close(before, torch.arange(8.0)[offset::2])
            torch.testing.assert_close(after, expected[offset::2])
            torch.testing.assert_close(backing, expected)


def test_a_normalized_keyword_store_pins_its_nested_in_place_loop() -> None:
    x = torch.zeros(4, 8)
    with cpu_render_target():
        for flag in (False, True):
            bound = cpu_bind(_increment, (x, flag))
            specs = bound.config_spec.range_num_stages
            if _get_backend() == "triton":
                assert specs and specs[-1].pinned
            assert bound.to_code(helion.Config(block_sizes=[2, 4]))


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _existing_data_and_shape(x: torch.Tensor, out: torch.Tensor):
    for t in hl.tile(x.size(0)):
        loaded = x[t]
        also = loaded
        out[t] = torch.where(also >= 0, also, loaded + also.ndim)


@skipUnlessBackends(["triton"])
def test_numerical_alias_and_preexisting_value_paths(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    x = torch.arange(32, dtype=torch.float32).view(4, 8)[:, ::2]
    out = torch.empty_like(x)
    with cpu_render_target():
        _strided_copy(x, out, True)
        torch.testing.assert_close(out, x + 2)
        values = torch.tensor([-1.0, 2.0, -3.0, 4.0])
        result = torch.empty_like(values)
        _existing_data_and_shape(values, result)
        torch.testing.assert_close(result, torch.tensor([0.0, 2.0, -2.0, 4.0]))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
def test_functional_copy_proves_actual_independent_allocations_before_writing(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    x = torch.arange(32, dtype=torch.float32).view(4, 8)[:, ::2]
    dest = torch.zeros(4, 4)

    def step(src, out):
        _strided_copy(src, out, True)

    with cpu_render_target():
        call = torch.compile(step, backend="aot_eager", fullgraph=True)
        call(x, dest)
        torch.testing.assert_close(dest, x + 2)
        whole = torch.arange(16, dtype=torch.float32).view(4, 4)
        before = whole.clone()
        with pytest.raises(BackendCompilerFailed, match="cannot preserve"):
            call(whole, torch.from_dlpack(whole))
        torch.testing.assert_close(whole, before)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _not_one_reference(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor):
    for t in hl.tile(out.numel()):
        if t.begin > 0:
            other = x
        else:
            other = y
        out[t] = other[t]


def test_an_unproven_branch_does_not_acquire_a_storage_reference() -> None:
    x = torch.arange(8, dtype=torch.float32)
    with cpu_render_target(), pytest.raises(exc.TypeInferenceError):
        cpu_bind(_not_one_reference, (x, x + 10, torch.empty_like(x))).to_code(
            helion.Config(block_sizes=[4])
        )


@helion.kernel(static_shapes=True)
def _three_loops(
    x: torch.Tensor,
    out: torch.Tensor,
    y: torch.Tensor,
    dest: torch.Tensor,
    updates: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        layout = out
        out[tile] = x[tile] + layout.stride(0)
    for tile in hl.tile(y.size(0)):
        dest[tile] = y[tile]
    for tile in hl.tile(updates.size(0)):
        dst = updates
        hl.store(tensor=dst, index=[tile], value=dst[tile] + 1)
    return dest


@skipUnlessBackends(["triton"])
def test_short_saved_config_keeps_the_unpinned_loop_value() -> None:
    # Old configs omitted the first loop's AST pin; the third loop's new
    # storage-based pin must consume its old slot before zeroing the value.
    with cpu_render_target():
        args = tuple(torch.empty(size) for size in (16, 16, 32, 32, 24))
        spec = cpu_bind(_three_loops, args).config_spec
        assert [s.pinned for s in spec.range_num_stages] == [True, False, True]
        config = spec.normalized_config(
            helion.Config(
                block_sizes=[8, 8, 8],
                pid_type="persistent_blocked",
                range_num_stages=[3, 4],
            )
        )
    assert config.range_num_stages == [0, 3, 0]


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _noncanonical_result(x: torch.Tensor):
    out = torch.empty_strided(
        (1, x.numel()), (2 * x.numel(), 1), dtype=x.dtype, device=x.device
    )
    for t in hl.tile(x.numel(), block_size=4):
        src = x
        out[0, t] = src[t]
    return out[:, 1:]


def test_unrepresented_output_layout_is_refused_during_capture() -> None:
    with cpu_render_target(), pytest.raises(RuntimeError, match="output layout"):
        infer_output_spec(_noncanonical_result, (torch.ones(4),))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _alias_prefetch(
    x: torch.Tensor, pos: torch.Tensor, out: torch.Tensor, alias: hl.constexpr
):
    for t in hl.tile(out.numel()):
        if alias:
            source = x
            row = pos
            hl.prefetch(source, [row, t])
        else:
            hl.prefetch(x, [pos, t])
        out[t] = x[0, t]


@skipUnlessBackends(["triton"])
def test_prefetch_preserves_the_input_pointer_and_the_implicit_scalar_index() -> None:
    args = (torch.zeros(2, 8), torch.zeros((), dtype=torch.int32), torch.empty(8))
    with (
        cpu_render_target(),
        mock.patch.object(
            CompileEnvironment, "ptx_capability", mock.PropertyMock(return_value=(9, 0))
        ),
    ):
        codes = [
            cpu_bind(_alias_prefetch, (*args, flag)).to_code(
                helion.Config(block_sizes=[4]), output_origin_lines=False
            )
            for flag in (False, True)
        ]
    assert any("prefetch." in c for c in codes[0].splitlines())
    assert codes[0] == codes[1]


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _read_alias_beside_a_write_by_keyword(x: torch.Tensor, peer: torch.Tensor):
    result = torch.empty_like(peer)
    for t in hl.tile(peer.numel()):
        a = peer
        hl.store(tensor=x, index=[t], value=hl.full([t], 1, dtype=x.dtype))
        result[t] = a[t]
    return result


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
def test_another_write_is_not_lost_when_a_named_read_becomes_capturable(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.zeros(4)
        other = torch.arange(4, dtype=torch.float32)
        call = torch.compile(
            _read_alias_beside_a_write_by_keyword, backend="aot_eager", fullgraph=True
        )
        torch.testing.assert_close(call(x, other), other)
        torch.testing.assert_close(x, torch.ones_like(x))
        x.zero_()
        with pytest.raises(BackendCompilerFailed, match="cannot preserve"):
            call(x, torch.from_dlpack(x))
        torch.testing.assert_close(x, torch.zeros_like(x))


@helion.kernel(static_shapes=False, autotune_effort="none")
def _unmarked_singleton_output(x: torch.Tensor):
    result = torch.empty_strided(
        (1, x.numel()), (2 * x.numel(), 1), dtype=x.dtype, device=x.device
    )
    for t in hl.tile(x.numel(), block_size=4):
        result[0, t] = x[t]
    return result


@pytest.mark.skipif(
    not requires_torch_version("2.11"), reason="requires the Helion HOP fake"
)
def test_unmarked_output_fake_keeps_its_singleton_stride() -> None:
    with cpu_render_target():
        x = torch.ones(4)
        spec = infer_output_spec(_unmarked_singleton_output, (x,))
        assert "_device_host_alias_mutation" not in spec
        (fake,) = helion_kernel_wrapper_mutation_fake(
            kernel_idx=0, constant_args={}, tensor_args={"x": x}, output_spec=spec
        )
        assert fake.stride() == (8, 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
@pytest.mark.parametrize("graph_backend", ["eager", "aot_eager"])
def test_compound_output_size_stride_and_scalar_share_a_dynamic_graph(
    monkeypatch,
    graph_backend,
) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def rows(x, dims):
        assert x.size(1) == dims[0]
        n = x.size(0) + 1
        out = torch.empty_strided((1, n), (2 * n, 1), dtype=x.dtype, device=x.device)
        for t in hl.tile(n, block_size=4):
            out[0, t] = hl.full([t], 1, dtype=x.dtype)
        return out, n, n // 2, n / 2

    def read(x):
        out, count, half, ratio = rows(x, [8])
        return out + count, out.size(1), out.stride(0), half, ratio

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        backend = CompileCounterWithBackend(graph_backend)
        call = torch.compile(read, backend=backend, dynamic=True, fullgraph=True)
        for n in (3, 4):
            result, width, pitch, half, ratio = call(torch.zeros(n, 8))
            assert (width, pitch) == (n + 1, 2 * (n + 1))
            assert (half, ratio) == ((n + 1) // 2, (n + 1) / 2)
            torch.testing.assert_close(result, torch.full((1, n + 1), n + 2.0))
        assert backend.frame_count == 1


@pytest.mark.cuda
def test_native_stable_alias_preserves_strides_values_and_effects(
    request: pytest.FixtureRequest,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    capture_backend = "inductor"
    if _get_backend() == "tileir":
        from triton.runtime import driver

        # Stock Inductor's Triton launcher needs KernelMetadata.shared, which
        # TileIR does not expose. Keep native Helion and functionalized AOT
        # coverage on this backend, and preserve the active fork driver.
        active_driver = driver.active
        request.addfinalizer(lambda: driver.set_active(active_driver))
        capture_backend = "aot_eager"
    original = torch.arange(32, device=DEVICE, dtype=torch.float32)
    view = original.reshape(4, 8)[:, ::2]
    out = torch.empty_like(view)
    _strided_copy(view, out, True)
    torch.testing.assert_close(out, view + 2, rtol=0, atol=0)
    backing = original.clone()
    target = backing.reshape(4, 8)[:, ::2]
    _increment(target, True)
    wanted = original.clone().reshape(4, 8)
    wanted[:, ::2] += 1
    torch.testing.assert_close(backing, wanted.reshape(-1), rtol=0, atol=0)

    def step(a, b):
        _strided_copy(a, b, True)
        return b

    call = torch.compile(step, backend=capture_backend, fullgraph=True)
    received = call(view, out)

    # A separate Python consumer for each kernel also gives Dynamo independent
    # cache entries when a worker has already exercised another backend.
    offset_input = torch.arange(5, dtype=torch.float32, device=DEVICE)[1:]
    one, two = torch.compile(
        lambda x: _runtime_result_choice(x),
        backend=capture_backend,
        fullgraph=True,
        dynamic=False,
    )(offset_input)
    torch.testing.assert_close(one, offset_input + 1)
    torch.testing.assert_close(two, offset_input + 2)
    first, last = torch.compile(
        lambda x: _unrolled_result_choice(x),
        backend=capture_backend,
        fullgraph=True,
        dynamic=False,
    )(offset_input)
    torch.testing.assert_close(first, offset_input + 1)
    torch.testing.assert_close(last, offset_input + 2)

    strided = torch.arange(16, dtype=torch.float32, device=DEVICE)[::2]
    named_output = torch.empty_like(strided)
    for spelling in range(3):
        _saved_layout_method_beside_a_new_storage_name(strided, named_output, spelling)
        torch.testing.assert_close(named_output, strided + 2)

    preserved = torch.compile(
        lambda x: _known_dtype_field(x),
        backend=capture_backend,
        fullgraph=True,
        dynamic=False,
    )(strided)
    torch.testing.assert_close(preserved, strided)
    with pytest.raises(exc.TypeInferenceError, match="copied layout"):
        _layout_through_multiple_copies(strided, named_output, True)

    _inline_and_direct_tensor_containers(strided, named_output, False)
    torch.testing.assert_close(named_output, strided + 2)
    with pytest.raises(exc.TypeInferenceError, match="copied layout"):
        _inline_and_direct_tensor_containers(strided, named_output, True)

    _repeated_static_keyword(strided, named_output)
    torch.testing.assert_close(named_output, strided + 1)
    _direct_container_binding((strided,), named_output)
    torch.testing.assert_close(named_output, strided + 2)

    aten_size_result = torch.compile(
        lambda x: _aten_size_is_preserved(x),
        backend=capture_backend,
        fullgraph=True,
        dynamic=False,
    )(strided)
    torch.testing.assert_close(aten_size_result, strided)
    with pytest.raises(
        exc.TypeInferenceError, match="copied layout|proven host tensor"
    ):
        _branch_chosen_container_layout(
            strided, (strided, strided.clone()), named_output
        )

    _straight_unpacked_inputs((strided, strided), named_output)
    torch.testing.assert_close(named_output, strided + 2 + strided.numel())
    with pytest.raises(
        exc.TypeInferenceError, match="copied layout|proven host tensor"
    ):
        _branch_chosen_container_layout(
            strided, (strided, strided.clone()), named_output, True
        )

    def repeated_values(x):
        first, second = _dynamic_duplicate_result(x, True)
        return first, second, first is second

    repeated = torch.compile(
        repeated_values, backend=capture_backend, fullgraph=True, dynamic=True
    )
    for size in (4, 8):
        values = torch.arange(size, dtype=torch.float32, device=DEVICE)
        first, second, same = repeated(values)
        assert same and first is second
        torch.testing.assert_close(first, values)
    compiled_matrix = torch.compile(
        lambda x: _dynamic_matrix_destination(x),
        backend=capture_backend,
        fullgraph=True,
        dynamic=True,
    )
    for width in (4, 8):
        matrix = torch.zeros((2, width), dtype=torch.float32, device=DEVICE)
        compiled_matrix(matrix)
        torch.testing.assert_close(matrix, torch.ones_like(matrix))
    assert received.data_ptr() == out.data_ptr()
    torch.testing.assert_close(received, view + 2, rtol=0, atol=0)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _dict_with_a_written_argument(x: torch.Tensor, alias: hl.constexpr):
    for t in hl.tile(x.numel()):
        if alias:
            dst = x
            dst[t] = dst[t] + 1
        else:
            x[t] = x[t] + 1
    return {"out": x}


@skipUnlessBackends(["triton"])
def test_restoring_an_input_alias_preserves_the_returned_dictionary(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        for alias in (False, True):
            tensor = torch.zeros(4)
            result = torch.compile(
                _dict_with_a_written_argument, backend="aot_eager", fullgraph=True
            )(tensor, alias)
            assert set(result) == {"out"} and result["out"] is tensor
            torch.testing.assert_close(tensor, torch.ones_like(tensor))


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _write_and_return_fresh(x: torch.Tensor):
    out = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        dst = x
        v = hl.full([t], 1, dtype=x.dtype)
        dst[t] = v
        out[t] = v
    return out


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
def test_a_later_frame_input_cannot_observe_an_unpublished_alias_write(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def step(x, b):
        return (_write_and_return_fresh(x) * b).sum()

    x = torch.zeros(4)
    with cpu_render_target():
        call = torch.compile(step, backend="aot_eager", fullgraph=True)
        assert call(x, torch.ones_like(x)).item() == 4
        x.zero_()
        with pytest.raises(BackendCompilerFailed, match="another Dynamo graph input"):
            call(x, torch.from_dlpack(x))
        torch.testing.assert_close(x, torch.zeros_like(x))


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[1]))
def _writes_absolute_first(x: torch.Tensor):
    first = x.as_strided((1,), (1,), 0)
    for t in hl.tile(1):
        local = first
        local[t] = hl.full([t], 11.0, dtype=x.dtype)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _host_write_with_new_read(x: torch.Tensor, y: torch.Tensor):
    x.zero_()
    result = torch.empty_like(y)
    for t in hl.tile(y.numel()):
        source = y
        result[t] = source[t]
    return result


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _container_owner(peers: tuple[torch.Tensor, ...]):
    x = peers[0]
    out = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        source = x
        out[t] = source[t]
    return out, x


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _fresh_offset_join(x: torch.Tensor, choice: int):
    buf = torch.empty(5, dtype=x.dtype, device=x.device)
    if choice > 0:
        selected = buf[:4]
    else:
        selected = buf[1:5]
    for t in hl.tile(4):
        source = x
        selected[t] = source[t]
    return selected


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
def test_actual_view_and_fixed_graph_input_are_checked_before_any_write(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def absolute_source(x):
        _writes_absolute_first(x[1:])

    full = torch.arange(5, dtype=torch.float32)
    before = full.clone()
    torch._dynamo.reset()
    with pytest.raises(BackendCompilerFailed, match="cannot preserve"):
        torch.compile(absolute_source, backend="aot_eager", fullgraph=True)(full)
    torch.testing.assert_close(full, before)
    fixed = torch.zeros(4)
    torch._dynamo.mark_static_address(fixed, guard=True)
    separate = torch.arange(4, dtype=torch.float32)
    call = torch.compile(
        _read_alias_beside_a_write_by_keyword, backend="aot_eager", fullgraph=True
    )
    torch.testing.assert_close(call(fixed, separate), separate)
    torch.testing.assert_close(fixed, torch.ones_like(fixed))
    fixed.zero_()
    with pytest.raises(BackendCompilerFailed, match="cannot preserve"):
        torch.compile(
            _read_alias_beside_a_write_by_keyword, backend="aot_eager", fullgraph=True
        )(fixed, torch.from_dlpack(fixed))
    torch.testing.assert_close(fixed, torch.zeros_like(fixed))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
def test_host_mutations_are_not_lost(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def caller(x, y):
        _host_write_with_new_read(x, y)
        return x

    x = torch.ones(4)
    y = torch.ones_like(x)
    with pytest.raises(BackendCompilerFailed, match="cannot preserve"):
        torch.compile(caller, backend="aot_eager", fullgraph=True)(x, y)
    torch.testing.assert_close(x, torch.ones_like(x))


def test_container_return_keeps_identity_and_joined_offset_is_refused() -> None:
    x = torch.ones(4)
    with cpu_render_target():
        # A direct return now has a real caller identity, while a
        # run-time choice of two offsets still has no single layout.
        spec = infer_output_spec(_container_owner, ((x,),))
        assert spec["direct_aliases"] == {1: "peers.0"}
        assert spec["mutated_inputs"] == []
        with pytest.raises(RuntimeError, match="output layout|output dimension"):
            infer_output_spec(_fresh_offset_join, (x, 1))


@skipUnlessBackends(["triton"])
def test_new_nested_pipeline_pin_does_not_depend_on_a_pytorch_storage_wrapper() -> None:
    base = torch.ones(4, 4)
    with cpu_render_target():
        for other in (base.view_as(base), torch.from_dlpack(base), base.clone()):
            spec = cpu_bind(_strided_copy, (base, other, True)).config_spec
            assert spec.range_num_stages and spec.range_num_stages[-1].pinned


@helion.kernel(static_shapes=False, autotune_effort="none")
def _dynamic_matrix_destination(x: torch.Tensor):
    for r, c in hl.tile(x.size(), block_size=[2, 4]):
        dst = x
        dst[r, c] = dst[r, c] + 1


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _operator_write_with_new_read(x: torch.Tensor, y: torch.Tensor, form: hl.constexpr):
    if form == 0:
        torch.ops.aten.zero_.default(x)
    elif form == 1:
        torch.relu_(x)
    elif form == 2:
        torch.nn.functional.relu(x, inplace=True)
    elif form == 3:
        outputs = {"out": x}
        torch.add(y, y, **outputs)
    elif form == 4:
        operands = (x,)
        torch.relu_(*operands)
    elif form == 5:
        clear = x.zero_
        clear()
    elif form == 6:
        target = x
        target += 1
    elif form == 7:
        operator.iadd(x, 1)
    elif form == 8:
        operator.setitem(x, 0, 7)
    elif form == 9:
        items = (x,)
        for target in items:
            target += 1

    out = torch.empty_like(y)
    for t in hl.tile(y.numel()):
        source = y
        out[t] = source[t]
    return out


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
def test_host_function_and_schema_mutations_refuse_before_elimination(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def caller(x, y, form):
        _operator_write_with_new_read(x, y, form)
        return x

    call = torch.compile(caller, backend="aot_eager", fullgraph=True)
    # Native schemas, bound methods, Python functions, argument expansion,
    # and augmented/item writes enter host type propagation differently.
    for form in range(10):
        x = torch.full((4,), -1.0)
        with pytest.raises(RuntimeError, match="cannot preserve"):
            call(x, torch.ones_like(x), form)
        torch.testing.assert_close(x, torch.full_like(x, -1))
    # The last constexpr choice has no host write.
    x = torch.zeros(4)

    def read_only(x, y):
        _operator_write_with_new_read(x, y, 10)
        return x

    torch.testing.assert_close(
        torch.compile(read_only, backend="aot_eager", fullgraph=True)(
            x, torch.ones_like(x)
        ),
        x,
    )


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires functional Helion HOP capture",
)
def test_constant_graph_tensor_checks_the_guardable_writer(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    peer = torch.arange(4, dtype=torch.float32)

    @torch.compiler.assume_constant_result
    def constant_peer():
        return peer

    def read_and_write(dst):
        return _read_alias_beside_a_write_by_keyword(dst, constant_peer())

    call = torch.compile(read_and_write, backend="aot_eager", fullgraph=True)
    dst = torch.zeros_like(peer)
    torch.testing.assert_close(call(dst), peer)
    torch.testing.assert_close(dst, torch.ones_like(dst))
    before = peer.clone()
    with pytest.raises(BackendCompilerFailed, match="cannot preserve"):
        call(torch.from_dlpack(peer))
    torch.testing.assert_close(peer, before)


_GLOBAL_RESULT = torch.ones(4)


@helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4]))
def _dynamic_duplicate_result(x: torch.Tensor, alias: hl.constexpr):
    out = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        if alias:
            source = x
            out[t] = source[t]
        else:
            out[t] = x[t]
    return out, out


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _paired_result_identity(
    x: torch.Tensor, duplicate: hl.constexpr, alias: hl.constexpr
):
    out = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        if alias:
            src = x
            out[t] = src[t]
        else:
            out[t] = x[t]
    other = out if duplicate else _GLOBAL_RESULT
    return out, other


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _returns_one_global_twice(x: torch.Tensor):
    out = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        out[t] = x[t]
    return _GLOBAL_RESULT, _GLOBAL_RESULT


def test_external_hop_result_requires_a_known_identity() -> None:
    with (
        cpu_render_target(),
        pytest.raises(RuntimeError, match="output layout|output identity"),
    ):
        infer_output_spec(_paired_result_identity, (torch.ones(4), False, True))

    with cpu_render_target():
        assert "repeated_outputs" not in infer_output_spec(
            _returns_one_global_twice, (torch.ones(4),)
        )


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
@pytest.mark.parametrize("alias", (False, True))
def test_same_produced_result_keeps_python_identity(alias, monkeypatch) -> None:
    from torch._inductor.utils import fresh_cache
    from triton.runtime.jit import JITFunction

    def observe(x):
        first, second = _dynamic_duplicate_result(x, alias)
        return first is second

    with cpu_render_target(), fresh_cache():
        x = torch.ones(4)
        # The full CI suite may already have imported this generated wrapper
        # as a native JIT function before another test enables the interpreter.
        if alias:
            with monkeypatch.context() as prime:
                prime.setenv("TRITON_INTERPRET", "0")
                _dynamic_duplicate_result.reset()
                wrapper = _dynamic_duplicate_result.bind((x, alias)).compile_config()
                assert any(
                    isinstance(value, JITFunction)
                    for value in inspect.getclosurevars(wrapper).globals.values()
                )
        use_triton_cpu_interpreter(monkeypatch)
        assert observe(x)
        assert torch.compile(observe, backend="aot_eager", fullgraph=True)(x)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="torch-compile-unmarked-output-layout"
)
def test_unmarked_global_result_keeps_python_identity(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def observe(x):
        _, second = _paired_result_identity(x, False, False)
        return second is _GLOBAL_RESULT

    with cpu_render_target():
        x = torch.ones(4)
        assert observe(x)
        assert torch.compile(observe, backend="aot_eager", fullgraph=True)(x)


@helion.kernel(static_shapes=True)
def _keyword_write_in_sibling(
    x: torch.Tensor, out: torch.Tensor, updates: torch.Tensor
):
    for t in hl.tile(x.numel()):
        src = x
        out[t] = src[t]
    for t in hl.tile(updates.numel()):
        hl.store(tensor=updates, index=[t], value=updates[t] + 1)


@skipUnlessBackends(["triton"])
def test_same_input_keyword_mutation_pins_a_sibling_without_a_resolved_name() -> None:
    with cpu_render_target():
        spec = cpu_bind(
            _keyword_write_in_sibling, (torch.empty(8), torch.empty(8), torch.empty(16))
        ).config_spec
        assert [s.pinned for s in spec.range_num_stages] == [True, True]


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _runtime_result_choice(x: torch.Tensor):
    a = torch.empty_like(x)
    b = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        a[t] = x[t] + 1
        b[t] = x[t] + 2
    return a, (a if x.storage_offset() == 0 else b)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _duplicate_list(x: torch.Tensor):
    out = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        out[t] = x[t] + 1
    return [out, out]


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
def test_a_sampled_conditional_result_stays_distinct_and_output_list_is_mutable(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def sample(x):
        first, second = _runtime_result_choice(x)
        return first + second

    def mutable(x):
        result = _duplicate_list(x)
        result *= 2
        return result[0] is result[3], result[0]

    with cpu_render_target():
        x = torch.arange(5, dtype=torch.float32)[1:]
        assert "repeated_outputs" not in infer_output_spec(_runtime_result_choice, (x,))
        torch.testing.assert_close(
            torch.compile(sample, backend="aot_eager", fullgraph=True)(x), 2 * x + 3
        )
        same, value = torch.compile(mutable, backend="aot_eager", fullgraph=True)(x)
        assert same
        torch.testing.assert_close(value, x + 1)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _split_storage_and_layout_names(x: torch.Tensor, out: torch.Tensor):
    for t in hl.tile(x.numel()):
        source = x
        layout = x
        out[t] = source[t] + layout.stride(0)


@skipUnlessBackends(["triton"])
def test_a_new_storage_reference_resolves_its_separate_layout_peer(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    x = torch.arange(16, dtype=torch.float32)[::2]
    out = torch.empty_like(x)
    with cpu_render_target():
        _split_storage_and_layout_names(x, out)
    torch.testing.assert_close(out, x + 2)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
def test_a_constexpr_choice_can_prove_two_return_names_agree(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def same(x, alias):
        first, second = _paired_result_identity(x, True, alias)
        return first is second

    with cpu_render_target():
        call = torch.compile(same, backend="aot_eager", fullgraph=True)
        x = torch.ones(4)
        assert call(x, True) and call(x, False)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _saved_layout_method_beside_a_new_storage_name(
    x: torch.Tensor, out: torch.Tensor, spelling: hl.constexpr
):
    for t in hl.tile(x.numel()):
        source = x
        layout = x
        if spelling == 0:
            stride = layout.stride
            offset = stride(0)
        elif spelling == 1:
            offset = torch.Tensor.stride(layout, 0)
        else:
            offset = getattr(layout, "stride")(0)  # noqa: B009
        out[t] = source[t] + offset


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _return_alias_across_metadata(x: torch.Tensor):
    out = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        out[t] = x[t] + 1
    other = out
    length = x.numel()
    return out, other, length


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
def test_saved_layout_and_return_alias_across_an_independent_read(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def same(x):
        first, second, n = _return_alias_across_metadata(x)
        return first is second, n

    with cpu_render_target():
        x = torch.arange(16, dtype=torch.float32)[::2]
        out = torch.empty_like(x)
        for spelling in range(3):
            _saved_layout_method_beside_a_new_storage_name(x, out, spelling)
            torch.testing.assert_close(out, x + 2)
        assert torch.compile(same, backend="aot_eager", fullgraph=True)(x) == (True, 8)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _offset_selects_result_dtype(x: torch.Tensor, alias: hl.constexpr):
    a = torch.empty_like(x)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        if alias:
            source = x
            a[t] = source[t] + 1
        else:
            a[t] = x[t] + 1
        b[t] = x[t].to(torch.int32) + 2
    return a, (a if x.storage_offset() == 0 else b)


def test_new_capture_does_not_claim_an_offset_selected_result_dtype() -> None:
    with (
        cpu_render_target(),
        pytest.raises(RuntimeError, match="selected by storage offset"),
    ):
        infer_output_spec(
            _offset_selects_result_dtype,
            (torch.arange(5, dtype=torch.float32)[1:], True),
        )


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="torch-compile-unmarked-output-layout"
)
def test_unmarked_offset_selected_dtype_matches_eager(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def observe(x):
        _, other = _offset_selects_result_dtype(x, False)
        return other.dtype == torch.int32

    with cpu_render_target():
        x = torch.arange(5, dtype=torch.float32)[1:]
        assert observe(x)
        assert torch.compile(observe, backend="aot_eager", fullgraph=True)(x)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _unknown_layout_observer(x: torch.Tensor, out: torch.Tensor, alias: hl.constexpr):
    for t in hl.tile(x.numel()):
        source = x
        if alias:
            layout = x
            flag = layout.is_contiguous()
        else:
            flag = x.is_contiguous()
        out[t] = source[t] + flag


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _named_offset_result(x: torch.Tensor):
    field = "storage_offset"
    offset = getattr(x, field)()
    a = torch.empty_like(x)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        src = x
        a[t] = src[t]
        b[t] = src[t].to(torch.int32)
    return a if offset == 0 else b


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _unrolled_result_choice(x: torch.Tensor):
    a = torch.empty_like(x)
    b = torch.empty_like(x)
    for t in hl.tile(x.numel()):
        a[t] = x[t] + 1
        b[t] = x[t] + 2
    pick = a if x.storage_offset() == 0 else b
    for item in (a, pick):
        last = item
    return a, last


@skipUnlessBackends(["triton"])
def test_a_remaining_layout_observer_or_nonliteral_offset_cannot_use_the_sample(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.arange(16, dtype=torch.float32)[::2]
        out = torch.empty_like(x)
        with pytest.raises(exc.TypeInferenceError, match="copied layout"):
            _unknown_layout_observer(x, out, True)
        _unknown_layout_observer(x, out, False)
        torch.testing.assert_close(out, x)
        with pytest.raises(RuntimeError, match="selected by storage offset"):
            infer_output_spec(_named_offset_result, (x,))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
def test_static_unrolling_keeps_every_reaching_output_assignment(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def values(x):
        first, second = _unrolled_result_choice(x)
        return first + second

    with cpu_render_target():
        x = torch.arange(5, dtype=torch.float32)[1:]
        assert "repeated_outputs" not in infer_output_spec(
            _unrolled_result_choice, (x,)
        )
        torch.testing.assert_close(
            torch.compile(values, backend="aot_eager", fullgraph=True)(x), 2 * x + 3
        )


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _layout_through_multiple_copies(
    x: torch.Tensor, out: torch.Tensor, packed: hl.constexpr
):
    for t in hl.tile(x.numel()):
        source = x
        first = x
        if packed:
            holder = (first,)
            layout = holder[0]
        else:
            second = first
            layout = second
        out[t] = source[t] + layout.stride(0)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _class_offset_result(x: torch.Tensor):
    field = "storage_offset"
    off = getattr(torch.Tensor, field)(x)
    a = torch.empty_like(x)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        src = x
        a[t] = src[t]
        b[t] = src[t].to(torch.int32)
    return a if off == 0 else b


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _known_dtype_field(x: torch.Tensor):
    field = "dtype"
    out = torch.empty(x.size(), dtype=getattr(x, field), device=x.device)
    for t in hl.tile(x.numel()):
        src = x
        out[t] = src[t]
    return out


@skipUnlessBackends(["triton"])
def test_new_storage_refuses_transitive_layout_and_class_offset_but_accepts_known_dtype(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.arange(8, dtype=torch.float32)[::2]
        for packed in (False, True):
            with pytest.raises(exc.TypeInferenceError, match="copied layout"):
                _layout_through_multiple_copies(x, torch.empty_like(x), packed)
        with pytest.raises(RuntimeError, match="selected by storage offset"):
            infer_output_spec(_class_offset_result, (x,))
        assert "leaf_specs" in infer_output_spec(_known_dtype_field, (x,))


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _inline_and_direct_tensor_containers(
    x: torch.Tensor, out: torch.Tensor, copy: hl.constexpr
):
    for t in hl.tile(x.numel()):
        source = x
        if copy:
            first = x
            value = [first][0].stride(0)
        else:
            holder = [x]
            value = holder[0].stride(0)
        out[t] = source[t] + value


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _unsupported_view_field(x: torch.Tensor):
    field = "_is_view"
    observation = getattr(x, field)()
    a = torch.empty_like(x)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        source = x
        a[t] = source[t]
        b[t] = source[t].to(torch.int32)
    return b if observation else a


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _shadowed_metadata_field(x: torch.Tensor):
    field = "dtype"

    def read(field):
        return getattr(x, field)()

    off = read("storage_offset")
    a = torch.empty(x.size(), dtype=getattr(x, field), device=x.device)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        source = x
        a[t] = source[t]
        b[t] = source[t].to(torch.int32)
    return a if off == 0 else b


@skipUnlessBackends(["triton"])
def test_inline_copied_containers_decline_while_original_inputs_keep_their_layout(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.arange(8, dtype=torch.float32)[::2]
        out = torch.empty_like(x)
        with pytest.raises(exc.TypeInferenceError, match="copied layout"):
            _inline_and_direct_tensor_containers(x, out, True)
        _inline_and_direct_tensor_containers(x, out, False)
        torch.testing.assert_close(out, x + 2)
        with pytest.raises(RuntimeError, match="selected by storage offset"):
            infer_output_spec(_unsupported_view_field, (x,))
        # The existing HOP validator can reject the nested return before
        # the dedicated shadowed-field guard is reached.
        with pytest.raises(
            RuntimeError,
            match="Return statements inside control flow|selected by storage offset",
        ):
            infer_output_spec(_shadowed_metadata_field, (x,))


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _unsupported_writer(x: torch.Tensor):
    for t in hl.tile(x.numel()):
        dst = x
        first = x
        dst[t] = hl.full([t], [first][0].stride(0), dtype=x.dtype)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
def test_an_unproven_named_store_cannot_disappear_on_the_legacy_route(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def ignored(x):
        _unsupported_writer(x)
        return x

    with cpu_render_target():
        x = torch.zeros(4)
        with pytest.raises(BackendCompilerFailed, match="cannot preserve"):
            torch.compile(ignored, backend="aot_eager", fullgraph=True)(x)
        torch.testing.assert_close(x, torch.zeros_like(x))


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _incomplete_keyword_writer(x: torch.Tensor, y: torch.Tensor):
    for t in hl.tile(x.numel()):
        src = x
        dst = y
        hl.store(tensor=dst, index=[t], value=src[t] + [dst][0].stride(0))


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _repeated_static_keyword(x: torch.Tensor, out: torch.Tensor):
    for t in hl.tile(x.numel()):
        dst = out
        for extra in (0, 1):
            hl.store(tensor=dst, index=[t], value=x[t] + extra)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _direct_container_binding(inputs: tuple[torch.Tensor, ...], out: torch.Tensor):
    for t in hl.tile(out.numel()):
        layout = inputs[0]
        dst = out
        dst[t] = layout[t] + layout.stride(0)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _dispatcher_offset(x: torch.Tensor):
    off = torch.ops.aten.sym_storage_offset.default(x)
    a = torch.empty_like(x)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        source = x
        a[t] = source[t]
        b[t] = source[t].to(torch.int32)
    return a if off == 0 else b


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"),
    reason="requires the Helion HOP fake",
)
def test_incomplete_storage_write_static_repeats_and_original_container_item(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def keep(x, y):
        _incomplete_keyword_writer(x, y)
        return y

    with cpu_render_target():
        x = torch.arange(8, dtype=torch.float32)[::2]
        y = torch.full_like(x, -5)
        with pytest.raises(BackendCompilerFailed, match="cannot preserve"):
            torch.compile(keep, backend="aot_eager", fullgraph=True)(x, y)
        torch.testing.assert_close(y, torch.full_like(y, -5))
        with pytest.raises(RuntimeError, match="selected by storage offset"):
            infer_output_spec(_dispatcher_offset, (x,))
        _repeated_static_keyword(x, y)
        torch.testing.assert_close(y, x + 1)
        _direct_container_binding((x,), y)
        torch.testing.assert_close(y, x + 2)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _branch_chosen_container_layout(
    x: torch.Tensor,
    views: tuple[torch.Tensor, ...],
    out: torch.Tensor,
    unpack: hl.constexpr = False,
):
    for t in hl.tile(x.numel()):
        src = x
        if unpack:
            layout, spare = views
            if t.begin > 0:
                spare, layout = views
        else:
            layout = views[0]
            if t.begin > 0:
                layout = views[1]
        out[t] = src[t] + layout.stride(0)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _custom_backing_size(x: torch.Tensor):
    size = torch.ops.helion_test_alias_metadata.size.default(x)
    a = torch.empty_like(x)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        src = x
        a[t] = src[t]
        b[t] = src[t].to(torch.int32)
    return a if size == x.numel() * x.element_size() else b


@skipUnlessBackends(["triton"])
def test_unmodeled_container_join_and_qualified_metadata_schema(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    x = torch.arange(16, dtype=torch.float32)[::2]
    out = torch.empty_like(x)
    with cpu_render_target():
        for unpack in (False, True):
            with pytest.raises(
                exc.TypeInferenceError, match="copied layout|proven host tensor"
            ):
                _branch_chosen_container_layout(x, (x, x.clone()), out, unpack)
        _direct_container_binding((x,), out)
        torch.testing.assert_close(out, x + 2)
        with torch.library._scoped_library(
            "helion_test_alias_metadata", "FRAGMENT"
        ) as lib:
            lib.define("size(Tensor x) -> int")

            def backing_size(t: torch.Tensor) -> int:
                return t.untyped_storage().nbytes()

            lib.impl("size", backing_size, "CompositeExplicitAutograd")
            torch.library.register_fake(
                "helion_test_alias_metadata::size", backing_size, lib=lib
            )
            with pytest.raises(RuntimeError, match="selected by storage offset"):
                infer_output_spec(
                    _custom_backing_size, (torch.arange(5, dtype=x.dtype)[1:],)
                )


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _aten_size_is_preserved(x: torch.Tensor):
    extent = torch.ops.aten.sym_size.int(x, 0)
    out = torch.empty((extent,), device=x.device, dtype=x.dtype)
    for tile in hl.tile(x.numel()):
        src = x
        out[tile] = src[tile]
    return out


@skipUnlessBackends(["triton"])
def test_aten_size_remains_a_supported_cpu_capture() -> None:
    with cpu_render_target():
        x = torch.ones(4)
        assert (
            infer_output_spec(_aten_size_is_preserved, (x,))["leaf_specs"][0]["type"]
            == "tensor"
        )


def test_branch_projection_uses_the_prior_source_route_for_both_backends() -> None:
    with cpu_render_target():
        x = torch.arange(16, dtype=torch.float32)[::2]
        with pytest.raises(
            exc.TypeInferenceError, match="copied layout|proven host tensor"
        ):
            cpu_bind(
                _branch_chosen_container_layout,
                (x, (x, x.clone()), torch.empty_like(x)),
            ).to_code(helion.Config(block_sizes=[4]))
        direct = cpu_bind(_direct_container_binding, ((x,), torch.empty_like(x)))
        assert direct.to_code(helion.Config(block_sizes=[4]), output_origin_lines=False)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _mixed_custom_metadata(x: torch.Tensor):
    copied, count = torch.ops.helion_test_mixed_observer.observe.default(x)
    a = torch.empty_like(x)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        src = x
        a[t] = src[t] + copied[t]
        b[t] = src[t].to(torch.int32)
    return a if count == x.numel() * x.element_size() else b


@skipUnlessBackends(["triton"])
def test_a_custom_mixed_tensor_and_metadata_result_cannot_select_output_type() -> None:
    with (
        cpu_render_target(),
        torch.library._scoped_library("helion_test_mixed_observer", "FRAGMENT") as lib,
    ):
        lib.define("observe(Tensor x)->(Tensor,int)")

        def observe(x):
            return x.clone(), x.untyped_storage().nbytes()

        lib.impl("observe", observe, "CompositeExplicitAutograd")
        torch.library.register_fake(
            "helion_test_mixed_observer::observe", observe, lib=lib
        )
        x = torch.arange(5, dtype=torch.float32)[1:]
        with pytest.raises(RuntimeError, match="selected by storage offset"):
            infer_output_spec(_mixed_custom_metadata, (x,))


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _straight_unpacked_inputs(inputs: tuple[torch.Tensor, ...], out: torch.Tensor):
    for t in hl.tile(out.numel()):
        first, spare = inputs
        dst = out
        dst[t] = first[t] + first.stride(0) + spare.size(0)


@skipUnlessBackends(["triton"])
def test_a_single_unpacked_binding_keeps_the_original_tensor(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    x = torch.arange(8, dtype=torch.float32)[::2]
    y = torch.ones(4)
    out = torch.empty_like(x)
    with cpu_render_target():
        _straight_unpacked_inputs((x, y), out)
        torch.testing.assert_close(out, x + 2 + 4)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _unsafe_mutation_and_offset_result(x: torch.Tensor, y: torch.Tensor):
    y.zero_()
    offset = x.storage_offset()
    a = torch.empty_like(x)
    b = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.tile(x.numel()):
        src = x
        a[t] = src[t]
        b[t] = src[t].to(torch.int32)
    return a if offset == 0 else b


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not torch_compile_captures_kernel_hop("triton"), reason="requires the Helion HOP"
)
def test_metadata_refusal_precedes_mutation_even_without_functionalization(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def observe(x, y):
        return _unsafe_mutation_and_offset_result(x, y).dtype == torch.int32

    with cpu_render_target():
        x = torch.arange(5, dtype=torch.float32)[1:]
        for backend in ("eager", "aot_eager"):
            y = torch.ones(4)
            with pytest.raises(RuntimeError, match="selected by storage offset"):
                torch.compile(observe, backend=backend, fullgraph=True)(x, y)
            torch.testing.assert_close(y, torch.ones_like(y))
