from __future__ import annotations

import ast
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Protocol
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.input_view_layout import input_view_copy_facts
from helion._compiler.cute.memory_ops import cute_tensor_base_is_aligned
from helion._compiler.cute.memory_ops import cute_tensor_base_mod16
from helion._compiler.cute.memory_ops import tensor_has_specialized_base_alignment
from helion._compiler.cute.memory_ops import tensor_proven_base_alignment
from helion._compiler.cute.tcgen05.operand_prologue import _tensor_is_16b_aligned
from helion._compiler.runtime_tensor_guards import runtime_tensors_are_proven_disjoint
from helion._compiler.runtime_tensor_guards import runtime_tensors_have_disjoint_storage
from helion._compiler.runtime_tensor_guards import (
    tensor_pairs_with_proven_disjoint_storage,
)
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.tunable_fragments import load_host_function
import helion.language as hl
from helion.language import memory_ops

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion._compiler.compile_environment import CompileEnvironment
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel


def _loaded_tensors(bound: BoundKernel) -> list[torch.Tensor]:
    host = bound.host_function
    assert host is not None
    return [
        node.args[0].meta["val"]
        for graph in host.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is memory_ops.load
    ]


def _stored_tensors(bound: BoundKernel) -> list[torch.Tensor]:
    host = bound.host_function
    assert host is not None
    return [
        node.args[0].meta["val"]
        for graph in host.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is memory_ops.store
    ]


def _env(
    inputs: list[torch.Tensor], *, metadata: bool = True, static: bool = True
) -> CompileEnvironment:
    return cast(
        "CompileEnvironment",
        SimpleNamespace(
            settings=SimpleNamespace(static_shapes=static),
            compiler_fact_specialization_facts=frozenset({"input_tensor_metadata"})
            if metadata
            else frozenset(),
            input_sources=dict.fromkeys(inputs),
            tensor_input_source=lambda value: (
                "input" if any(value is item for item in inputs) else None
            ),
            backend=SimpleNamespace(
                dtype_str=lambda value: {
                    torch.float32: "cutlass.Float32",
                    torch.float16: "cutlass.Float16",
                }[value]
            ),
        ),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("offset", [0, 16, 32])
def test_view_uses_relative_input_pointer_displacement(
    dtype: torch.dtype, offset: int
) -> None:
    allocation = torch.empty(256, dtype=dtype)
    # A base can itself have a nonzero storage offset. Its alignment is the
    # guarded runtime data_ptr alignment, not the allocation's alignment.
    base = allocation[offset : offset + 128]
    view = base.view(8, 16).T
    with (
        patch(
            "helion._compiler.cute.input_view_layout.tensor_has_specialized_base_alignment",
            return_value=True,
        ) as guard,
        patch(
            "helion._compiler.cute.input_view_layout.pointer_preserving_views",
            return_value={view: base},
        ),
    ):
        facts = input_view_copy_facts(_env([base]), view)
    assert facts is not None
    assert facts.strides == (1, 16) and facts.alignment_bytes == 16
    assert guard.call_args is not None
    assert guard.call_args.args[1] is base


@pytest.mark.parametrize(
    "change",
    [
        "unaligned_view",
        "unaligned_input",
        "missing_metadata",
        "dynamic",
        "fresh",
        "ambiguous_alias",
        "reinterpret",
    ],
)
def test_view_proof_rejects_missing_or_ambiguous_facts(change: str) -> None:
    base = torch.empty(256)
    view = base[16:144].view(8, 16)
    inputs = [base]
    if change == "unaligned_view":
        view = base[1:129].view(8, 16)
    elif change == "fresh":
        view = torch.empty((8, 16))
    elif change == "ambiguous_alias":
        inputs.append(base[:])
    elif change == "reinterpret":
        view = base.view(torch.float16)
    env = _env(
        inputs, metadata=change != "missing_metadata", static=change != "dynamic"
    )
    with (
        patch(
            "helion._compiler.cute.input_view_layout.tensor_has_specialized_base_alignment",
            return_value=change != "unaligned_input",
        ),
        patch(
            "helion._compiler.cute.input_view_layout.pointer_preserving_views",
            return_value={view: base},
        ),
    ):
        assert input_view_copy_facts(env, view) is None


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _known_view(x: torch.Tensor) -> torch.Tensor:
    flat = x.view(-1)
    out = torch.empty_like(flat)
    for row in hl.tile(flat.numel()):
        out[row] = flat[row]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _asserted_view(x: torch.Tensor) -> torch.Tensor:
    assert x.size(1) == 4
    flat = x.view(-1)
    out = torch.empty_like(flat)
    for row in hl.tile(flat.numel()):
        out[row] = flat[row]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_attribute_view(x: torch.Tensor) -> torch.Tensor:
    y = x.T
    m, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = y[tile_m, tile_n]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_function_view(x: torch.Tensor) -> torch.Tensor:
    y = torch.transpose(torch.t(x), 0, 1).t()
    m, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = y[tile_m, tile_n]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _absolute_storage_view(x: torch.Tensor) -> torch.Tensor:
    flat = torch.as_strided(x, (x.numel(),), (1,), storage_offset=0)
    out = torch.empty_like(flat)
    for row in hl.tile(flat.numel()):
        out[row] = flat[row]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mutated_view(x: torch.Tensor) -> torch.Tensor:
    flat = x.view(-1)
    x.add_(1)
    out = torch.empty_like(flat)
    for row in hl.tile(flat.numel()):
        out[row] = flat[row]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _assert_mutated_view(x: torch.Tensor) -> torch.Tensor:
    flat = x.view(-1)
    assert x.add_(1).size(1) == 4
    out = torch.empty_like(flat)
    for row in hl.tile(flat.numel()):
        out[row] = flat[row]
    return out


@pytest.mark.parametrize(
    "kernel",
    [
        _known_view,
        _asserted_view,
        _transposed_attribute_view,
        _transposed_function_view,
        _absolute_storage_view,
        _mutated_view,
        _assert_mutated_view,
    ],
)
@skipUnlessBackends(["cute"])
def test_host_view_origin_and_effects_are_checked(kernel: Kernel[torch.Tensor]) -> None:
    bound = cpu_bind(kernel, (torch.empty((3, 4)),))
    host = bound.host_function
    assert host is not None
    source = _loaded_tensors(bound)[0]
    bound.env.compiler_fact_specialization_facts |= frozenset({"input_tensor_metadata"})
    with (
        bound.env,
        host,
        patch(
            "helion._compiler.cute.input_view_layout.tensor_has_specialized_base_alignment",
            return_value=True,
        ),
    ):
        facts = input_view_copy_facts(bound.env, source)
    assert (facts is not None) == (
        kernel
        in (
            _known_view,
            _asserted_view,
            _transposed_attribute_view,
            _transposed_function_view,
        )
    )


@skipUnlessBackends(["cute"])
def test_input_view_copy_facts_host_slices() -> None:
    """Relative static tensor slices (e.g. ``w[k0:k1]``) preserve 16-byte base
    alignment iff their relative byte offset is a multiple of 16; misaligned
    slices and tensor-indexed subscripts are declined."""

    @helion.kernel(static_shapes=True)
    def _aligned_slice(w: torch.Tensor) -> torch.Tensor:
        w1 = w[64:128]
        out = torch.empty_like(w1)
        for tile_m, tile_n in hl.tile(w1.size()):
            out[tile_m, tile_n] = w1[tile_m, tile_n]
        return out

    @helion.kernel(static_shapes=True)
    def _unaligned_slice(w: torch.Tensor) -> torch.Tensor:
        w1 = w[:, 1:65]
        out = torch.empty_like(w1)
        for tile_m, tile_n in hl.tile(w1.size()):
            out[tile_m, tile_n] = w1[tile_m, tile_n]
        return out

    @helion.kernel(static_shapes=True)
    def _unrelated_tensor_indexed_beside_view(
        w: torch.Tensor, other: torch.Tensor, idx: torch.Tensor
    ) -> torch.Tensor:
        _sel = other[idx]
        w1 = w.t()
        out = torch.empty_like(w1)
        for tile_m, tile_n in hl.tile(w1.size()):
            out[tile_m, tile_n] = w1[tile_m, tile_n]
        return out

    for kernel, args, expected in (
        (_aligned_slice, (torch.empty((128, 64), dtype=torch.bfloat16),), True),
        (_unaligned_slice, (torch.empty((128, 128), dtype=torch.bfloat16),), False),
        (
            _unrelated_tensor_indexed_beside_view,
            (
                torch.empty((128, 64), dtype=torch.bfloat16),
                torch.empty((128, 64), dtype=torch.bfloat16),
                torch.zeros((32,), dtype=torch.int64),
            ),
            True,
        ),
    ):
        bound = cpu_bind(kernel, args)
        host = bound.host_function
        assert host is not None
        source = _loaded_tensors(bound)[0]
        bound.env.compiler_fact_specialization_facts |= frozenset(
            {"input_tensor_metadata"}
        )
        with (
            bound.env,
            host,
            patch(
                "helion._compiler.cute.input_view_layout.tensor_has_specialized_base_alignment",
                return_value=True,
            ),
        ):
            facts = input_view_copy_facts(bound.env, source)
        assert (facts is not None) is expected


def test_absolute_view_cannot_use_the_residue_of_an_identical_input_pointer() -> None:
    # These arguments literally start at the same byte. Only the storage
    # starts differ, so they should share a binding even for absolute views.
    raw = torch.empty(264)
    first = raw[8:]
    second = torch.frombuffer(raw.numpy(), dtype=raw.dtype, offset=4)[7:]
    assert first.data_ptr() == second.data_ptr()
    assert torch.as_strided(second, second.shape, (1,), 0).data_ptr() % 16 == 4
    with cpu_target():
        bound = _absolute_storage_view.bind((first,))
        assert _absolute_storage_view.bind((second,)) is bound
    env = bound.env
    host = bound.host_function
    assert host is not None
    view = _loaded_tensors(bound)[0]
    with env, host:
        assert env.tensor_alignment_owner(view) is None
        assert not cute_tensor_base_is_aligned(env, view, 16)
        assert cute_tensor_base_mod16(env, view) is None
        assert tensor_proven_base_alignment(env, view) is None


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _column_sum(x: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
    if kind == "absolute":
        v = x.as_strided((2048, 764), (768, 1), 5)
    elif kind == "clone":
        v = x.clone().as_strided((2048, 764), (768, 1), x.storage_offset())
    elif kind == "in_place":
        x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4)
        v = x
    elif kind == "relative":
        v = x[5:].as_strided((2048, 764), (768, 1))
    elif kind == "same":
        x.as_strided_(x.shape, x.stride())
        v = torch.as_strided(
            x, (2048, 764), (768, 1), storage_offset=x.storage_offset()
        )
    else:
        v = x.clone().as_strided((2048, 764), (768, 1), 4)
    out = torch.empty([764], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(764):
        out[tile_c] = torch.sum(v[:, tile_c], dim=0)
    return out


def _column_config() -> helion.Config:
    return helion.Config(
        block_sizes=[64],
        num_threads=[16, 8],
        cute_vector_widths=[1, 4],
        reduction_loops=[128],
        cute_vloop_sink=True,
    )


@pytest.mark.parametrize(
    "kind, offset, packet",
    [
        ("absolute", 3, False),
        ("clone", 1, False),
        ("in_place", 4, False),
        ("relative", 3, True),
        ("same", 4, True),
        ("fresh", 1, True),
    ],
)
def test_column_packets_need_the_view_placement(
    kind: str, offset: int, packet: bool
) -> None:
    # An absolute offset 5 and a displacement 5 from the input both trace at
    # 20 bytes. Only the latter cancels the input's 12-byte residue.
    x = torch.empty(2048 * 768 + 8)[offset:]
    if kind == "in_place":
        x = x.as_strided((2048, 764), (768, 1))
    with cpu_target():
        bound = cpu_bind(_column_sum, (x, kind))
        code = bound.to_code(_column_config())
    assert ("_cute_load_v16b_if(" in code) is packet
    host = bound.host_function
    assert host is not None
    view = _loaded_tensors(bound)[0]
    with bound.env, host:
        assert cute_tensor_base_is_aligned(bound.env, view, 16) is packet
        if not packet:
            assert cute_tensor_base_mod16(bound.env, view) is None
            assert tensor_proven_base_alignment(bound.env, view) is None
            assert not tensor_has_specialized_base_alignment(bound.env, view, 16)


@pytest.mark.parametrize("conditional", [False, True])
def test_input_mutation_reaches_an_alias_even_when_the_trace_does_nothing(
    conditional: bool,
) -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def moved(
        x: torch.Tensor, alias: torch.Tensor, branch: hl.constexpr
    ) -> torch.Tensor:
        if branch:
            if x.storage_offset():
                x.as_strided_(x.shape, x.stride(), 1)
        else:
            torch.as_strided_(x, x.shape, x.stride(), x.storage_offset() // 4)
        out = torch.empty_like(alias)
        for row in hl.tile(alias.size(0)):
            out[row] = alias[row]
        return out

    x = torch.empty(132)[4:]
    bound = cpu_bind(moved, (x, x, conditional))
    host = bound.host_function
    assert host is not None
    view = _loaded_tensors(bound)[0]
    with bound.env, host:
        assert bound.env.tensor_alignment_owner(view) is None
        assert not tensor_has_specialized_base_alignment(bound.env, view, 16)
        assert not cute_tensor_base_is_aligned(bound.env, view, 16)
        assert tensor_proven_base_alignment(bound.env, view) is None


def test_in_place_offset_can_move_the_unselected_view_on_reuse() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def moved(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        first = w[:, :64]
        second = w[:, :64]
        target = (first, second)[x.storage_offset() // 4]
        target.as_strided_(target.shape, target.stride(), x.storage_offset() // 4)
        out = torch.empty_like(second)
        for m, n in hl.tile(second.size()):
            out[m, n] = second[m, n]
        return out

    # The same address at two different storage offsets. The second
    # call moves the second view even though the trace selected the first.
    raw = torch.empty(12)
    x = raw[4:]
    first = torch.frombuffer(raw.numpy(), dtype=raw.dtype, offset=16)
    w = torch.empty(64, 72)
    with cpu_target():
        bound = moved.bind((first, w))
        assert moved.bind((x, w)) is bound
    host = bound.host_function
    assert host is not None
    (view,) = _loaded_tensors(bound)
    with bound.env, host:
        assert not cute_tensor_base_is_aligned(bound.env, view, 16)
        assert tensor_proven_base_alignment(bound.env, view) is None


class _Limits(Protocol):
    dtype: torch.dtype
    fill: float | int
    start: int
    stop: int
    flags: tuple[int, ...]
    stride: int
    op: Callable[[torch.Tensor], torch.Tensor]
    method: str


_limits = cast("_Limits", ModuleType("limits"))
_copy = torch.clone


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _picked_transposed_attribute_view(x: torch.Tensor) -> torch.Tensor:
    y = (x[:, :64].T, x[:, 1:65].T)[_limits.start]
    m, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = y[tile_m, tile_n]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _picked_transposed_method_view(x: torch.Tensor) -> torch.Tensor:
    y = (x[:, :64].t(), x[:, 1:65].t())[_limits.start]
    m, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        out[tile_m, tile_n] = y[tile_m, tile_n]
    return out


@pytest.mark.parametrize(
    "kernel", [_picked_transposed_attribute_view, _picked_transposed_method_view]
)
@skipUnlessBackends(["cute"])
def test_a_transposed_view_that_the_wrapper_picks_gets_no_copy_facts(
    kernel: Kernel[torch.Tensor],
) -> None:
    """The binding does not key the index that picks the view, so a later
    call can launch the one that starts two bytes further on: its placement
    is not known, and neither spelling of the transpose is followed to the
    alignment of ``x``."""
    _limits.start = 0
    bound = cpu_bind(kernel, (torch.empty((64, 72), dtype=torch.float16),))
    host = bound.host_function
    assert host is not None
    source = _loaded_tensors(bound)[0]
    bound.env.compiler_fact_specialization_facts |= frozenset({"input_tensor_metadata"})
    with (
        bound.env,
        host,
        patch(
            "helion._compiler.cute.input_view_layout.tensor_has_specialized_base_alignment",
            return_value=True,
        ),
    ):
        assert not bound.env.tensor_placement_is_known(source)
        assert input_view_copy_facts(bound.env, source) is None


def test_conditional_fill_proves_freshness_without_assuming_zero() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def init(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if _limits.start == 0:
            rows = torch.zeros((8, 64), device=x.device)
        else:
            rows = torch.zeros((8, 64), device=x.device) + 1
        fixed = torch.zeros((8, 64), device=x.device)
        for i, j in hl.tile([8, 32]):
            rows[i, j] = x[i, j]
            fixed[i, j] = x[i, j]
        return rows, fixed

    x = torch.empty(8, 64)
    with cpu_target():
        _limits.start = 0
        bound = init.bind((x,))
        rows, fixed = _stored_tensors(bound)
        assert bound.env.tensor_storage_is_compiler_allocated(rows)
        assert not bound.env.tensor_storage_is_zero_filled_allocation(rows)
        assert bound.env.tensor_storage_is_zero_filled_allocation(fixed)
        host = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        _limits.start = 1
        assert init.bind((x,)) is bound
        result, _ = host(x)
        assert result[:, 32:].eq(1).all()


def test_unheld_fill_cannot_establish_zero_contents() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def init(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        a = torch.full((8, 64), _limits.fill, dtype=x.dtype, device=x.device)
        b = x.new_full((8, 64), fill_value=_limits.fill)
        c = torch.full_like(x, _limits.fill)
        fixed = torch.full_like(x, 0.0)
        for i, j in hl.tile([8, 32]):
            a[i, j] = x[i, j]
            b[i, j] = x[i, j]
            c[i, j] = x[i, j]
            fixed[i, j] = x[i, j]
        return a, b, c, fixed

    x = torch.empty(8, 64)
    with cpu_target():
        _limits.fill = 0.0
        bound = init.bind((x,))
        *variable, fixed = _stored_tensors(bound)
        assert bound.env.tensor_storage_is_zero_filled_allocation(fixed)
        assert not any(
            map(bound.env.tensor_storage_is_zero_filled_allocation, variable)
        )
        host = load_host_function(
            bound, bound.config_spec.default_config(), lambda *a, **kw: None
        )
        _limits.fill = 1.0
        assert init.bind((x,)) is bound
        assert all(t[:, 32:].eq(1).all() for t in host(x)[:3])


@pytest.mark.parametrize("form", ["positional", "keyword", "lookup", "fixed"])
def test_cast_with_an_unheld_dtype_can_write_its_input(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def write(x: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
        if kind == "fixed":
            out = x.to(torch.int32)
        elif kind == "keyword":
            out = x.to(dtype=_limits.dtype)
        elif kind == "lookup":
            out = (x.to,)[0](_limits.dtype)
        else:
            out = x.to(_limits.dtype)
        for i, j in hl.tile([8, 64]):
            out[i, j] = 2
        return out

    x = torch.empty(8, 64)
    args = (x, form)
    with cpu_target():
        _limits.dtype = torch.int32
        bound = write.bind(args)
        (out,) = _stored_tensors(bound)
        fixed = form == "fixed"
        assert bound.env.tensor_storage_is_compiler_allocated(out) == fixed
        assert (0 in bound.written_arg_indices(args)) != fixed
        host = load_host_function(bound, _row_packet_config(), lambda *a, **kw: None)
        assert host(*args).dtype == torch.int32
        _limits.dtype = x.dtype
        assert write.bind(args) is bound
        assert (host(*args) is x) != fixed


@pytest.mark.parametrize("allocated", [False, True])
def test_float_cast_of_a_selection_can_write_its_input(allocated: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def write(x: torch.Tensor, y: torch.Tensor, fresh: hl.constexpr) -> torch.Tensor:
        if fresh:
            picked = (x.new_empty((8, 64)), y)[_limits.start]
        else:
            picked = (x, y)[_limits.start]
        out = picked.float()
        for i, j in hl.tile([8, 64]):
            out[i, j] = 2
        return out

    x = torch.zeros(8, 64, dtype=torch.int32)
    y = torch.ones(8, 64)
    args = (x, y, allocated)
    with cpu_target():
        _limits.start = 0
        bound = write.bind(args)
        (out,) = _stored_tensors(bound)
        assert not bound.env.tensor_storage_is_compiler_allocated(out)
        assert 1 in bound.written_arg_indices(args)
        host = load_host_function(bound, _row_packet_config(), lambda *a, **kw: None)
        assert host(*args) is not y
        _limits.start = 1
        assert write.bind(args) is bound
        assert host(*args) is y


def test_template_dtype_through_a_callable_lookup() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def init(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        factory = (torch.empty,)[0]
        example = factory((1,), dtype=_limits.dtype, device=x.device)
        casted = (x.float if _limits.start == 0 else x.half)()
        a = example.new_zeros((8, 64))
        b = casted.new_zeros((8, 64))
        for i, j in hl.tile([8, 64]):
            a[i, j] = 1
            b[i, j] = 2
        return a, b

    x = torch.ones(1, dtype=torch.int32)
    with cpu_target():
        _limits.start, _limits.dtype = 0, torch.float32
        bound = init.bind((x,))
        config = _row_packet_config()
        code = bound.to_code(config)
        host = load_host_function(bound, config, lambda *a, **kw: None)
        assert [v.dtype for v in host(x)] == [torch.float32, torch.float32]
        _limits.start, _limits.dtype = 1, torch.int32
        assert init.bind((x,)) is bound
        assert [v.dtype for v in host(x)] == [torch.int32, torch.float16]
        for name, value in zip(("a", "b"), _stored_tensors(bound), strict=True):
            assert not bound.env.tensor_placement_is_known(value), name
            assert f"_cute_store_u32_vec({name}.iterator" not in code


def test_unheld_leading_extent_keeps_the_fill_and_row_packets() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def write(x: torch.Tensor) -> torch.Tensor:
        m = 8 + _limits.start
        rows = x.new_zeros((m, 64))
        for i, j in hl.tile([8, 64]):
            rows[i, j] = x[i, j]
        return rows

    x = torch.empty(8, 64)
    with cpu_target():
        _limits.start = 0
        bound = write.bind((x,))
        code = bound.to_code(_row_packet_config())
        assert "_cute_store_u32_vec(rows.iterator" in code
        assert "rows = x.new_zeros(" in ast.unparse(ast.parse(code))
        host = load_host_function(bound, _row_packet_config(), lambda *a, **kw: None)
        _limits.start = 1
        assert write.bind((x,)) is bound
        result = host(x)
        assert result.size(0) == 9
        assert result[-1].eq(0).all()


def _row_packet_config() -> helion.Config:
    return helion.Config(
        block_sizes=[1, 64], num_threads=[0, 16], cute_vector_widths=[1, 4]
    )


@pytest.mark.parametrize(
    "kind, aliases",
    [
        ("same", True),
        ("view", True),
        ("input_view", True),
        ("later_write", True),
        ("rebound", True),
        ("disjoint", False),
        ("disjoint_view", False),
        ("fixed", False),
    ],
)
def test_selected_output_preserves_store_order(kind: str, aliases: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def write(
        x: torch.Tensor, out: torch.Tensor, other: torch.Tensor, form: hl.constexpr
    ) -> torch.Tensor:
        choices = [x.new_zeros((8, 64)), other]
        if form == "same":
            rows = (x.new_zeros((8, 64)), out)[_limits.start]
        elif form == "fixed":
            rows = (x.new_zeros((8, 64)), out)[0]
        elif form == "input_view":
            rows = (other.view(8, 64), out)[_limits.start]
        elif form == "disjoint_view":
            rows = (other.view(8, 64), x.new_zeros((8, 64)))[_limits.start]
        elif form == "rebound":
            rows = x.new_zeros((8, 64))
            if _limits.start:
                rows = out
        else:
            rows = choices[_limits.start]
        if form == "later_write":
            choices[1] = x.new_zeros((8, 64))
        for i, j in hl.tile([8, 64]):
            out[i, j] = x[i, j] + 1
            rows[i, j] = 2 * x[i, j]
        return rows

    x = torch.full((8, 64), 3.0)
    out = torch.zeros_like(x)
    other = (
        out.view_as(out) if kind in ("view", "later_write") else torch.zeros_like(out)
    )
    args = x, out, other, kind
    config = _row_packet_config()
    with cpu_target():
        _limits.start = 0
        bound = write.bind(args)
        code = bound.to_code(config)
        host = load_host_function(bound, config, lambda *args, **kwargs: None)
        assert host(*args).untyped_storage() != out.untyped_storage()
        _limits.start = 1
        assert write.bind(args) is bound
        assert (host(*args).untyped_storage() == out.untyped_storage()) is aliases
        assert bound.host_function is not None
        with bound.env, bound.host_function:
            first, second = _stored_tensors(bound)
            pairs = tensor_pairs_with_proven_disjoint_storage(
                bound.env, {"out": first, "rows": second}
            )
            if kind == "input_view":
                # The span of other at entry cannot answer for the view
                # once the wrapper can instead pass out.
                assert not runtime_tensors_are_proven_disjoint(bound.env, first, second)
                assert not runtime_tensors_have_disjoint_storage(
                    bound.env, first, second, tuple(bound.env.input_sources.values())
                )
            assert bound.env.tensor_storage_is_compiler_allocated(second) is (
                kind == "fixed"
            )
    # A packet of out flushed after the scalar write to rows would
    # overwrite the second result on the next call.
    stores = [
        line
        for line in code.splitlines()
        if ".store(" in line or "_cute_store_u32_vec(" in line
    ]
    assert len(stores) >= 2, code
    if aliases:
        assert "out.iterator" in stores[0], code
        assert "rows.iterator" in stores[-1], code
        assert not pairs
    else:
        assert pairs
        assert "_cute_store_u32_vec(out.iterator" in code
        if kind == "fixed":
            assert "_cute_store_u32_vec(rows.iterator" in code
    assert "cute.arch.load(x.iterator" in code


def test_selected_store_precedes_a_second_read_of_its_possible_input() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def write(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        rows = (x.new_zeros((8, 64)), x)[_limits.start]
        for i, j in hl.tile([8, 64]):
            rows[i, j] = 2 * x[i, j]
            out[i, j] = x[i, j] + 1
        return rows

    args = torch.full((8, 64), 3.0), torch.empty(8, 64)
    config = _row_packet_config()
    with cpu_target():
        _limits.start = 0
        bound = write.bind(args)
        code = bound.to_code(config)
        host = load_host_function(bound, config, lambda *args, **kwargs: None)
        assert host(*args) is not args[0]
        _limits.start = 1
        assert write.bind(args) is bound
        assert host(*args) is args[0]
    assert code.index("cute.arch.load(x.iterator") < code.index("rows.iterator")
    assert any(
        "x.iterator" in line and ".load()" in line
        for line in code.split("rows.iterator", 1)[1].splitlines()
    )
    assert "_cute_store_u32_vec(out.iterator" in code


@pytest.mark.parametrize("kind", ["conditional", "nested", "mutable", "callable"])
def test_read_through_selected_view_follows_store(kind: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def read(
        x: torch.Tensor, out: torch.Tensor, index: int, form: hl.constexpr
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if form == "conditional":
            rows = out if _limits.start else x.new_zeros((8, 64))
        elif form == "nested":
            choice = (x.new_zeros((8, 64)), out)[_limits.start]
            rows = (x.new_zeros((8, 64)), choice)[index]
        elif form == "mutable":
            choices = [x.new_zeros((8, 64)), x.new_zeros((8, 64))]
            choices[1 - _limits.start] = out
            rows = choices[0]
        else:
            rows = (torch.clone, torch.detach)[_limits.start](out)
        view = rows.view(8, 64)
        result = x.new_empty((8, 64))
        for i, j in hl.tile([8, 64]):
            out[i, j] = x[i, j] + 1
            result[i, j] = 2 * view[i, j]
        return view, result

    x = torch.full((8, 64), 3.0)
    out = torch.zeros_like(x)
    config = _row_packet_config()
    with cpu_target():
        _limits.start = 0
        bound = read.bind((x, out, 0, kind))
        code = bound.to_code(config)
        host = load_host_function(bound, config, lambda *args, **kwargs: None)
        assert host(x, out, 0, kind)[0].untyped_storage() != out.untyped_storage()
        _limits.start = 1
        assert read.bind((x, out, 1, kind)) is bound
        assert host(x, out, 1, kind)[0].untyped_storage() == out.untyped_storage()
    assert code.index("out.iterator") < code.index("view.iterator"), code
    assert "_cute_store_u32_vec(result.iterator" in code


def test_slice_offset_requires_a_held_dtype_for_itemsize() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def sliced(w: torch.Tensor) -> torch.Tensor:
        dtype = w.dtype
        other = _limits.dtype
        fixed = w[:, dtype.itemsize : dtype.itemsize + 64]
        variable = w[:, other.itemsize : other.itemsize + 64]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.shape):
            out[m, n] = fixed[m, n] + variable[m, n]
        return out

    w = torch.empty(64, 72, dtype=torch.float32)
    with cpu_target():
        _limits.dtype = w.dtype
        bound = sliced.bind((w,))
        code = bound.to_code(_copy_config())
        _limits.dtype = torch.float16
        assert sliced.bind((w,)) is bound
    # Both views start at element four at bind. Only the second can move.
    fixed, variable = _loaded_tensors(bound)
    assert fixed.storage_offset() == variable.storage_offset() == 4
    assert w[:, _limits.dtype.itemsize :].data_ptr() % 16 == 8
    assert bound.env.tensor_placement_is_known(fixed)
    assert not bound.env.tensor_placement_is_known(variable)
    assert "cute.arch.load(fixed.iterator" in code
    assert "cute.arch.load(variable.iterator" not in code


@pytest.mark.parametrize("kind", ["method", "function", "in_place"])
def test_relative_strided_packets_require_held_strides(kind: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def columns(x: torch.Tensor, form: hl.constexpr) -> torch.Tensor:
        if form == "method":
            v = x.as_strided(x.shape, (_limits.stride, 1))
        elif form == "function":
            v = torch.as_strided(
                x,
                size=x.shape,
                stride=(_limits.stride, 1),
                storage_offset=x.storage_offset(),
            )
        else:
            torch.as_strided_(x, x.shape, (_limits.stride, 1))
            v = x
        out = torch.empty([764], dtype=torch.float32, device=x.device)
        for tile_c in hl.tile(764):
            out[tile_c] = torch.sum(v[:, tile_c], dim=0)
        return out

    x = torch.empty(2048 * 769).as_strided((2048, 764), (768, 1))
    with cpu_target():
        _limits.stride = 768
        bound = columns.bind((x, kind))
        code = bound.to_code(_column_config())
        _limits.stride = 769
        assert columns.bind((x, kind)) is bound
    # The first row stays aligned, the second no longer is.
    assert x[1].data_ptr() % 16 == 0
    assert x.as_strided(x.shape, (_limits.stride, 1))[1].data_ptr() % 16 == 4
    (view,) = set(_loaded_tensors(bound))
    assert view.stride() == (768, 1)
    assert "_cute_load_v16b_if(" not in code
    assert any(
        ".layout.stride[0]" in line and ".load()" in line for line in code.splitlines()
    )
    assert not bound.env.tensor_placement_is_known(view)


def test_factory_strides_depend_on_the_held_extents() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(w):
        t = w.new_empty((64,))
        torch.empty((64 + _limits.start,), out=t)
        a = w.new_empty((64, t.size(0)))
        b = torch.zeros(64, 64 + _limits.start, device=w.device)
        c = torch.full(size=(64, 64 + _limits.start), fill_value=0.0, device=w.device)
        d = w.new_empty(64, t.size(0))
        e = w.new_zeros(64, 64 + _limits.start)
        f = w.new_ones(64, 64 + _limits.start)
        fixed = w.new_empty((64, w.size(1)))
        # An explicit view has no dependence on the changing fill value.
        filled = w.new_full((64, w.size(1)), _limits.start).view(w.shape)
        for m, n in hl.tile(w.size()):
            a[m, n] = w[m, n]
            b[m, n] = w[m, n]
            c[m, n] = w[m, n]
            d[m, n] = w[m, n]
            e[m, n] = w[m, n]
            f[m, n] = w[m, n]
            fixed[m, n] = w[m, n]
            filled[m, n] = w[m, n]
        return a, b, c, d, e, f, fixed, filled

    w = torch.empty(64, 64)
    with cpu_target():
        _limits.start = 0
        bound = copied.bind((w,))
        code = bound.to_code(_copy_config())
        _limits.start = 1
        assert copied.bind((w,)) is bound
    host = bound.host_function
    assert host is not None
    with bound.env, host:
        *unheld, fixed, filled = _stored_tensors(bound)
        for name, tensor in zip("abcdef", unheld, strict=True):
            assert tensor.stride() == (64, 1)
            assert not cute_tensor_base_is_aligned(bound.env, tensor, 16), name
            assert any(
                f"{name}.layout.stride[0]" in line and ".store(" in line
                for line in code.splitlines()
            )
        assert cute_tensor_base_is_aligned(bound.env, fixed, 16)
        assert cute_tensor_base_is_aligned(bound.env, filled, 16)
    assert code.count("_cute_store_u32_vec(") == 2
    assert "_cute_store_u32_vec(fixed.iterator" in code
    assert "_cute_store_u32_vec(filled.iterator" in code


def test_factory_packets_require_the_traced_width_and_dtype_on_reuse() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def doubled(
        x: torch.Tensor, n: int, k: hl.constexpr, dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        rows = x.new_zeros((8, 64 + (n > 64)))
        typed = x.new_zeros((8, 64), dtype=_limits.dtype)
        template = x.new_empty((1,), dtype=_limits.dtype)
        inherited = template.new_zeros((8, 64))
        keyed_width = 64 + (k > 64)
        fixed = template.new_zeros((8, keyed_width), dtype=dtype)
        for i, j in hl.tile([8, 64]):
            rows[i, j] = 2 * x[i, j]
            typed[i, j] = 2 * x[i, j]
            inherited[i, j] = 2 * x[i, j]
            fixed[i, j] = 2 * x[i, j]
        return rows, typed, inherited, fixed

    x = torch.empty(8, 64, dtype=torch.float32)
    with cpu_target():
        _limits.dtype = x.dtype
        bound = doubled.bind((x, 16, 16, x.dtype))
        code = bound.to_code(
            helion.Config(
                block_sizes=[1, 64],
                num_threads=[0, 16],
                cute_vector_widths=[1, 4],
                cute_pdl=True,
            )
        )
        for dtype in (torch.bfloat16, torch.int32):
            _limits.dtype = dtype
            assert doubled.bind((x, 65, 16, x.dtype)) is bound
    # A later call can put the second row four bytes off a packet boundary,
    # or change the element type without even changing the strides.
    assert x.new_zeros((8, 65))[1].data_ptr() % 16 == 4
    rows, typed, inherited, fixed = _stored_tensors(bound)
    for name, tensor in (("rows", rows), ("typed", typed), ("inherited", inherited)):
        assert tensor.stride() == (64, 1) and tensor.dtype == x.dtype
        assert not bound.env.tensor_placement_is_known(tensor)
        assert f"_cute_store_u32_vec({name}.iterator" not in code
        assert any(
            f"{name}.layout.stride[0]" in line and ".store(" in line
            for line in code.splitlines()
        )
    # The 65th column still needs the factory fill, and a separate fill
    # kernel would have the same dtype-dependent packet width.
    source = ast.unparse(ast.parse(code))
    assert "rows = x.new_zeros(" in source
    assert "typed = x.new_zeros(" in source
    assert "inherited = template.new_zeros(" in source
    assert "fixed = template.new_empty(" in source
    assert bound.env.tensor_placement_is_known(fixed)
    assert "_cute_store_u32_vec(fixed.iterator" in code
    assert "cute.arch.load(x.iterator" in code


def test_factory_packets_require_held_template_and_fill_dtypes() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def doubled(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # The list's final types no longer show the int32 alternative.
        choices = [x.new_empty((1,)), x.new_empty((1,), dtype=torch.int32)]
        earlier = choices[_limits.start].new_zeros((8, 64))
        choices[1] = x.new_empty((1,))
        template = (
            x.new_empty((1,), dtype=torch.float32),
            x.new_empty((1,), dtype=torch.int32),
        )[_limits.start]
        rows = template.new_zeros((8, 64))
        filled = torch.full((8, 64), _limits.fill, device=x.device)
        other = torch.full((1,), fill_value=_limits.fill, dtype=None, device=x.device)
        inherited = other[[0]].new_zeros((8, 64))
        same = (x.new_empty((1,)), x.new_zeros((1,)))[_limits.start]
        stable = same.new_full((8, 64), _limits.fill)
        fixed = torch.full((8, 64), _limits.fill, dtype=x.dtype, device=x.device)
        explicit = template.new_zeros((8, 64), dtype=torch.float32)
        literal = torch.full((8, 64), 0.0, device=x.device)
        for i, j in hl.tile([8, 64]):
            earlier[i, j] = 2 * x[i, j]
            rows[i, j] = 2 * x[i, j]
            filled[i, j] = 2 * x[i, j]
            inherited[i, j] = 2 * x[i, j]
            stable[i, j] = 2 * x[i, j]
            fixed[i, j] = 2 * x[i, j]
            explicit[i, j] = 2 * x[i, j]
            literal[i, j] = 2 * x[i, j]
        return earlier, rows, filled, inherited, stable, fixed, explicit, literal

    x = torch.empty(8, 64, dtype=torch.float32)
    config = _row_packet_config()
    with cpu_target():
        _limits.start, _limits.fill = 0, 0.0
        bound = doubled.bind((x,))
        code = bound.to_code(config)
        host = load_host_function(bound, config, lambda *args, **kwargs: None)
        assert all(t.dtype == x.dtype for t in host(x))
        _limits.start, _limits.fill = 1, 0
        assert doubled.bind((x,)) is bound
        reused = host(x)
    expected = {
        "earlier": torch.int32,
        "rows": torch.int32,
        "filled": torch.int64,
        "inherited": torch.int64,
        "stable": x.dtype,
        "fixed": x.dtype,
        "explicit": x.dtype,
        "literal": x.dtype,
    }
    for name, tensor, result in zip(
        expected, _stored_tensors(bound), reused, strict=True
    ):
        assert tensor.dtype == x.dtype and result.dtype == expected[name]
        assert tensor.stride() == result.stride() == (64, 1)
        held = expected[name] == x.dtype
        assert bound.env.tensor_placement_is_known(tensor) == held, name
        assert (f"_cute_store_u32_vec({name}.iterator" in code) == held, name
        if not held:
            assert any(
                f"{name}.layout.stride[0]" in line and ".store(" in line
                for line in code.splitlines()
            )


def test_fresh_branches_can_choose_different_template_dtypes() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def doubled(x: torch.Tensor) -> torch.Tensor:
        if _limits.start:
            template = torch.empty((1,), dtype=torch.int32, device=x.device)
        else:
            template = torch.empty((1,), dtype=torch.float32, device=x.device)
        rows = template.new_zeros((8, 64))
        for i, j in hl.tile([8, 64]):
            rows[i, j] = 2 * x[i, j]
        return rows

    x = torch.empty(8, 64)
    config = _row_packet_config()
    with cpu_target():
        _limits.start = 0
        bound = doubled.bind((x,))
        code = bound.to_code(config)
        host = load_host_function(bound, config, lambda *args, **kwargs: None)
        assert host(x).dtype == x.dtype
        _limits.start = 1
        assert doubled.bind((x,)) is bound
        assert host(x).dtype == torch.int32
    assert "_cute_store_u32_vec(rows.iterator" not in code
    assert not bound.env.tensor_placement_is_known(_stored_tensors(bound)[0])


@pytest.mark.parametrize("kind", ["width", "dtype", "fixed"])
def test_reduction_packets_require_the_factory_layout(kind: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def reduced(
        x: torch.Tensor, out: torch.Tensor, n: int, form: hl.constexpr
    ) -> torch.Tensor:
        if form == "width":
            rows = x.new_zeros((8, 64 + (n > 64)))
        elif form == "dtype":
            rows = x.new_zeros((8, 64), dtype=_limits.dtype)
        else:
            rows = x.new_zeros((8, 64), dtype=x.dtype)
        for i in hl.tile(8):
            out[i] = rows[i, :].sum(-1)
        return out

    x, out = torch.empty(8, 64), torch.empty(8)
    with cpu_target():
        _limits.dtype = x.dtype
        bound = reduced.bind((x, out, 16, kind))
        code = bound.to_code(
            helion.Config(
                block_sizes=[2],
                num_threads=[2, 16],
                reduction_loops=[64],
                cute_vector_widths=[4, 1],
            )
        )
        _limits.dtype = torch.bfloat16
        assert reduced.bind((x, out, 65, kind)) is bound
    (rows,) = set(_loaded_tensors(bound))
    assert bound.env.tensor_placement_is_known(rows) == (kind == "fixed")
    assert ("cute.arch.load(rows.iterator" in code) == (kind == "fixed")
    if kind != "fixed":
        assert any(
            "rows.layout.stride[0]" in line and ".load()" in line
            for line in code.splitlines()
        )


def test_symbolic_width_cannot_hide_a_folded_predicate() -> None:
    @helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
    def copied(x: torch.Tensor, n: int, k: int) -> tuple[torch.Tensor, ...]:
        width = x.size(1)
        padded = width + (n > 64)
        held = hl.specialize(k)
        rows = x.new_empty((8, padded))
        other = x.new_empty((8, held + (width > 64)))
        dynamic = x.new_empty((8, width))
        fixed = x.new_empty((8, held))
        for i, j in hl.tile([8, 64]):
            rows[i, j] = x[i, j]
            other[i, j] = x[i, j]
            dynamic[i, j] = x[i, j]
            fixed[i, j] = x[i, j]
        return rows, other, dynamic, fixed

    x = torch.empty(8, 64)
    with cpu_target():
        bound = copied.bind((x, 64, 64))
        code = bound.to_code(_copy_config())
        assert copied.bind((torch.empty(8, 96), 65, 64)) is bound
        assert copied.bind((x, 64, 65)) is not bound
    rows, other, dynamic, fixed = _stored_tensors(bound)
    for name, tensor in (("rows", rows), ("other", other)):
        assert not bound.env.tensor_placement_is_known(tensor)
        assert f"_cute_store_u32_vec({name}.iterator" not in code
    assert bound.env.tensor_placement_is_known(dynamic)
    assert "_cute_store_u32_vec(dynamic.iterator" in code
    assert bound.env.tensor_placement_is_known(fixed)
    assert "_cute_store_u32_vec(fixed.iterator" in code


def test_runtime_width_keeps_stride_guarded_packets() -> None:
    @helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
    def copied(x: torch.Tensor, n: int) -> torch.Tensor:
        rows = x.new_empty((8, n))
        for i, j in hl.tile([8, 64]):
            rows[i, j] = x[i, j]
        return rows

    x = torch.empty(8, 64)
    with cpu_target():
        bound = copied.bind((x, 64))
        code = bound.to_code(_copy_config())
        assert copied.bind((x, 65)) is bound
    (rows,) = _stored_tensors(bound)
    assert bound.env.tensor_placement_is_known(rows)
    assert "_cute_store_u32_vec(rows.iterator" in code
    assert "rows.layout.stride[0]) % 4 == 0" in code


def test_view_can_turn_an_unheld_leading_extent_into_a_row_stride() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(w: torch.Tensor) -> tuple[torch.Tensor, ...]:
        direct = w.new_empty((64 + _limits.start, 64))
        tmp = w.new_empty((64 + _limits.start, 64))
        inferred = tmp.view(64, -1)
        shape = (64, 1 - w.ndim)
        chained = w.new_empty((64 + _limits.start, 64)).t().t().view(shape)
        fixed = w.new_empty(w.shape).view(64, -1)
        for m, n in hl.tile(w.size()):
            direct[m, n] = w[m, n]
            inferred[m, n] = w[m, n]
            chained[m, n] = w[m, n]
            fixed[m, n] = w[m, n]
        return direct, inferred, chained, fixed

    w = torch.empty(64, 64)
    with cpu_target():
        _limits.start = 0
        bound = copied.bind((w,))
        code = bound.to_code(_copy_config())
        _limits.start = 1
        assert copied.bind((w,)) is bound
    reused = w.new_empty((64 + _limits.start, 64))
    assert reused[1].data_ptr() % 16 == 0
    assert reused.view(64, -1)[1].data_ptr() % 16 == 4
    direct, inferred, chained, fixed = _stored_tensors(bound)
    for name, tensor in (("inferred", inferred), ("chained", chained)):
        assert tensor.stride() == (64, 1)
        assert not bound.env.tensor_placement_is_known(tensor), name
        assert any(
            f"{name}.layout.stride[0]" in line and ".store(" in line
            for line in code.splitlines()
        )
    assert bound.env.tensor_placement_is_known(direct)
    assert bound.env.tensor_placement_is_known(fixed)
    assert code.count("_cute_store_u32_vec(") == 2
    assert "_cute_store_u32_vec(direct.iterator" in code
    assert "_cute_store_u32_vec(fixed.iterator" in code


def test_expand_can_broadcast_an_unheld_leading_extent_on_reuse() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(w: torch.Tensor) -> torch.Tensor:
        row = w.new_ones((64 - 63 * _limits.start,))
        expanded = row.expand(64, 64)
        matched = row.expand_as(w)
        out = torch.empty_like(w)
        for m, n in hl.tile(w.size()):
            out[m, n] = expanded[m, n] + matched[m, n] + w[m, n]
        return out

    w = torch.empty(64, 64)
    with cpu_target():
        _limits.start = 0
        bound = copied.bind((w,))
        code = bound.to_code(_copy_config())
        _limits.start = 1
        assert copied.bind((w,)) is bound
    reused = w.new_ones((64 - 63 * _limits.start,))
    assert reused.expand_as(w).stride() == (0, 0)
    expanded, matched, source = _loaded_tensors(bound)
    for name, view in (("expanded", expanded), ("matched", matched)):
        assert view.stride() == (0, 1)
        assert not bound.env.tensor_placement_is_known(view), name
        assert f"cute.arch.load({name}.iterator" not in code
        assert any(
            f"{name}.layout.stride[1]" in line and ".load()" in line
            for line in code.splitlines()
        )
    assert bound.env.tensor_placement_is_known(source)
    assert "cute.arch.load(w.iterator" in code


def test_fresh_storage_does_not_prove_explicit_row_strides() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        first = torch.empty_strided(
            w.shape, (_limits.stride, 1), dtype=w.dtype, device=w.device
        )
        second = w.new_empty_strided(size=w.shape, stride=(_limits.stride, 1))
        fixed = w.new_empty_strided(w.shape, w.stride())
        for m, n in hl.tile(w.size()):
            first[m, n] = w[m, n]
            second[m, n] = w[m, n]
            fixed[m, n] = w[m, n]
        return first, second, fixed

    w = torch.empty(64, 64)
    with cpu_target():
        _limits.stride = 64
        bound = copied.bind((w,))
        _limits.stride = 65
        assert copied.bind((w,)) is bound
    host = bound.host_function
    assert host is not None
    with bound.env, host:
        first, second, fixed = _stored_tensors(bound)
        for unheld in (first, second):
            assert unheld.stride() == (64, 1)
            assert not cute_tensor_base_is_aligned(bound.env, unheld, 16)
        assert cute_tensor_base_is_aligned(bound.env, fixed, 16)


def _copy_config() -> helion.Config:
    return helion.Config(
        block_sizes=[8, 64], num_threads=[8, 16], cute_vector_widths=[1, 4]
    )


@pytest.mark.parametrize("runtime", [False, True])
def test_elif_reads_the_input_before_rebinding_it(runtime: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(x: torch.Tensor, flag: torch.Tensor | None) -> torch.Tensor:
        if x.dim() == 1 or flag:
            pass
        elif x.dim() == 3:
            x = x.flatten(0, 1)
        out = torch.empty_like(x)
        for m, n in hl.tile(x.size()):
            out[m, n] = x[m, n] + 1
        return out

    with cpu_target():
        # The 2-D input reaches the elif but skips the flatten. A runtime
        # predicate on the outer branch doesn't change the input's rank.
        flag = torch.tensor(False) if runtime else None
        bound = cpu_bind(copied, (torch.empty(64, 64), flag))
        code = bound.to_code(_copy_config())
    (source,) = _loaded_tensors(bound)
    (out,) = _stored_tensors(bound)
    assert source.shape == out.shape == (64, 64)
    assert bound.env.tensor_placement_is_known(source)
    assert bound.env.tensor_placement_is_known(out)
    assert "cute.arch.load(x.iterator" in code
    assert "_cute_store_u32_vec(out.iterator" in code


def test_nested_condition_sees_the_preceding_rebinding() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(x: torch.Tensor) -> torch.Tensor:
        flag = 0
        if x.dim() == 2:
            flag = _limits.start
            if flag:
                x.as_strided_(x.shape, x.stride(), 1)
        out = torch.empty_like(x)
        for m, n in hl.tile(x.size()):
            out[m, n] = x[m, n] + 1
        return out

    x = torch.empty(64 * 64 + 1)[:-1].view(64, 64)
    with cpu_target():
        _limits.start = 0
        bound = copied.bind((x,))
        code = bound.to_code(_copy_config())
        _limits.start = 1
        assert copied.bind((x,)) is bound
    assert x.as_strided(x.shape, x.stride(), 1).data_ptr() % 16 == 4
    (source,) = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(source)
    assert "cute.arch.load(x.iterator" not in code
    assert any("x.iterator" in line and ".load()" in line for line in code.splitlines())


def test_repeat_and_pad_strides_require_held_sizes() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def copied(w: torch.Tensor) -> tuple[torch.Tensor, ...]:
        repeated = w[:, :1].repeat(1, _limits.stop)
        tiled = w[:, :1].repeat(repeats=(1, _limits.stop))
        tiles = torch.tile(w[:, :1], (1, _limits.stop))
        padded = torch.constant_pad_nd(w, (0, _limits.start))
        extended = torch.constant_pad_nd(input=w.t(), pad=(0, 0, 0, 1 - _limits.start))
        # The input length becomes a row stride in both allocations.
        row = w.new_ones((_limits.stop,))
        rows = row.repeat(64, 1)
        matrix = torch.constant_pad_nd(row.unsqueeze(0), (0, 0, 0, 63))
        fixed = w[:, :1].repeat(1, w.size(1)).view(64, -1)
        filled = torch.constant_pad_nd(w[:, :63], (0, 1), _limits.start)
        leading = torch.Tensor.repeat(w, 1 + _limits.start, 1)
        for m, n in hl.tile(w.size()):
            repeated[m, n] = w[m, n]
            tiled[m, n] = w[m, n]
            tiles[m, n] = w[m, n]
            padded[m, n] = w[m, n]
            extended[m, n] = w[m, n]
            rows[m, n] = w[m, n]
            matrix[m, n] = w[m, n]
            fixed[m, n] = w[m, n]
            filled[m, n] = w[m, n]
            leading[m, n] = w[m, n]
        return (
            repeated,
            tiled,
            tiles,
            padded,
            extended,
            rows,
            matrix,
            fixed,
            filled,
            leading,
        )

    w = torch.empty(64, 64)
    with cpu_target():
        _limits.start, _limits.stop = 0, 64
        bound = copied.bind((w,))
        code = bound.to_code(_copy_config())
        _limits.start, _limits.stop = 1, 65
        assert copied.bind((w,)) is bound
    assert w[:, :1].repeat(1, _limits.stop)[1].data_ptr() % 16 == 4
    assert torch.tile(w[:, :1], (1, _limits.stop))[1].data_ptr() % 16 == 4
    assert torch.constant_pad_nd(w, (0, _limits.start))[1].data_ptr() % 16 == 4
    # With no positive padding, the copy keeps the transpose's strides.
    assert torch.constant_pad_nd(w.t(), (0, 0, 0, 1 - _limits.start)).stride() == (
        1,
        64,
    )
    row = w.new_ones((_limits.stop,))
    assert row.repeat(64, 1)[1].data_ptr() % 16 == 4
    assert (
        torch.constant_pad_nd(row.unsqueeze(0), (0, 0, 0, 63))[1].data_ptr() % 16 == 4
    )
    *unheld, fixed, filled, leading = _stored_tensors(bound)
    host = bound.host_function
    assert host is not None
    with bound.env, host:
        names = ("repeated", "tiled", "tiles", "padded", "extended", "rows", "matrix")
        for name, tensor in zip(names, unheld, strict=True):
            assert tensor.stride() == (64, 1)
            assert not cute_tensor_base_is_aligned(bound.env, tensor, 16), name
            assert any(
                f"{name}.layout.stride[0]" in line and ".store(" in line
                for line in code.splitlines()
            )
        assert cute_tensor_base_is_aligned(bound.env, fixed, 16)
        assert cute_tensor_base_is_aligned(bound.env, filled, 16)
        assert cute_tensor_base_is_aligned(bound.env, leading, 16)
    assert code.count("_cute_store_u32_vec(") == 3
    assert "_cute_store_u32_vec(fixed.iterator" in code
    assert "_cute_store_u32_vec(filled.iterator" in code
    assert "_cute_store_u32_vec(leading.iterator" in code


def test_allocations_can_turn_an_unheld_extent_into_a_stride() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def copied(w: torch.Tensor) -> tuple[torch.Tensor, ...]:
        row = w.new_ones((64 + _limits.start,))
        cols = w[:, :1]
        product = cols * row
        plus = torch.add(cols, row)
        outer = torch.outer(w[:, 0], row)
        mat = cols @ row.unsqueeze(0)
        stacked = torch.stack([row, row], dim=0)
        joined = torch.cat([row.unsqueeze(0), row.unsqueeze(0)], dim=0)
        interleaved = cols.repeat_interleave(64 + _limits.start, dim=1)
        cropped = torch.narrow_copy(w, 1, 0, 64 + _limits.start)
        many = torch.cat([cols] * (64 + _limits.start), dim=1)
        batch = torch.stack([w[:, 0]] * (64 + _limits.start), dim=1)
        fixed = torch.tile(cols, (1, 64))
        for m, n in hl.tile((2, 64)):
            product[m, n] = w[m, n]
            plus[m, n] = w[m, n]
            outer[m, n] = w[m, n]
            mat[m, n] = w[m, n]
            stacked[m, n] = w[m, n]
            joined[m, n] = w[m, n]
            interleaved[m, n] = w[m, n]
            cropped[m, n] = w[m, n]
            many[m, n] = w[m, n]
            batch[m, n] = w[m, n]
            fixed[m, n] = w[m, n]
        return (
            product,
            plus,
            outer,
            mat,
            stacked,
            joined,
            interleaved,
            cropped,
            many,
            batch,
            fixed,
        )

    w = torch.empty(2, 72)
    with cpu_target():
        _limits.start = 0
        bound = copied.bind((w,))
        _limits.start = 1
        assert copied.bind((w,)) is bound
    row = w.new_ones((64 + _limits.start,))
    assert (w[:, :1] * row)[1].data_ptr() % 16 == 4
    assert torch.narrow_copy(w, 1, 0, 65)[1].data_ptr() % 16 == 4
    *unheld, fixed = _stored_tensors(bound)
    assert len(unheld) == 10
    for tensor in unheld:
        assert tensor.stride() == (64, 1)
        assert not bound.env.tensor_placement_is_known(tensor)
    assert bound.env.tensor_placement_is_known(fixed)


def test_indirect_allocation_depends_on_its_receiver() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def copied(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        row = w.new_ones((64 + _limits.start,))
        rows = getattr(row, "tile")((2, 1))  # noqa: B009 - test an indirect bound method
        fixed = w.new_ones((64,)).tile((2, 1))
        for m, n in hl.tile(w.shape):
            rows[m, n] = w[m, n]
            fixed[m, n] = w[m, n]
        return rows, fixed

    w = torch.empty(2, 64)
    with cpu_target():
        _limits.start = 0
        bound = copied.bind((w,))
        _limits.start = 1
        assert copied.bind((w,)) is bound
    assert w.new_ones((65,)).tile((2, 1))[1].data_ptr() % 16 == 4
    rows, fixed = _stored_tensors(bound)
    assert not bound.env.tensor_placement_is_known(rows)
    assert bound.env.tensor_placement_is_known(fixed)


def test_fresh_storage_can_inherit_unkeyed_strides() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def copied(w: torch.Tensor) -> tuple[torch.Tensor, ...]:
        first = torch.empty_like(w.transpose(0, _limits.start))
        template = w.transpose(0, _limits.start)
        second = template.clone()
        chained = (second.t().t() + 1).to(torch.float16)
        fixed = torch.empty_like(w.transpose(0, 0))
        independent = template.new_empty((64, 64))
        for m, n in hl.tile(w.size()):
            first[m, n] = w[m, n]
            second[m, n] = w[m, n]
            chained[m, n] = w[m, n]
            fixed[m, n] = w[m, n]
            independent[m, n] = w[m, n]
        return first, second, chained, fixed, independent

    w = torch.empty(64, 64)
    with cpu_target():
        _limits.start = 0
        bound = copied.bind((w,))
        code = bound.to_code(_copy_config())
        _limits.start = 1
        assert copied.bind((w,)) is bound
    template = w.transpose(0, _limits.start)
    assert torch.empty_like(template).stride() == template.clone().stride() == (1, 64)
    assert (template.clone().t().t() + 1).to(torch.float16).stride() == (1, 64)
    first, second, chained, fixed, independent = _stored_tensors(bound)
    for name, tensor in (("first", first), ("second", second), ("chained", chained)):
        assert tensor.stride() == (64, 1)
        assert not bound.env.tensor_placement_is_known(tensor)
        assert any(
            f"{name}.layout.stride[1]" in line and ".store(" in line
            for line in code.splitlines()
        )
    assert bound.env.tensor_placement_is_known(fixed)
    assert bound.env.tensor_placement_is_known(independent)
    assert "_cute_store_u16_vec(" not in code
    assert code.count("_cute_store_u32_vec(") == 2
    assert "_cute_store_u32_vec(fixed.iterator" in code
    assert "_cute_store_u32_vec(independent.iterator" in code


@pytest.mark.parametrize("kind", ["dtype", "selected", "joined", "fill", "same"])
def test_copied_row_cannot_guard_a_changed_dtype_by_its_strides(kind: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(
        x: torch.Tensor, index: torch.Tensor, form: hl.constexpr, n: int
    ) -> torch.Tensor:
        if form == "dtype":
            storage = x.new_zeros((256, 512), dtype=_limits.dtype)
        elif form == "selected":
            # The unchosen template has the same dtype at bind, but its
            # dtype and the selection can both change on the next call.
            template = (x.new_empty((2, 2)), x.new_empty((2, 2), dtype=_limits.dtype))[
                _limits.start
            ]
            storage = template.t().reshape(4).new_zeros((256, 512))
        elif form == "joined":
            chosen = (
                x.new_empty((1,), dtype=_limits.dtype) if n > 64 else x.new_empty((1,))
            )
            storage = chosen.new_zeros((256, 512))
        elif form == "fill":
            storage = torch.full((256, 512), _limits.fill, device=x.device)
        else:
            storage = (x.new_zeros((256, 512)), x.new_ones((256, 512)))[_limits.start]
        out = storage.view(256, 512)
        for rows in hl.tile(x.size(0)):
            out[index[rows], :] = x[rows, :]
        return out

    args = torch.empty(64, 512), torch.arange(64), kind
    config = helion.Config(
        block_sizes=[4],
        num_threads=[4, 16],
        reduction_loops=[256],
        cute_vector_widths=[4, 1],
    )
    with cpu_target():
        _limits.dtype, _limits.start, _limits.fill = args[0].dtype, 0, 0.0
        bound = copied.bind((*args, 16))
        code = bound.to_code(config)
        host = load_host_function(bound, config, lambda *args, **kwargs: None)
        assert host(*args, 16).dtype == args[0].dtype
        _limits.dtype, _limits.start, _limits.fill = torch.int32, 1, 0
        assert copied.bind((*args, 65)) is bound
        assert (host(*args, 65).dtype == args[0].dtype) == (kind == "same")
    assert ("_cute_store_u32_vec(out.iterator" in code) == (kind == "same")
    assert any(
        "out.layout.stride[1]" in line and ".store(" in line
        for line in code.splitlines()
    )


def test_copied_row_checks_the_launched_strides_as_well_as_the_base() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def copied(
        x: torch.Tensor, storage: torch.Tensor, index: torch.Tensor
    ) -> torch.Tensor:
        out = storage.clone().as_strided(
            (256, 512), (1024, _limits.stride), _limits.start
        )
        for rows in hl.tile(x.size(0)):
            out[index[rows], :] = x[rows, :]
        return out

    storage = torch.empty(256 * 1024)
    args = (torch.empty(64, 512), storage, torch.arange(64))
    with cpu_target():
        _limits.start, _limits.stride = 1, 1
        bound = copied.bind(args)
        code = bound.to_code(
            helion.Config(
                block_sizes=[4],
                num_threads=[4, 16],
                reduction_loops=[256],
                cute_vector_widths=[4, 1],
            )
        )
        _limits.start, _limits.stride = 0, 2
        assert copied.bind(args) is bound
    (out,) = set(_stored_tensors(bound))
    assert out.storage_offset() == 1 and out.stride() == (1024, 1)
    assert not bound.env.tensor_placement_is_known(out)
    # On reuse the address check passes, but adjacent lanes write every
    # other element. Only the scalar arm walks the new layout.
    view = storage.clone().as_strided((256, 512), (1024, _limits.stride), _limits.start)
    assert view.data_ptr() % 16 == 0 and view.stride(1) == 2
    assert code.count("_cute_store_u32_vec(") == 1
    (branch,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If)
        and "_cute_store_u32_vec(out.iterator" in ast.unparse(node.body)
    ]
    assert isinstance(branch.test, ast.BoolOp) and isinstance(branch.test.op, ast.And)
    assert {
        "out.iterator.toint() % 16 == 0",
        "out.layout.stride[0] == 1024",
        "out.layout.stride[1] == 1",
    } <= {ast.unparse(term) for term in branch.test.values}
    assert any(
        "out.layout.stride[1]" in line and ".store(" in line
        for line in ast.unparse(branch.orelse).splitlines()
    )


def test_walrus_rebinds_a_slice_bound_before_the_assignment_finishes() -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def sliced(w: torch.Tensor) -> torch.Tensor:
        s = 0
        _start, v = (s := _limits.start), w[:, s : s + 64]
        scratch = w.new_empty((2,))
        scratch[(offset := _limits.start)] = 1
        other = w[:, offset : offset + 64]
        fixed = w[:, :64]
        out = torch.empty_like(w[:, :64])
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n] + other[m, n] + fixed[m, n]
        return out

    w = torch.empty(64, 72)
    with cpu_target():
        _limits.start = 0
        bound = sliced.bind((w,))
        code = bound.to_code(_copy_config())
        _limits.start = 1
        assert sliced.bind((w,)) is bound
    view, other, fixed = _loaded_tensors(bound)
    assert w[:, _limits.start :].data_ptr() % 16 == 4
    for name, tensor in (("v", view), ("other", other)):
        assert tensor.storage_offset() == 0
        assert not bound.env.tensor_placement_is_known(tensor)
        assert f"cute.arch.load({name}.iterator" not in code
        assert any(
            f"{name}.iterator" in line and ".load()" in line
            for line in code.splitlines()
        )
    assert bound.env.tensor_placement_is_known(fixed)
    assert "cute.arch.load(fixed.iterator" in code


def test_grid_cannot_rely_on_a_walrus_the_wrapper_can_skip() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def sliced(w: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
        chained = w[:, 1:65]
        _chosen = 0 < _limits.start < (chained := w[:, :64]).size(0)
        # The trace visits all comparators even with a fixed false prefix.
        skipped = w[:, 1:65]
        _never = w.ndim < 2 < (skipped := w[:, :64]).size(0)
        conditional = w[:, 1:65]
        _size = (conditional := w[:, :64]).size(0) if flag else 64
        # Python skips a passing assertion's message. A comprehension
        # assigns to the outer scope even if its target is local in typing.
        asserted = w[:, 1:65]
        assert w.ndim == 2, (asserted := w[:, :64])  # noqa: RUF018
        via_comp = w[:, :64]
        _items = [(via_comp := w[:, 1:65]) for _ in (1,)]
        # Python always evaluates the first comparator.
        _first = 0 < (fixed := w[:, :64]).size(0) < 65
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.size()):
            out[m, n] = (
                chained[m, n]
                + skipped[m, n]
                + conditional[m, n]
                + asserted[m, n]
                + via_comp[m, n]
                + fixed[m, n]
            )
        return out

    w = torch.empty(64, 72)
    flag = torch.tensor(True)
    with cpu_target():
        _limits.start = 1
        bound = sliced.bind((w, flag))
        code = bound.to_code(_copy_config())
        _limits.start = 0
        flag.fill_(False)
        assert sliced.bind((w, flag)) is bound
    assert w[:, 1:65].data_ptr() % 16 == 4
    chained, skipped, conditional, asserted, via_comp, fixed = _loaded_tensors(bound)
    for name, v in (
        ("chained", chained),
        ("skipped", skipped),
        ("conditional", conditional),
        ("asserted", asserted),
        ("via_comp", via_comp),
    ):
        # A passing assertion preserves the original slice even though
        # type propagation visited the assignment in its message.
        assert v.storage_offset() == (1 if name == "asserted" else 0), name
        assert not bound.env.tensor_placement_is_known(v), name
        assert f"cute.arch.load({name}.iterator" not in code
        assert any(
            f"{name}.iterator" in line and ".load()" in line
            for line in code.splitlines()
        )
    assert bound.env.tensor_placement_is_known(fixed)
    assert "cute.arch.load(fixed.iterator" in code


def test_walrus_predicate_needs_a_truth_value_during_tracing() -> None:
    @helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
    def sliced(x: torch.Tensor) -> torch.Tensor:
        w = x.new_ones((64, 72))
        v = w[:, 1:65]
        _size = (v := w[:, :64]).size(0) if x.size(0) > 4 else 64
        fixed = w[:, :64]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.size()):
            out[m, n] = v[m, n] + fixed[m, n]
        return out

    # The predicate is false even on the first call. The symbolic comparison
    # has no truth value during propagation, so the trace still rebinds v.
    x = torch.empty(3)
    with cpu_target():
        bound = sliced.bind((x,))
        code = bound.to_code(_copy_config())
    assert x.new_ones((64, 72))[:, 1:65].data_ptr() % 16 == 4
    v, fixed = _loaded_tensors(bound)
    assert v.storage_offset() == 0
    assert not bound.env.tensor_placement_is_known(v)
    assert "cute.arch.load(v.iterator" not in code
    assert any("v.iterator" in line and ".load()" in line for line in code.splitlines())
    assert bound.env.tensor_placement_is_known(fixed)
    assert "cute.arch.load(fixed.iterator" in code


@pytest.mark.parametrize(
    "mutation", ["as_strided", "out", "overload", "tuple", "named", "packet"]
)
def test_in_place_metadata_unkeys_slice_bounds_through_aliases(mutation: str) -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def sliced(
        w: torch.Tensor, x: torch.Tensor, other: torch.Tensor, kind: hl.constexpr
    ) -> torch.Tensor:
        t = w.new_empty((8,))
        saved = (t,)
        # The second mutation consumes the first one's size, even in
        # the same statement. At bind time both leave the sizes alone.
        if kind == "as_strided":
            _changes = (
                t.as_strided_((8 - _limits.start,), (1,)),
                x.as_strided_((t.size(0),), (1,)),
            )
        elif kind == "out":
            _changes = (
                torch.empty((8 - _limits.start,), out=t),
                x.as_strided_((t.size(0),), (1,)),
            )
        elif kind == "overload":
            _changes = (
                torch.ops.aten.empty.out((8 - _limits.start,), out=t),
                x.as_strided_((t.size(0),), (1,)),
            )
        else:
            indices = w.new_empty((8,), dtype=torch.int64)
            values = w[0, : 8 - _limits.start]
            if kind == "tuple":
                options = {"out": (t, indices)}
                torch.sort(values, **options)
            elif kind == "named":
                torch.ops.aten.sort.values(values, values=t, indices=indices)
            else:
                torch.ops.aten.sort(values, values=t, indices=indices)
            x.as_strided_((t.size(0),), (1,))
        start = 8 - saved[0].size(0)
        v = w[:, start : start + 64]
        offset = 8 - other.size(0)
        alias = w[:, offset : offset + 64]
        fixed = w[:, w.size(1) - 64 :]
        out = torch.empty_like(v)
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n] + alias[m, n] + fixed[m, n]
        return out

    w = torch.empty(64, 72, dtype=torch.bfloat16)
    x = torch.empty(8)
    with cpu_target():
        _limits.start = 0
        bound = sliced.bind((w, x, x, mutation))
        _limits.start = 1
        assert sliced.bind((w, x, x, mutation)) is bound
    x.as_strided_((8 - _limits.start,), (1,))
    assert w[:, 8 - x.size(0) :].data_ptr() % 16 == 2
    local, shared, fixed = _loaded_tensors(bound)
    host = bound.host_function
    assert host is not None
    with bound.env, host:
        for view in (local, shared):
            assert view.storage_offset() == 0
            assert not cute_tensor_base_is_aligned(bound.env, view, 16)
            assert tensor_proven_base_alignment(bound.env, view) is None
        assert cute_tensor_base_is_aligned(bound.env, fixed, 16)
        assert tensor_proven_base_alignment(bound.env, fixed) == 16


def test_constant_restride_can_resize_the_unselected_tensor_on_reuse() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def sliced(w: torch.Tensor) -> torch.Tensor:
        first = w.new_empty((8,))
        second = w.new_empty((9,))
        target = (first, second)[_limits.start]
        target.as_strided_((8,), (1,))
        start = 9 - second.size(0)
        v = w[:, start : start + 64]
        out = torch.empty_like(v)
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n]
        return out

    w = torch.empty(64, 72, dtype=torch.bfloat16)
    with cpu_target():
        _limits.start = 0
        bound = sliced.bind((w,))
        _limits.start = 1
        assert sliced.bind((w,)) is bound
    first, second = w.new_empty((8,)), w.new_empty((9,))
    (first, second)[_limits.start].as_strided_((8,), (1,))
    assert w[:, 9 - second.size(0) :].data_ptr() % 16 == 2
    (view,) = _loaded_tensors(bound)
    assert view.storage_offset() == 0
    assert not bound.env.tensor_placement_is_known(view)


@pytest.mark.parametrize(
    "branch",
    ["mutation", "expression", "rebind", "held", "conditional_walrus", "short_circuit"],
)
def test_collection_predicate_must_hold_to_prove_the_pointer(branch: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(x: torch.Tensor, kind: hl.constexpr, flags: hl.constexpr) -> torch.Tensor:
        if kind == "mutation":
            if _limits.flags:
                x.as_strided_(x.shape, x.stride(), 1)
            v = x
        elif kind == "expression":
            v = x[1:] if _limits.flags else x[:-1]
        elif kind == "conditional_walrus":
            v = x[:-1]
            _chosen = (v := x[1:]) if _limits.flags else x[:-1]
        elif kind == "short_circuit":
            v = x[:-1]
            _chosen = _limits.flags and (v := x[1:])
        elif kind == "held":
            if flags:
                x.as_strided_(x.shape, x.stride(), 1)
            v = x
        else:
            v = x
            if _limits.flags:
                v = x[1:]
        # The grid is the only reader of v, whose traced origin can be x.
        out = torch.empty((124,), dtype=x.dtype, device=x.device)
        for row in hl.tile(124):
            out[row] = v[row]
        return out

    x = torch.empty(132)[:128]
    with cpu_target():
        _limits.flags = ()
        bound = moved.bind((x, branch, ()))
        _limits.flags = (1,)
        assert moved.bind((x, branch, ())) is bound
    assert x[1:].data_ptr() % 16 == 4
    (view,) = _loaded_tensors(bound)
    host = bound.host_function
    assert host is not None
    with bound.env, host:
        assert view.storage_offset() == 0
        if branch == "held":
            assert cute_tensor_base_is_aligned(bound.env, view, 16)
            assert tensor_proven_base_alignment(bound.env, view) == 16
        else:
            assert bound.env.tensor_alignment_owner(view) is None
            assert not cute_tensor_base_is_aligned(bound.env, view, 16)
            assert tensor_proven_base_alignment(bound.env, view) is None


def _change_first_dimension(x: torch.Tensor) -> None:
    x.as_strided_((8 - _limits.start,), (1,))


@pytest.mark.parametrize(
    "kind", ["bool", "mapping", "callee", "resize", "comp", "prefix"]
)
def test_host_placement_tracks_the_origin_of_a_selection(kind: str) -> None:
    @helion.kernel(
        backend="cute", static_shapes=kind != "prefix", autotune_effort="none"
    )
    def choose(w, x, form: hl.constexpr):
        if form == "bool":
            v = (_limits.start and (w[:, 1:65],) or (w[:, :64],))[0]
        elif form == "mapping":
            choices = {_limits.start: w[:, :64], 1 - _limits.start: w[:, 1:65]}
            v = choices[0]
        elif form == "callee":
            v = (torch.clone if _limits.start == 0 else torch.detach)(w)
        elif form == "resize":
            _change_first_dimension(x)
            start = 8 - x.size(0)
            v = x.new_ones((64, 72))[:, start : start + 64]
        elif form == "comp":
            outputs = {i: w.new_empty((64, 64 + _limits.start)) for i in (0, 1)}
            v = outputs[0]
        else:
            row = x.new_ones((65,))[: _limits.stop]
            v = x.new_ones((64, 1)) * row
        out = w.new_empty((64, 64))
        for m, n in hl.tile([64, 64]):
            out[m, n] = v[m, n]
        return out

    w = torch.empty(64 * 72 + 1)[1:].view(64, 72)
    args = (w, torch.empty(8), kind)
    with cpu_target():
        _limits.start, _limits.stop = 0, 64
        bound = choose.bind(args)
        _limits.start, _limits.stop = 1, 65
        assert choose.bind(args) is bound
    host = bound.host_function
    assert host is not None
    env = bound.env
    with env, host:
        (view,) = _loaded_tensors(bound)
        assert not env.tensor_placement_is_known(view)
        assert tensor_proven_base_alignment(env, view) is None


@pytest.mark.parametrize("form", ["tuple", "list", "nested", "unpack"])
def test_constant_index_needs_a_held_sequence(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def choose(
        w: torch.Tensor, use_list: hl.constexpr, kind: hl.constexpr
    ) -> torch.Tensor:
        if use_list:
            choices = [w[:, 1:65]] * _limits.start + [w[:, :64]]
        else:
            choices = (w[:, 1:65],) * _limits.start + (w[:, :64],)
        nested = {"choices": choices}
        if kind == "nested":
            v = nested["choices"][0]
        elif kind == "unpack":
            v, *_remaining = choices
        else:
            v = choices[0]
        out = torch.empty_like(v)
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n]
        return out

    w = torch.empty(64, 72)
    args = w, form == "list", form
    with cpu_target():
        _limits.start = 0
        bound = choose.bind(args)
        _limits.start = 1
        assert choose.bind(args) is bound
    assert w[:, 1:65].data_ptr() % 16 == 4
    (view,) = _loaded_tensors(bound)
    assert view.storage_offset() == 0
    assert not bound.env.tensor_placement_is_known(view)


def test_starred_iterable_needs_a_held_length() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def choose(w, prefix):
        choices = (*range(_limits.start), w[:, :64], w[:, 1:65])
        v = choices[1]
        stable = (*prefix, *range(1), w[:, :64], w[:, 1:65])
        fixed = stable[2]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.size()):
            out[m, n] = v[m, n] + fixed[m, n]
        return out, v

    w = torch.empty(64, 72)
    args = w, (None,)
    with cpu_target():
        _limits.start = 1
        bound = choose.bind(args)
        host = load_host_function(bound, _copy_config(), lambda *args, **kwargs: None)
        assert host(*args)[1].storage_offset() == 0
        _limits.start = 0
        assert choose.bind(args) is bound
        assert host(*args)[1].storage_offset() == 1
    view, fixed = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(view)
    assert bound.env.tensor_placement_is_known(fixed)


@pytest.mark.parametrize("form", ["subscript", "nested", "starred"])
def test_nested_mapping_iteration_order_is_not_held(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def choose(w, flags, unpack: hl.constexpr, starred: hl.constexpr):
        if unpack:
            ((start, _stop),) = flags
        elif starred:
            (*((start, _stop),),) = flags
        else:
            start, _stop = flags[0]
        v = w[:, start : start + 64]
        out = torch.empty_like(v)
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n]
        return out, v

    w = torch.empty(64, 72)
    modes = form == "nested", form == "starred"
    first = w, ({0: None, 1: None},), *modes
    second = w, ({1: None, 0: None},), *modes
    with cpu_target():
        bound = choose.bind(first)
        host = load_host_function(bound, _copy_config(), lambda *args, **kwargs: None)
        assert host(*first)[1].storage_offset() == 0
        assert choose.bind(second) is bound
        assert host(*second)[1].storage_offset() == 1
    (view,) = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(view)


def test_container_arguments_and_literal_members_keep_placement() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copy(
        mapping: dict[str, torch.Tensor],
        rows: list[torch.Tensor],
        pair: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        x = mapping["x"]
        y = rows[0]
        z = pair[0]
        choices = {"w": [pair[1]]}
        w = choices["w"][0]
        v = w[:, w.size(1) - 64 :]
        allocate = torch.empty_like
        out = allocate(x)
        for m, n in hl.tile(x.size()):
            out[m, n] = x[m, n] + y[m, n] + z[m, n] + v[m, n]
        return out

    args = (
        {"x": torch.empty(64, 64)},
        [torch.empty(64, 64)],
        (torch.empty(64, 64), torch.empty(64, 72)),
    )
    with cpu_target():
        bound = copy.bind(args)
        code = bound.to_code(_copy_config())
    tensors = _loaded_tensors(bound)
    assert len(tensors) == 4
    for tensor in tensors:
        assert bound.env.tensor_placement_is_known(tensor)
    assert bound.env.tensor_placement_is_known(_stored_tensors(bound)[0])
    assert code.count("cute.arch.load(") == 4


def test_store_invalidates_the_alias_of_a_container() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def choose(w: torch.Tensor, inputs: list[torch.Tensor]) -> torch.Tensor:
        choices = [w[:, :64], w[:, :64]]
        alias = choices
        choices[1 - _limits.start] = w[:, 1:65]
        v = alias[0]
        fixed = inputs[0]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.size()):
            out[m, n] = v[m, n] + fixed[m, n]
        return out

    args = torch.empty(64, 72), [torch.empty(64, 64)]
    with cpu_target():
        _limits.start = 0
        bound = choose.bind(args)
        _limits.start = 1
        assert choose.bind(args) is bound
    changed, fixed = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(changed)
    assert bound.env.tensor_placement_is_known(fixed)


@pytest.mark.parametrize(
    "callee", ["attribute", "global", "method", "factory", "local"]
)
def test_allocation_needs_a_held_callee(
    callee: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def choose(w: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
        if kind == "attribute":
            v = _limits.op(w)
        elif kind == "global":
            v = _copy(w)
        elif kind == "method":
            v = getattr(w, _limits.method)()
        elif kind == "factory":
            v = getattr(w, _limits.method)((64, 64))
        else:
            fn = _limits.op
            v = fn(w)
        out = torch.empty_like(v)
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n]
        return out

    w = torch.empty(64 * 64 + 1)[1:].view(64, 64)
    with cpu_target():
        _limits.op = torch.clone
        _limits.method = "new_empty" if callee == "factory" else "clone"
        bound = choose.bind((w, callee))
        _limits.op = torch.detach
        _limits.method = "view" if callee == "factory" else "detach"
        monkeypatch.setitem(globals(), "_copy", torch.detach)
        assert choose.bind((w, callee)) is bound
    assert w.data_ptr() % 16 == 4
    (view,) = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(view)
    assert not bound.env.tensor_placement_is_known(_stored_tensors(bound)[0])


def test_unheld_call_can_move_its_argument_and_change_slice_bounds() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(w: torch.Tensor) -> torch.Tensor:
        x = w[:, :64]
        alias = x
        (torch.as_strided if _limits.start == 0 else torch.as_strided_)(
            x, (64, 63), x.stride(), 1
        )
        start = 64 - alias.size(1)
        v = w[:, start : start + 64]
        out = w.new_empty((64, 60))
        for m, n in hl.tile(out.size()):
            out[m, n] = alias[m, n] + v[m, n] + w[m, n]
        return out

    w = torch.empty(64, 72)
    with cpu_target():
        _limits.start = 0
        bound = moved.bind((w,))
        _limits.start = 1
        assert moved.bind((w,)) is bound
    x = w[:, :64]
    torch.as_strided_(x, (64, 63), x.stride(), 1)
    assert x.data_ptr() % 16 == w[:, 64 - x.size(1) :].data_ptr() % 16 == 4
    alias, view, base = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(alias)
    assert not bound.env.tensor_placement_is_known(view)
    assert bound.env.tensor_placement_is_known(base)


@pytest.mark.parametrize("form", ["expression", "statement", "factory"])
def test_unheld_call_can_mutate_an_unselected_receiver(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(w, x, branch: hl.constexpr, factory: hl.constexpr):
        if branch:
            if _limits.start:
                resize = x.resize_
            else:
                resize = tuple
        elif factory:
            resize = torch.empty if _limits.start == 0 else x.resize_
        else:
            resize = tuple if _limits.start == 0 else x.resize_
        resize((7,))
        start = 8 - x.size(0)
        v = w[:, start : start + 64]
        fixed = w[:, :64]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n] + fixed[m, n]
        return out, v

    w, x = torch.empty(64, 72), torch.empty(8)
    args = w, x, form == "statement", form == "factory"
    with cpu_target():
        _limits.start = 0
        bound = moved.bind(args)
        host = load_host_function(bound, _copy_config(), lambda *args, **kwargs: None)
        assert host(*args)[1].storage_offset() == 0
        _limits.start = 1
        assert moved.bind(args) is bound
        assert host(*args)[1].storage_offset() == 1
    assert x.size(0) == 7
    view, fixed = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(view)
    assert bound.env.tensor_placement_is_known(fixed)


@pytest.mark.parametrize("initial", [0, 1])
def test_nested_decorator_can_move_an_existing_view(initial: int) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(w):
        v = w[:, :64]
        if _limits.start:

            def decorate(fn):
                v.as_strided_((64, 64), (72, 1), 1)
                return fn

            @decorate
            def unused():
                pass

        out = torch.empty_like(v)
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n]
        return out, v

    args = (torch.empty(64, 72),)
    with cpu_target():
        _limits.start = initial
        bound = moved.bind(args)
        host = load_host_function(bound, _copy_config(), lambda *args, **kwargs: None)
        for start in (0, 1):
            _limits.start = start
            assert moved.bind(args) is bound
            _, v = host(*args)
            assert v.storage_offset() == start
    (view,) = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(view)


def test_nested_host_writes_are_applied_at_each_call() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(x):
        def shift(view):
            if _limits.start:
                view.as_strided_((64, 64), (72, 1), 1)

        left = torch.empty((64, 72), dtype=torch.float32)
        a = left[:, :64]
        shift(a)
        right = torch.empty((64, 72), dtype=torch.float32)
        b = right[:, :64]
        shift(b)
        control = torch.empty((64, 72), dtype=torch.float32)
        fixed = control[:, :64]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.size()):
            out[m, n] = a[m, n] + b[m, n] + fixed[m, n]
        return out, a, b

    args = (torch.empty(8),)
    with cpu_target():
        _limits.start = 0
        bound = moved.bind(args)
        host = load_host_function(bound, _copy_config(), lambda *args, **kwargs: None)
        for start in (0, 1):
            _limits.start = start
            assert moved.bind(args) is bound
            _, a, b = host(*args)
            assert a.storage_offset() == b.storage_offset() == start
    first, second, fixed = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(first)
    assert not bound.env.tensor_placement_is_known(second)
    assert bound.env.tensor_placement_is_known(fixed)


@pytest.mark.parametrize("form", ["selected", "capture", "alias", "out"])
def test_nested_host_call_can_change_a_slice_bound(form: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(x, kind: hl.constexpr):
        restride = torch.as_strided_

        def keep(t):
            pass

        def shrink(t):
            t.as_strided_((7,), (1,))

        def capture(unused):
            size.resize_((7,))

        def via_alias(t):
            if _limits.start:
                restride(t, (7,), (1,))

        def via_out(t):
            if _limits.start:
                torch.empty((7,), out=t)

        size = torch.empty((8,), dtype=torch.float32)
        if kind == "selected":
            (keep if _limits.start == 0 else shrink)(size)
        elif kind == "capture":
            fn = tuple if _limits.start == 0 else capture
            fn(())
        elif kind == "alias":
            via_alias(size)
        else:
            via_out(size)
        start = 8 - size.size(0)
        buf = torch.empty((64, 72), dtype=torch.float32)
        v = buf[:, start : start + 64]
        fixed = buf[:, :64]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.size()):
            out[m, n] = v[m, n] + fixed[m, n]
        return out, v

    args = torch.empty(8), form
    with cpu_target():
        _limits.start = 0
        bound = moved.bind(args)
        host = load_host_function(bound, _copy_config(), lambda *args, **kwargs: None)
        for start in (0, 1):
            _limits.start = start
            assert moved.bind(args) is bound
            assert host(*args)[1].storage_offset() == start
    view, fixed = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(view)
    assert bound.env.tensor_placement_is_known(fixed)


def test_nested_host_results_need_a_layout_proof_at_each_call() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(x):
        width = 64

        def make(t):
            return t.new_empty((64, width))

        # The width is fixed at the definition but varies at both calls.
        width = 64 + _limits.start
        a = make(x)
        b = make(x)
        fixed = x.new_empty((64, 64))
        for m, n in hl.tile(fixed.size()):
            a[m, n] = x[m, n]
            b[m, n] = x[m, n]
            fixed[m, n] = x[m, n]
        return a, b, fixed

    args = (torch.empty(64, 64),)
    with cpu_target():
        _limits.start = 0
        bound = copied.bind(args)
        host = load_host_function(bound, _copy_config(), lambda *args, **kwargs: None)
        for start in (0, 1):
            _limits.start = start
            assert copied.bind(args) is bound
            a, b, fixed = host(*args)
            assert a.stride() == b.stride() == (64 + start, 1)
            assert fixed.stride() == (64, 1)
    a, b, fixed = _stored_tensors(bound)
    assert not bound.env.tensor_placement_is_known(a)
    assert not bound.env.tensor_placement_is_known(b)
    assert bound.env.tensor_placement_is_known(fixed)


def test_nested_device_calls_preserve_host_view_placement() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def copied(x):
        v = x[:, :64]

        def double(t):
            return t + t

        def transform(t):
            return double(t) + 1

        shape = (tuple if _limits.start else list)(v.size())
        out = torch.empty_like(v)
        for m, n in hl.tile(shape):
            out[m, n] = transform(v[m, n])
        return out

    with cpu_target():
        _limits.start = 0
        bound = cpu_bind(copied, (torch.empty(64, 72),))
        code = bound.to_code(_copy_config())
    assert "cute.arch.load(v.iterator" in code
    assert "_cute_store_u32_vec(out.iterator" in code


def test_nested_method_capture_can_change_the_next_branch() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(w, x):
        y = w.new_empty((8,))
        if w.ndim == 2:
            if _limits.start:
                resize = x.resize_
            else:
                resize = tuple
            resize((7,))
            # The first call can unkey this test in the same outer block.
            if x.size(0) == 7:
                shrink = y.resize_
            else:
                shrink = tuple
            shrink((7,))
        start = 8 - x.size(0)
        offset = 8 - y.size(0)
        first = w[:, start : start + 64]
        second = w[:, offset : offset + 64]
        fixed = w[:, :64]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.size()):
            out[m, n] = first[m, n] + second[m, n] + fixed[m, n]
        return out

    args = torch.empty(64, 72), torch.empty(8)
    with cpu_target():
        _limits.start = 0
        bound = moved.bind(args)
        code = bound.to_code(_copy_config())
        _limits.start = 1
        assert moved.bind(args) is bound
    first, second, fixed = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(first)
    assert not bound.env.tensor_placement_is_known(second)
    assert bound.env.tensor_placement_is_known(fixed)
    assert code.count("cute.arch.load(") == 1
    assert "cute.arch.load(fixed.iterator" in code


@pytest.mark.parametrize("form", ["branch", "capture", "selection"])
def test_metadata_write_reaches_unpacked_locals_and_later_slice_bounds(
    form: str,
) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(x, branch: hl.constexpr, capture: hl.constexpr):
        a, b = x.new_empty((64, 72)), x.new_empty((64, 71))
        if branch:
            if _limits.start:
                a.resize_((64, 71))
        elif capture:
            if _limits.start:
                resize = a.resize_
            else:
                resize = tuple
            resize((64, 71))
        else:
            target = (b, a)[_limits.start]
            target.resize_((64, 71))
        local = a[:, :64]
        start = 72 - a.size(1)
        # Rebind a before the grid so its old tensor has no host name
        # there. Only one slice of the new allocation uses the old size.
        a = torch.empty((64, 72), dtype=torch.float32)
        v = a[:, start : start + 64]
        fixed = a[:, :64]
        out = torch.empty_like(fixed)
        for m, n in hl.tile(fixed.size()):
            out[m, n] = local[m, n] + v[m, n] + fixed[m, n]
        return out, local, v

    args = torch.empty(8), form == "branch", form == "capture"
    with cpu_target():
        _limits.start = 0
        bound = moved.bind(args)
        host = load_host_function(bound, _copy_config(), lambda *args, **kwargs: None)
        _, a, v = host(*args)
        assert (a.stride(0), v.storage_offset()) == (72, 0)
        _limits.start = 1
        assert moved.bind(args) is bound
        _, a, v = host(*args)
        assert (a.stride(0), v.storage_offset()) == (71, 1)
    local, view, fixed = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(local)
    assert not bound.env.tensor_placement_is_known(view)
    assert bound.env.tensor_placement_is_known(fixed)


@pytest.mark.parametrize("mutate", [True, False])
def test_comprehension_mutation_reaches_earlier_iterations(mutate: bool) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def moved(x: torch.Tensor, y: torch.Tensor, write: hl.constexpr) -> torch.Tensor:
        if write:
            _sizes = {
                i: t.as_strided_(t.shape, t.stride(), _limits.start).size(0)
                for i, t in ((0, x), (1, y))
            }
        else:
            _sizes = {i: t.size(0) for i, t in ((0, x), (1, y))}
        out = torch.empty_like(x)
        for m, n in hl.tile(x.size()):
            out[m, n] = x[m, n] + y[m, n]
        return out

    x, y = (torch.empty(64 * 64 + 1)[:-1].view(64, 64) for _ in range(2))
    with cpu_target():
        _limits.start = 0
        bound = moved.bind((x, y, mutate))
        _limits.start = 1
        assert moved.bind((x, y, mutate)) is bound
    assert x.as_strided(x.shape, x.stride(), _limits.start).data_ptr() % 16 == 4
    first, last = _loaded_tensors(bound)
    assert bound.env.tensor_placement_is_known(first) == (not mutate)
    assert bound.env.tensor_placement_is_known(last) == (not mutate)


@pytest.mark.parametrize("copy", ["contiguous", "reshape"])
def test_opaque_call_can_resize_a_conditional_copy(copy: str) -> None:
    @helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    def sliced(x: torch.Tensor, contiguous: hl.constexpr) -> torch.Tensor:
        if contiguous:
            y = x[::2].contiguous()
        else:
            y = torch.empty((2, 4), dtype=torch.float32).t().reshape(8)
        _change_first_dimension(y)
        start = 8 - y.size(0)
        w = torch.empty((64, 72), dtype=torch.bfloat16)
        v = w[:, start : start + 64]
        fixed = w[:, w.size(1) - 64 :]
        out = torch.empty_like(v)
        for m, n in hl.tile(v.size()):
            out[m, n] = v[m, n] + fixed[m, n]
        return out

    x = torch.empty(16)
    with cpu_target():
        _limits.start = 0
        bound = sliced.bind((x, copy == "contiguous"))
        _limits.start = 1
        assert sliced.bind((x, copy == "contiguous")) is bound
    y = (
        x[::2].contiguous()
        if copy == "contiguous"
        else torch.empty((2, 4)).t().reshape(8)
    )
    _change_first_dimension(y)
    w = torch.empty(64, 72, dtype=torch.bfloat16)
    assert w[:, 8 - y.size(0) :].data_ptr() % 16 == 2
    view, fixed = _loaded_tensors(bound)
    assert not bound.env.tensor_placement_is_known(view)
    assert bound.env.tensor_placement_is_known(fixed)


def test_slice_bounds_must_hold_on_reuse() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def sliced(w: torch.Tensor) -> torch.Tensor:
        start = _limits.start
        view = w[:, start : _limits.stop].t()
        fixed = w.shape[1] - 64
        other = w[:, fixed : fixed + 64].t()
        choices = (w[:, :64], w[:, 1:65])
        selected = choices[_limits.start]
        transposed = w[:, :64].transpose(0, _limits.start)
        out = torch.empty_like(view)
        for m, n in hl.tile(view.size()):
            out[m, n] = view[m, n] + other[m, n] + selected[m, n] + transposed[m, n]
        return out

    w = torch.empty((64, 72), dtype=torch.bfloat16)
    with cpu_target():
        _limits.start, _limits.stop = 0, 64
        bound = sliced.bind((w,))
        _limits.start, _limits.stop = 1, 65
        assert sliced.bind((w,)) is bound
    assert w[:, _limits.start : _limits.stop].data_ptr() % 16 == 2
    env = bound.env
    host = bound.host_function
    assert host is not None
    view, other, selected, transposed = _loaded_tensors(bound)
    assert transposed.stride() == (72, 1)
    assert w[:, :64].transpose(0, _limits.start).stride() == (1, 72)
    env.compiler_fact_specialization_facts |= frozenset({"input_tensor_metadata"})
    with env, host:
        assert tensor_has_specialized_base_alignment(
            env, host.params.arguments["w"], 16
        )
        for unheld in (view, selected, transposed):
            assert input_view_copy_facts(env, unheld) is None
            assert not _tensor_is_16b_aligned(env, unheld)
            assert not cute_tensor_base_is_aligned(env, unheld, 16)
            assert tensor_proven_base_alignment(env, unheld) is None
        assert input_view_copy_facts(env, other) is not None
        assert _tensor_is_16b_aligned(env, other)
        assert cute_tensor_base_is_aligned(env, other, 16)
        assert tensor_proven_base_alignment(env, other) == 16


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_operand_matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), w.size(0)], dtype=x.dtype, device=x.device)
    wt = w.t()
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_operand_matmul_after_host_loop(
    x: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([x.size(0), w.size(0)], dtype=x.dtype, device=x.device)
    wt = w.t()
    for _i in range(1):
        wt.as_strided_(wt.shape, wt.stride(), wt.storage_offset() // 4)
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@pytest.mark.parametrize(
    "kernel",
    [_transposed_operand_matmul, _transposed_operand_matmul_after_host_loop],
)
@skipUnlessBackends(["cute"])
def test_host_loop_before_the_grid_leaves_a_matmul_view_unproved(
    kernel: Kernel[torch.Tensor],
) -> None:
    """The host-view proof stops at the grid and does not follow a host loop,
    which can move a view in place before the device reads it. With such a
    loop ahead of the grid, matmul copy specialization
    (``input_view_copy_facts``) and the tcgen05 operand-prologue alignment
    proof (``_tensor_is_16b_aligned``) decline the transposed operand."""
    args = (
        torch.empty((128, 64), dtype=torch.bfloat16),
        torch.empty((64, 64), dtype=torch.bfloat16),
    )
    bound = cpu_bind(kernel, args)
    host = bound.host_function
    assert host is not None
    loaded = _loaded_tensors(bound)
    view = next(t for t in loaded if bound.env.tensor_input_source(t) is None)
    bound.env.compiler_fact_specialization_facts |= frozenset({"input_tensor_metadata"})
    with (
        bound.env,
        host,
        patch(
            "helion._compiler.cute.input_view_layout.tensor_has_specialized_base_alignment",
            return_value=True,
        ),
    ):
        facts = input_view_copy_facts(bound.env, view)
        aligned = _tensor_is_16b_aligned(bound.env, view)
    proved = kernel is _transposed_operand_matmul
    assert (facts is not None) is proved
    assert aligned is proved
