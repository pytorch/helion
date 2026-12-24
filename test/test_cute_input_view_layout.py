from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.input_view_layout import input_view_copy_facts
from helion._compiler.cute.tcgen05.operand_prologue import _tensor_is_16b_aligned
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.language import memory_ops

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion._compiler.compile_environment import CompileEnvironment
    from helion.runtime.kernel import Kernel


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
    source = next(
        node.args[0].meta["val"]
        for graph in host.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is memory_ops.load
    )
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
    assert (facts is not None) == (kernel in (_known_view, _asserted_view))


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
        source = next(
            node.args[0].meta["val"]
            for graph in host.device_ir.graphs
            for node in graph.graph.nodes
            if node.target is memory_ops.load
        )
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
    loaded = [
        node.args[0].meta["val"]
        for graph in host.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is memory_ops.load
    ]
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
