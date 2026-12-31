"""CPU checks for autodiff tangent padding and singleton shape effects."""

from __future__ import annotations

import ast
import copy
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch
from torch._inductor.codecache import PyCodeCache
from torch.fx.experimental.proxy_tensor import make_fx

import helion
from helion._compiler.compile_environment import FixedBlockSizeSource
from helion._compiler.device_ir import RootGraphInfo
from helion._testing import cpu_render_target
from helion._testing import matchesBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.autodiff_shapes import ALIAS_SHAPE_CASES
from helion._testing.autodiff_shapes import alias_shape_backward
from helion._testing.autodiff_shapes import alias_shape_case
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import _interpret_libdevice
from helion._testing.triton_codegen import interpret_triton_kernel
from helion.experimental.autodiff import FXToHelionConverter
from helion.experimental.autodiff import GraphAnalyzer
from helion.experimental.autodiff import InputMapping
from helion.experimental.autodiff import _collect_reduce_dims
from helion.experimental.autodiff import _collect_store_reduce_dims
from helion.experimental.autodiff import _is_reduction
from helion.experimental.autodiff import _reduction_dims_and_keepdim
from helion.experimental.autodiff import differentiate_graph
import helion.language as hl
from helion.runtime.ref_mode import RefMode

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["triton", "cute"])]


# Each named case has a distinct coupled shape/dataflow proof; the rationale
# and complete list live beside ALIAS_SHAPE_CASES, rather than a product grid.
@pytest.mark.parametrize("case", ALIAS_SHAPE_CASES)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_alias_branches_preserve_compatible_physical_ranks(case: str) -> None:
    forward, inputs, blocks = alias_shape_case(case, "cpu")
    outputs = forward(*inputs)
    graph, converter, module, source = alias_shape_backward(forward, inputs, outputs)
    view_rewrites = case in (
        "scalar_mask",
        "broadcast_mask",
        "independent_outputs",
        "shared_nonlinear_outputs",
        "shared_scalar_gate",
        "reduced_expanded_mask",
        "counted_expanded_mask",
    )
    local_expand = case in (
        "reduced_expanded_mask",
        "counted_expanded_mask",
        "sum_then_expand",
        "sum_then_count",
        "unsqueeze_expand_mask",
        "unsqueeze_counted_mask",
        "sliced_unsqueeze_mask",
        "sliced_unsqueeze_count",
        "singleton_row_expand",
    )
    if case in ("broadcast_product", "nonlinear_broadcast_product"):
        # The full 8x2 operand supplies the iteration shape, so expanding
        # the 8x1 operand to that width is an ordinary broadcast.
        assert converter._iter_tensor_name() == "input_1"
    normalized = view_rewrites or local_expand
    assert (converter.backward_graph is not graph) == normalized
    if normalized:
        targets = (torch.ops.aten.unsqueeze.default, torch.ops.aten.squeeze.dim)
        added_views = sum(
            node.target in targets for node in converter.backward_graph.nodes
        ) > sum(node.target in targets for node in graph.nodes)
        assert added_views == view_rewrites
    assert sum(
        bool(node.meta.get("helion_local_expand"))
        for node in converter.backward_graph.nodes
    ) == int(local_expand)
    with cpu_render_target():
        bound = cpu_bind(
            cast("helion.Kernel[object]", module.backward_kernel),
            (*(torch.ones_like(output) for output in outputs), *inputs),
        )
        bound.to_code(helion.Config(block_sizes=blocks))

    if case in ("sliced_unsqueeze_mask", "sliced_unsqueeze_count"):
        assert "input_1_tile = input_1[:]" in source
    if case == "singleton_row_expand":
        assert "input_1_tile = input_1[0:1," in source


def test_unsupported_multi_axis_squeeze_is_rejected_before_compilation() -> None:
    def forward(value: torch.Tensor) -> tuple[torch.Tensor]:
        return (value.squeeze().sin().view(value.shape),)

    inputs = (torch.randn(1, 8, 1, 16),)
    # The legacy alias path emits two extra axes and fails native compilation.
    # Preserve the explicit rejection instead of pretending this graph works.
    with pytest.raises(helion.exc.AutodiffNotSupported, match="squeeze without dim"):
        alias_shape_backward(forward, inputs, forward(*inputs))


def test_local_expand_rejects_unmappable_input() -> None:
    def forward(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor]:
        counts = mask.expand(8, 2).sum(1, keepdim=True)
        return (torch.where((counts > 1).unsqueeze(-1), value, 0),)

    inputs = (torch.randn(8, 16, 32), torch.ones(8, 1, dtype=torch.bool))
    # The singleton mask axis cannot map to any iteration axis. The loader
    # cannot establish a physical shape for the local replication proof.
    with pytest.raises(
        helion.exc.AutodiffNotSupported,
        match="local expand requires a logically shaped input",
    ):
        alias_shape_backward(forward, inputs, forward(*inputs))


def test_local_expand_preserves_tiled_singleton_reduction_input() -> None:
    def forward(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor]:
        counts = mask.expand(1, 2).sum(1, keepdim=True)
        return (torch.where(counts > 1, value, 0),)

    inputs = (torch.randn(8, 16), torch.ones(1, 1, dtype=torch.bool))
    # The literal leading singleton stays intact on every row tile.
    _, _, _, source = alias_shape_backward(forward, inputs, forward(*inputs))
    assert "input_1[0:1, :]" in source
    assert ".expand(" in source


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("operation", ["sum", "mean", "scaled_mean", "negated_sum"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_scalar_tangent_arithmetic_keeps_the_existing_broadcast_axis(
    dim: int, operation: str
) -> None:
    def forward(x: torch.Tensor) -> tuple[torch.Tensor]:
        if operation == "sum":
            return (x.sum(dim),)
        if operation == "mean":
            return (x.mean(dim),)
        if operation == "scaled_mean":
            return (3 * x.mean(dim),)
        return (-x.sum(dim),)

    _render_backward(forward, dim)


@pytest.mark.parametrize(
    "operation,axes,view_dim",
    [
        ("sum", (0, 1), None),
        ("sum", (0, 2), None),
        ("sum", (1, 2), None),
        ("mean", (0, 1), None),
        ("mean", (0, 2), None),
        ("mean", (1, 2), None),
        ("sum", (1, 2), -1),
        ("sum", (1, 2), 0),
    ],
    ids=[
        "sum-leading",
        "sum-separated",
        "sum-trailing",
        "mean-leading",
        "mean-separated",
        "mean-trailing",
        "trailing-view-roundtrip",
        "leading-view-roundtrip",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_multi_axis_tangent_scalar_views_preserve_gradient_values(
    operation: str, axes: tuple[int, int], view_dim: int | None
) -> None:
    def forward(x: torch.Tensor) -> tuple[torch.Tensor]:
        y = x.sum(axes) if operation == "sum" else x.mean(axes)
        if view_dim is None:
            return (y,)
        return (y + (y.unsqueeze(view_dim) * 3).squeeze(view_dim),)

    x = torch.zeros(8, 16, 32)
    # Different gradient entries expose accidental broadcasting across the
    # two padding axes; a uniform gradient would hide the wrong values.
    gradient = torch.arange(1, forward(x)[0].numel() + 1, dtype=x.dtype)
    graph = differentiate_graph(make_fx(forward)(x).graph, (x,))
    converter = FXToHelionConverter(
        graph,
        [InputMapping("x_1", "x", x)],
        (x,),
        (tuple(gradient.shape),),
        forward_reduce_dims=axes,
    )
    module = PyCodeCache.load(converter.convert())
    config = helion.Config(block_sizes=[2, 4, 8])
    with cpu_render_target():
        eager = helion.kernel(
            module.backward_kernel.fn,
            config=config,
            ref_mode=RefMode.EAGER,
            autotune_effort="none",
        )
        actual = eager(gradient, x)
        if isinstance(actual, tuple):
            (actual,) = actual
        x_ref = x.detach().requires_grad_()
        (expected,) = torch.autograd.grad(forward(x_ref), (x_ref,), (gradient,))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        bound = cpu_bind(
            cast("helion.Kernel[object]", module.backward_kernel), (gradient, x)
        )
        bound.to_code(config)


def _render_backward(
    forward: Callable[[torch.Tensor], tuple[torch.Tensor]],
    dim: int,
    cast_kind: str | None = None,
) -> None:
    x = torch.randn(8, 16, 32)
    graph = make_fx(forward)(x).graph
    gradient = torch.randn_like(forward(x)[0])
    backward_graph = differentiate_graph(graph, (x,))
    if cast_kind is not None:
        casts = [
            node
            for node in backward_graph.nodes
            if node.target
            in (
                torch.ops.aten._to_copy.default,
                torch.ops.prims.convert_element_type.default,
            )
        ]
        assert casts
        for node in casts:
            dtype = node.kwargs["dtype"] if node.kwargs else node.args[1]
            if cast_kind == "prims":
                node.target = torch.ops.prims.convert_element_type.default
                node.args = (node.args[0], dtype)
                node.kwargs = {}
            else:
                node.target = torch.ops.aten._to_copy.default
                node.args = (node.args[0],)
                node.kwargs = {"dtype": dtype}
    converter = FXToHelionConverter(
        backward_graph,
        [InputMapping("x_1", "x", x)],
        (x,),
        (tuple(gradient.shape),),
        forward_reduce_dims=(dim,),
    )
    source = converter.convert()
    # The load owns the None index. Arithmetic and casts must not insert it again.
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id.endswith(("_tile", "_val"))
        ):
            assert not any(
                isinstance(index, ast.Constant) and index.value is None
                for index in ast.walk(node.slice)
            )
    module = PyCodeCache.load(source)
    with cpu_render_target():
        bound = cpu_bind(
            cast("helion.Kernel[object]", module.backward_kernel), (gradient, x)
        )
        # Different block sizes distinguish tile coordinates from global shapes.
        bound.to_code(helion.Config(block_sizes=[2, 4, 8]))


@pytest.mark.parametrize("dim,cast_kind", [(1, "aten"), (2, "prims")])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_dtype_cast_preserves_the_tangent_broadcast_axis(
    dim: int, cast_kind: str
) -> None:
    def forward(x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x.mean(dim).to(torch.bfloat16),)

    _render_backward(forward, dim, cast_kind)


@pytest.mark.parametrize(
    "identity",
    [
        "plain",
        "unsqueeze_squeeze",
        "view",
        "scalar_between_views",
        "cast_between_views",
        "scalar_middle_views",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_mixed_outputs_do_not_prebroadcast_the_full_rank_tangent(identity: str) -> None:
    def forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        full = 2 * x
        if identity == "unsqueeze_squeeze":
            full = full.unsqueeze(-1).squeeze(-1)
        elif identity == "view":
            full = full.view(x.shape)
        elif identity == "scalar_between_views":
            full = (full.unsqueeze(-1) * 3).squeeze(-1)
        elif identity == "cast_between_views":
            full = (full.unsqueeze(-1).to(torch.bfloat16) * 3).squeeze(-1)
        elif identity == "scalar_middle_views":
            full = (full.unsqueeze(1) * 3).squeeze(1)
        return full, x.mean(-1)

    x = torch.randn(8, 16, 32)
    outputs = forward(x)
    backward_graph = differentiate_graph(make_fx(forward)(x).graph, (x,))
    converter = FXToHelionConverter(
        backward_graph,
        [InputMapping("x_1", "x", x)],
        (x,),
        tuple(tuple(output.shape) for output in outputs),
        forward_reduce_dims=(2,),
    )
    source = converter.convert()
    source_tree = ast.parse(source)
    for name, padded in (("grad_out_0", False), ("grad_out_1", True)):
        loads = [
            node
            for node in ast.walk(source_tree)
            if isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == name
        ]
        assert len(loads) == 1
        assert (
            any(
                isinstance(index, ast.Constant) and index.value is None
                for index in ast.walk(loads[0].slice)
            )
            == padded
        )
    if identity == "unsqueeze_squeeze":
        # Unlike the reduced tangent, this load has no padding to consume.
        assert any(
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "grad_out_0_tile"
            and any(
                isinstance(index, ast.Constant) and index.value is None
                for index in ast.walk(node.slice)
            )
            for node in ast.walk(source_tree)
        )
    module = PyCodeCache.load(source)
    with cpu_render_target():
        bound = cpu_bind(
            cast("helion.Kernel[object]", module.backward_kernel),
            (torch.ones_like(outputs[0]), torch.ones_like(outputs[1]), x),
        )
        bound.to_code(helion.Config(block_sizes=[2, 4, 8]))


# Distinct proof edges, not a Cartesian grid: endpoint kind, completed/nested
# pairs, padding orientation, and an unpaired consumer whose shape must stay intact.
@pytest.mark.parametrize(
    "case",
    [
        "vector_endpoint",
        "vector_scalar_endpoint",
        "identity_view",
        "nested",
        "reduced_last",
        "reduced_middle",
        "reduced_vector_leading",
        "reduced_vector_trailing",
        "unpaired_transpose",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_inverse_views_restore_existing_padding(case: str) -> None:
    if case in ("vector_endpoint", "vector_scalar_endpoint", "identity_view"):
        shape, blocks = (128,), [16]
    elif case == "unpaired_transpose":
        shape, blocks = (128, 1), [16, 1]
    elif case.startswith("reduced_vector"):
        shape, blocks = (8, 16), [2, 4]
    else:
        shape, blocks = (8, 16, 32), [2, 4, 8]
    dim = {
        "reduced_last": 2,
        "reduced_middle": 1,
        "reduced_vector_leading": 0,
        "reduced_vector_trailing": 1,
    }.get(case)

    def forward(x: torch.Tensor) -> tuple[torch.Tensor]:
        value = 2 * x
        if case == "vector_endpoint":
            value = value.view(-1, 1).squeeze(-1)
        elif case == "vector_scalar_endpoint":
            value = (3 * value.view(-1, 1)).squeeze(-1)
        elif case == "identity_view":
            value = (3 * value.unsqueeze(-1).view(128, 1)).squeeze(-1)
        elif case == "nested":
            value = value.unsqueeze(-1).unsqueeze(0).squeeze(0).squeeze(-1)
        elif case == "unpaired_transpose":
            value = value.t().squeeze(0)
        else:
            assert dim is not None
            value = value.mean(dim)
            if case == "reduced_vector_trailing":
                value = (3 * value.unsqueeze(0)).squeeze(0)
            elif case == "reduced_vector_leading":
                value = (3 * value.view(-1, 1)).squeeze(-1)
            else:
                value = (3 * value.unsqueeze(-1)).squeeze(-1)
        return (value,)

    x = torch.randn(shape)
    output = forward(x)[0]
    backward_graph = differentiate_graph(make_fx(forward)(x).graph, (x,))
    converter = FXToHelionConverter(
        backward_graph,
        [InputMapping("x_1", "x", x)],
        (x,),
        (tuple(output.shape),),
        forward_reduce_dims=() if dim is None else (dim,),
    )
    module = PyCodeCache.load(converter.convert())
    with cpu_render_target():
        bound = cpu_bind(
            cast("helion.Kernel[object]", module.backward_kernel),
            (torch.ones_like(output), x),
        )
        bound.to_code(helion.Config(block_sizes=blocks))


@pytest.mark.parametrize(
    "case",
    [
        "vector",
        "view",
        "nested",
        "reduced_middle",
        "reshaped_padding",
        "elided_padding",
        "incompatible_axes",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_inverse_views_join_compatible_tangent_branches(case: str) -> None:
    if case in ("vector", "view"):
        shape, blocks = (128,), [16]
    elif case == "reshaped_padding":
        shape, blocks = (8, 16), [2, 4]
    elif case == "incompatible_axes":
        shape, blocks = (8, 1), [2]
    else:
        shape, blocks = (8, 16, 32), [2, 4, 8]

    def forward(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if case == "incompatible_axes":
            value = (2 * x).unsqueeze(-1)
            return value.squeeze(-1), (3 * value).squeeze(1), (5 * x).expand(-1, 16)
        if case == "reshaped_padding":
            value = x.mean(1).unsqueeze(0)
            return value.squeeze(0), (3 * value).squeeze(0)
        if case == "elided_padding":
            value = x.mean(-1)
        else:
            value = x.mean(1) if case == "reduced_middle" else 2 * x
        value = value.unsqueeze(-1)
        if case == "view":
            return value.view(-1), (3 * value).view(-1)
        if case == "nested":
            value = value.unsqueeze(0)
            return value.squeeze(0).squeeze(-1), (3 * value).squeeze(0).squeeze(-1)
        return value.squeeze(-1), (3 * value).squeeze(-1)

    x = torch.randn(shape)
    outputs = forward(x)
    graph = differentiate_graph(make_fx(forward)(x).graph, (x,))
    converter = FXToHelionConverter(
        graph,
        [InputMapping("x_1", "x", x)],
        (x,),
        tuple(tuple(value.shape) for value in outputs),
        forward_reduce_dims=(1,)
        if case in ("reduced_middle", "reshaped_padding")
        else ((2,) if case == "elided_padding" else ()),
    )
    source = converter.convert()
    if case == "incompatible_axes":
        axes = {
            node.args[1]
            for node in graph.nodes
            if node.target is torch.ops.aten.unsqueeze.default
        }
        assert {1, 2}.issubset(axes)
        # The join has equal shapes but different inserted axes. It must keep
        # the ordinary reduction-path inverse, not select either branch's axis.
        assert ".squeeze(-1)" in source
    module = PyCodeCache.load(source)
    with cpu_render_target():
        bound = cpu_bind(
            cast("helion.Kernel[object]", module.backward_kernel),
            (*(torch.ones_like(value) for value in outputs), x),
        )
        bound.to_code(helion.Config(block_sizes=blocks))


# Every entry exercises a distinct primal/tangent shape effect: singleton
# placement, arbitrary reshape composition, loader padding or branch roundtrip.
# This is a graph-regression list rather than a Cartesian tuning grid.
@pytest.mark.parametrize(
    "case",
    [
        "single",
        "multiple",
        "middle",
        "mixed",
        "arbitrary",
        "composed_arbitrary",
        "restored_arbitrary",
        "noop_squeeze",
        "leading_singleton",
        "trailing_singleton",
        "leading_roundtrip",
        "trailing_roundtrip",
        "multiple_loader_padding",
        "expanded_padding",
        "intermediate_padding",
        "later_arbitrary",
    ],
)
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_nonlinear_primal_and_tangent_views_share_shapes(case: str) -> None:
    # Each named graph covers a distinct shape effect; this is not a knob product.
    shape = (
        (128,)
        if case
        in (
            "single",
            "multiple",
            "arbitrary",
            "composed_arbitrary",
            "restored_arbitrary",
        )
        else (8, 16, 32)
    )
    if case in ("leading_singleton", "leading_roundtrip"):
        shape = (1, 128)
    elif case in ("trailing_singleton", "trailing_roundtrip"):
        shape = (128, 1)
    elif case in ("multiple_loader_padding", "intermediate_padding"):
        shape = (1, 8, 16, 1)
    elif case == "expanded_padding":
        shape = (8, 1, 16)
    elif case == "later_arbitrary":
        shape = (8, 16)
    blocks = (
        [1 if size == 1 else 16 for size in shape]
        if len(shape) == 2
        else ([16] if len(shape) == 1 else [2, 4, 8])
    )

    if case in ("multiple_loader_padding", "intermediate_padding"):
        blocks = [1, 2, 4, 1]
    elif case == "expanded_padding":
        blocks = [4, 1, 8]

    def forward(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if case == "later_arbitrary":
            return (x.view(8, 16, 1).sin().view(128).cos().view(8, 16),)
        if case == "multiple_loader_padding":
            return (x.view(8, 16).sin(),)
        if case == "intermediate_padding":
            return (x.view(8, 16).sin().view(8, 16, 1),)
        if case == "expanded_padding":
            return (x.view(8, 16).sin().view(8, 1, 16).sum(-1),)
        if case == "single":
            return (x.view(-1, 1).sin().squeeze(-1),)
        if case == "multiple":
            value = x.view(1, -1, 1, 1).sin()
            return (value.squeeze(0).squeeze(-1).squeeze(-1),)
        if case == "arbitrary":
            return (x.view(8, 16).sin().view(128),)
        if case == "composed_arbitrary":
            return ((2 * x.view(8, 16)).view(8, 16, 1).sin().view(128),)
        if case == "restored_arbitrary":
            return ((2 * x.view(8, 16)).view(128).view(128, 1).sin().view(128),)
        if case in ("leading_roundtrip", "trailing_roundtrip"):
            value = x.squeeze()
            return (value.sin(), (3 * value.unsqueeze(0)).sin().squeeze(0))
        if case == "leading_singleton":
            return (x.squeeze(0).sin(),)
        if case == "trailing_singleton":
            return (x.squeeze(-1).sin(),)
        if case == "noop_squeeze":
            return (x.squeeze().sin(),)
        value = x.view(8, 1, 16, 32).sin().squeeze(1)
        return (value, x.mean(-1)) if case == "mixed" else (value,)

    x = torch.randn(shape)
    outputs = forward(x)
    graph = differentiate_graph(make_fx(forward)(x).graph, (x,))
    before = str(graph)
    converter = FXToHelionConverter(
        graph,
        [InputMapping("x_1", "x", x)],
        (x,),
        tuple(tuple(value.shape) for value in outputs),
        forward_reduce_dims=(2,) if case == "mixed" else (),
    )
    source = converter.convert()
    if case == "expanded_padding":
        # Expand retains the loaded rank; the final view must not duplicate it.
        assert not any(
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id.endswith(("_tile", "_val"))
            and any(
                isinstance(index, ast.Constant) and index.value is None
                for index in ast.walk(node.slice)
            )
            for node in ast.walk(ast.parse(source))
        )
    module = PyCodeCache.load(source)
    assert str(graph) == before
    if case in (
        "arbitrary",
        "multiple_loader_padding",
        "intermediate_padding",
        "later_arbitrary",
    ):
        # Arbitrary reshapes and unsupported padding keep the previous graph.
        assert converter.backward_graph is graph
    with cpu_render_target():
        bound = cpu_bind(
            cast("helion.Kernel[object]", module.backward_kernel),
            (*(torch.ones_like(value) for value in outputs), x),
        )
        bound.to_code(helion.Config(block_sizes=blocks))


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_local_expand_uses_literal_singleton_iteration_load() -> None:
    forward, inputs, blocks = alias_shape_case("literal_singleton_expand", "cpu")
    _graph, _converter, module, source = alias_shape_backward(
        forward, inputs, forward(*inputs)
    )
    tree = ast.parse(source)
    loads = {
        statement.targets[0].id: ast.unparse(statement.value)
        for statement in ast.walk(tree)
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
    }
    assert loads["input_1_tile"] == "input_1[0:1, :]"
    assert loads["expand_val"] == "input_1_tile.expand(2, 2)"
    # CuTe's separate multidimensional-reduction limitation still applies;
    # the rank proof and generated singleton load are backend-independent.
    if matchesBackends(["triton"]):
        with cpu_render_target():
            bound = cpu_bind(
                cast("helion.Kernel[object]", module.backward_kernel),
                (torch.ones_like(inputs[0]), *inputs),
            )
            bound.to_code(helion.Config(block_sizes=blocks))


def test_local_expand_rejects_unmappable_direct_unsqueeze() -> None:
    def forward(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor]:
        counts = mask.unsqueeze(-1).expand(8, 1, 2).sum(-1)
        return (torch.where((counts > 1).unsqueeze(-1), value, 0),)

    inputs = (torch.randn(8, 16, 32), torch.ones(8, 1, dtype=torch.bool))
    # This direct-placeholder path is unmappable, not an actual padded load.
    # test_emitted_unsqueeze_does_not_hide_loader_padding checks that separately.
    with pytest.raises(
        helion.exc.AutodiffNotSupported,
        match="local expand requires a logically shaped input",
    ):
        alias_shape_backward(forward, inputs, forward(*inputs))


def test_emitted_unsqueeze_does_not_hide_loader_padding() -> None:
    def control(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor]:
        counts = mask.sum(-1)
        return (torch.where((counts > 1).unsqueeze(-1), value, 0),)

    def forward(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor]:
        counts = mask.sum(-1).unsqueeze(-1).expand(16, 2).sum(-1)
        return (torch.where((counts > 1).unsqueeze(-1), value, 0),)

    inputs = (torch.randn(8, 16, 32), torch.ones(16, 32, dtype=torch.bool))
    # The mask maps to axes 1 and 2, but is missing tiled axis 0. Check the
    # actual loader of the otherwise equivalent reduction-only control.
    _graph, _converter, _module, source = alias_shape_backward(
        control, inputs, control(*inputs)
    )
    assert "input_1_tile = input_1[None, tile_1, :]" in source
    with pytest.raises(
        helion.exc.AutodiffNotSupported,
        match="local expand requires a logically shaped input",
    ):
        alias_shape_backward(forward, inputs, forward(*inputs))


@pytest.mark.parametrize(
    "case",
    [
        "coinciding",
        "leading",
        "blocked",
        "rank_gate",
        "two_aliases",
        "singleton_operand",
        "sum_chain",
        "sum_chain_squeezed",
    ],
)
def test_aliased_expand_count_is_rejected(case: str) -> None:
    def forward(
        value: torch.Tensor, mask: torch.Tensor, *others: torch.Tensor
    ) -> tuple[torch.Tensor]:
        if case in ("two_aliases", "singleton_operand"):
            other = others[0]
            if case == "two_aliases":
                other = other.expand(8, 16)
            counts = (mask.expand(8, 16) & other).sum(-1, keepdim=True)
        elif case in ("sum_chain", "sum_chain_squeezed"):
            keepdim = case == "sum_chain"
            counts = mask.expand(8, 16).sum(0, keepdim=keepdim).sum(-1)
        elif case == "coinciding":
            # An iteration-sized extent is not a local literal expansion.
            counts = (mask.expand(8, 16).to(torch.int64) * 2).sum(-1, keepdim=True)
        elif case == "leading":
            counts = mask.expand(2, 16).sum(0)
        elif case == "blocked":
            # This later arbitrary reshape disables singleton normalization.
            counts = mask.expand(8, 2).sum(-1).view(4, 2).sin().view(8, 1)
        else:
            # A loader rank gap of two skips the whole normalization pass.
            counts = mask.expand(2).sum(0)
        return (torch.where(counts > 1, value, 0),)

    if case == "rank_gate":
        inputs = (torch.randn(8, 16, 32), torch.ones(1, dtype=torch.bool))
    elif case == "leading":
        inputs = (torch.randn(8, 16), torch.ones(16, dtype=torch.bool))
    else:
        inputs = (torch.randn(8, 16), torch.ones(8, 1, dtype=torch.bool))
    if case in ("two_aliases", "singleton_operand"):
        inputs = (*inputs, torch.ones(8, 1, dtype=torch.bool))
    with pytest.raises(
        helion.exc.AutodiffNotSupported,
        match="sum over an aliased expand requires explicit replication",
    ):
        alias_shape_backward(forward, inputs, forward(*inputs))


@pytest.mark.parametrize(
    "case", ["scalar_reduce", "scalar_reduce_negative", "scalar_reshape"]
)
def test_scalar_mask_aliases_still_convert(case: str) -> None:
    def forward(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor]:
        if case == "scalar_reshape":
            condition = mask.expand(8, 16).view(128)
        else:
            condition = mask.sum(-1 if case == "scalar_reduce_negative" else 0) > 0
        return (torch.where(condition, value, 0),)

    inputs = (torch.randn(128), torch.tensor(True))
    # Scalar dim=0/-1 reductions have no aliased axis to validate. The reshape
    # retains a scalar alias, which the full-sized where operand broadcasts.
    alias_shape_backward(forward, inputs, forward(*inputs))


def test_aliased_reshape_count_is_rejected() -> None:
    def forward(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor]:
        count = mask.expand(8, 16).view(128).sum(0)
        return (torch.where(count > 1, value, 0),)

    inputs = (torch.randn(128), torch.tensor(True))
    with pytest.raises(
        helion.exc.AutodiffNotSupported,
        match="sum over an aliased expand requires explicit replication",
    ):
        alias_shape_backward(forward, inputs, forward(*inputs))


def test_only_scalar_max_and_min_are_reductions() -> None:
    for op in (torch.ops.aten.max, torch.ops.aten.min):
        assert _is_reduction(op.default)
        assert not _is_reduction(op.other)
        assert not _is_reduction(op.dim)


def test_reduction_argument_parsing_preserves_collector_defaults() -> None:

    def store(target, index, value):
        pass

    # Each form changes argument spelling or axis semantics; no compilation.
    forms = [
        ((), {}, set(), False, {0, 1, 2}),
        ((None,), {}, set(), False, {0, 1, 2}),
        (([],), {}, set(), False, {0, 1, 2}),
        (((),), {}, set(), False, {0, 1, 2}),
        (([-1, 0],), {}, {-1, 0}, False, {0, 2}),
        ((), {"dim": -1, "keepdim": True}, {-1}, True, {2}),
        (([0, -1], True), {}, {0, -1}, True, {0, 2}),
        (([0, "unsupported"],), {}, {0}, False, {0}),
    ]
    for args, kwargs, raw, keepdim, normalized_all in forms:
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        target = graph.placeholder("target")
        reduction = graph.call_function(
            torch.ops.aten.sum.dim_IntList, (source, *args), kwargs
        )
        graph.call_function(store, (target, None, reduction))
        assert _reduction_dims_and_keepdim(reduction) == (raw, keepdim)
        assert _reduction_dims_and_keepdim(reduction, ndim=3, implicit_all=True) == (
            normalized_all,
            keepdim,
        )
        assert _collect_reduce_dims(graph) == raw
        assert _collect_reduce_dims(graph, iter_ndim=3) == {dim % 3 for dim in raw}
        assert _collect_reduce_dims(graph, skip_keepdim=True) == (
            set() if keepdim else raw
        )
        assert _collect_store_reduce_dims(graph) == {
            "target": frozenset() if keepdim else frozenset(raw)
        }

    # Filtering keepdim happens before normalization, including scalar dims.
    graph = torch.fx.Graph()
    source = graph.placeholder("scalar")
    graph.call_function(torch.ops.aten.sum.dim_IntList, (source, [0], True))
    assert _collect_reduce_dims(graph, iter_ndim=0, skip_keepdim=True) == set()


@helion.kernel(static_shapes=True, autotune_effort="none")
def _autodiff_semantic_operands(x: torch.Tensor, y: torch.Tensor, pruned: hl.constexpr):
    out = torch.empty_like(x)
    for rows in hl.tile(8, block_size=8):
        if pruned:
            out[rows] = torch.pow(1.0, x[rows]) + y[rows]
        else:
            out[rows] = torch.ops.aten.clamp.Tensor(x[rows], y[rows], None)
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_autodiff_refuses_pruned_required_tensor():
    with cpu_render_target():
        bound = cpu_bind(
            _autodiff_semantic_operands, (torch.empty(8), torch.empty(8), True)
        )
        ir = bound.host_function.device_ir
        root = next(info for info in ir.graphs if isinstance(info, RootGraphInfo))
        before = str(root.graph)
        power = next(
            n for n in root.graph.nodes if n.target is torch.ops.aten.pow.Scalar
        )
        assert power.args == (1.0, None)
        assert not power.meta["lowering"].input_names
        analyzer = GraphAnalyzer(
            copy.deepcopy(root.graph),
            all_graphs=ir.graphs,
            analysis_bound=bound,
            device=bound.env.device,
        )
        # This was already unsupported: the extractor emitted pow(1,None)
        # and failed only when the extracted module executed.
        with pytest.raises(
            helion.exc.AutodiffNotSupported,
            match="required Tensor argument exponent was pruned",
        ):
            analyzer.extract_computation_graph()
        assert str(root.graph) == before


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_autodiff_preserves_optional_tensor_none():
    with cpu_render_target():
        bound = cpu_bind(
            _autodiff_semantic_operands, (torch.empty(8), torch.empty(8), False)
        )
        ir = bound.host_function.device_ir
        root = next(info for info in ir.graphs if isinstance(info, RootGraphInfo))
        before = str(root.graph)
        # Helion canonicalizes optional-Tensor clamp to maximum. Restore its
        # equivalent legal ATen spelling on a copy at the extractor API.
        extraction_graph = copy.deepcopy(root.graph)
        clamp = next(
            n
            for n in extraction_graph.nodes
            if n.target
            in (
                torch.ops.aten.maximum.default,
                torch.ops.aten.clamp_min.Tensor,
                torch.ops.aten.clamp.Tensor,
            )
        )
        clamp.target = torch.ops.aten.clamp.Tensor
        clamp.args = (*clamp.args[:2], None)
        clamp.kwargs = {}
        analyzer = GraphAnalyzer(
            extraction_graph,
            all_graphs=ir.graphs,
            analysis_bound=bound,
            device=bound.env.device,
        )
        graph, mappings, _, _ = analyzer.extract_computation_graph()
        clamp = next(n for n in graph.nodes if n.target is torch.ops.aten.clamp.Tensor)
        assert clamp.args[2] is None
        values = {
            "x": torch.linspace(-2, 2, 8).requires_grad_(),
            "y": torch.zeros(8, requires_grad=True),
        }
        actual = torch.fx.GraphModule({}, graph)(
            *(values[m.tensor_name] for m in mappings)
        )[0]
        expected = torch.clamp(values["x"], min=values["y"])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual_grad = torch.autograd.grad(actual.sum(), tuple(values.values()))
        expected_grad = torch.autograd.grad(expected.sum(), tuple(values.values()))
        for a, b in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert str(root.graph) == before


@helion.kernel(static_shapes=True, autotune_effort="none")
def _scan_pruned_tensor(x: torch.Tensor):
    out = torch.empty((x.size(0),), dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0), block_size=8):
        total = hl.zeros([rows], dtype=x.dtype)
        for columns in hl.tile(x.size(1), block_size=4):
            total = total + torch.sum(torch.pow(1.0, x[rows, columns]), dim=1)
        out[rows] = total
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_scan_combine_refuses_pruned_required_tensor():
    with cpu_render_target():
        bound = cpu_bind(_scan_pruned_tensor, (torch.empty(8, 16),))
        ir = bound.host_function.device_ir
        power = next(
            node
            for info in ir.graphs
            for node in info.graph.nodes
            if node.target is torch.ops.aten.pow.Scalar
        )
        assert power.args == (1.0, None)
        analyzer = _fixed_block_analyzer(bound)
        with pytest.raises(
            helion.exc.AutodiffNotSupported,
            match="required Tensor argument exponent was pruned",
        ):
            analyzer.extract_computation_graph()


def _fixed_block_analyzer(bound: BoundKernel) -> GraphAnalyzer:
    ir = bound.host_function.device_ir
    root = next(info for info in ir.graphs if isinstance(info, RootGraphInfo))
    return GraphAnalyzer(
        root.graph,
        all_graphs=ir.graphs,
        analysis_bound=bound,
        device=bound.env.device,
        config_block_sizes={
            block.block_id: int(block.block_size_source.value)
            for block in bound.env.block_sizes
            if isinstance(block.block_size_source, FixedBlockSizeSource)
        },
    )


@helion.kernel(static_shapes=True, autotune_effort="none")
def _scan_without_carry(x: torch.Tensor):
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0), block_size=8):
        for columns in hl.tile(x.size(1), block_size=4):
            out[rows, columns] = torch.sin(x[rows, columns])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _scan_with_carry_and_full(x: torch.Tensor):
    out = torch.empty((x.size(0),), dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.size(0), block_size=8):
        total = hl.zeros([rows], dtype=x.dtype)
        for columns in hl.tile(x.size(1), block_size=4):
            scale = hl.full([rows, columns], 2.0, dtype=x.dtype)
            total = total + torch.sum(scale * x[rows, columns], dim=1)
        out[rows] = total
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
@pytest.mark.parametrize("kernel", [_scan_without_carry, _scan_with_carry_and_full])
def test_synthesized_scan_tensors_use_analyzer_device(kernel):
    with cpu_render_target():
        bound = cpu_bind(kernel, (torch.empty(8, 16),))
        analyzer = _fixed_block_analyzer(bound)
        graph, _, _, _ = analyzer.extract_computation_graph()
    graphs = [graph, *(combine.graph for combine in analyzer.scan_combines)]
    devices = [
        node.kwargs["device"]
        for g in graphs
        for node in g.nodes
        if node.op == "call_function" and "device" in node.kwargs
    ]
    devices += [spec.device for spec in analyzer.init_specs]
    assert analyzer.scan_combines
    assert devices
    assert all(device == bound.env.device for device in devices), devices


# Each case exercises a distinct axis mapping. Equal extents hide a wrong
# gradient read behind a valid address. The scan variants isolate input,
# output, combined and padded indexing in the separate scan converter.
@skipUnlessBackends(["triton"])
@skipIfRefEager("requires a compiled forward graph")
@pytest.mark.parametrize(
    "case",
    [
        "sum",
        "sum_square",
        "fixed_output",
        "fixed",
        "two_rows",
        "squeeze",
        "scan_input",
        "scan_output",
        "scan_both",
        "scan_tail",
    ],
)
def test_backward_subscript_dimensions(monkeypatch, case):
    monkeypatch.setattr(
        helion.runtime, "_triton_default_launcher", interpret_triton_kernel
    )

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def reduce_rows(x):
        out = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
        for m in hl.tile(x.size(0)):
            out[m, None] = x[m, :, None].sum(-2)
        return out

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def fixed_output(x):
        out = torch.zeros((4, x.size(0)), device=x.device, dtype=x.dtype)
        for n in hl.tile(x.size(0)):
            out[3, None, n] = x[None, n] * 2
        return out

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def product(x, w, case: hl.constexpr):
        out = torch.empty_like(x)
        for m, n in hl.tile(x.shape):
            if case == "two_rows":
                out[m, n] = x[m, n] * (w[3, None, n] + w[1, None, n])
            else:
                out[m, n] = x[m, n] * w[3, None, n]
        return out

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def squeeze(x):
        out = torch.empty_like(x)
        for m, n in hl.tile(x.shape):
            out[m, n] = x[None, m, n].squeeze(0).sin()
        return out

    @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4, 16]))
    def scan(x, w, case: hl.constexpr):
        out = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
        for m in hl.tile(x.size(0)):
            acc = hl.zeros([m], dtype=torch.float32)
            for k in hl.tile(x.size(1)):
                if case == "scan_output":
                    acc = acc + (x[m, k] * w[k]).sum(-1)
                elif case == "scan_tail":
                    acc = acc + (w[None, k] * x[m, k]).sum(-1)
                else:
                    acc = acc + (x[m, k] * w[None, k]).sum(-1)
            if case == "scan_input":
                out[m] = acc
            else:
                out[None, m] = acc[None, :]
        return out

    if case in ("sum", "sum_square"):
        forward, inputs = (
            reduce_rows,
            (torch.empty(8, 8 if case == "sum_square" else 12),),
        )
    elif case == "fixed_output":
        forward, inputs = fixed_output, (torch.empty(12),)
    elif case == "squeeze":
        forward, inputs = squeeze, (torch.empty(8, 12),)
    elif case in ("fixed", "two_rows"):
        forward, inputs = product, (torch.empty(4, 12), torch.empty(4, 12))
    else:
        length = 62 if case == "scan_tail" else 64
        forward, inputs = scan, (torch.empty(8, length), torch.empty(length))
    with cpu_render_target():
        for _ in range(2):
            refs = tuple(torch.randn_like(t, requires_grad=True) for t in inputs)
            if case in ("sum", "sum_square"):
                expected = refs[0].sum(-1)
            elif case == "fixed_output":
                expected = torch.zeros(4, 12)
                expected[3] = refs[0] * 2
            elif case == "squeeze":
                expected = refs[0].sin()
            elif case == "fixed":
                expected = refs[0] * refs[1][3]
            elif case == "two_rows":
                expected = refs[0] * (refs[1][3] + refs[1][1])
            else:
                expected = (refs[0] * refs[1]).sum(-1)
            g = torch.randn_like(expected)
            args = tuple(t.detach() for t in refs)
            if len(args) == 2:
                args = (*args, case)
            torch.testing.assert_close(forward(*args), expected)
            actual = helion.experimental.backward(forward, g, *args)
            if isinstance(actual, torch.Tensor):
                actual = (actual,)
            torch.testing.assert_close(actual, torch.autograd.grad(expected, refs, g))


def _check_root_tile_scalar_extrema(device: str) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def chunks(x, take_max: hl.constexpr):
        out = torch.empty_like(x)
        for t in hl.tile(8, block_size=4):
            if take_max:
                out[t] = x[t].max()
            else:
                out[t] = x[t].min()
        return out

    # Check a distinct winner per tile, finite ties and NaN ties.
    for maximum, reduce in ((True, torch.max), (False, torch.min)):
        for values in (
            [5.0, 1, 1, 1, 2, 0, 0, 0],
            [float("nan"), 1, float("nan"), 3, 1, 1, 2, 2],
        ):
            x = torch.tensor(values, device=device, requires_grad=True)
            expected = torch.cat([reduce(v).expand_as(v) for v in x.split(4)])
            y = chunks(x.detach(), maximum)
            torch.testing.assert_close(y, expected, equal_nan=True)
            g = torch.ones_like(x)
            actual = helion.experimental.backward(chunks, g, x.detach(), maximum)
            torch.testing.assert_close(actual, torch.autograd.grad(expected, x, g)[0])


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("requires a compiled forward graph")
class TestIndexedBackward:
    @pytest.fixture(autouse=True)
    def _interpret(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        monkeypatch.setattr(
            helion.runtime, "_triton_default_launcher", interpret_triton_kernel
        )
        with cpu_render_target():
            yield

    @staticmethod
    def _check(
        forward: helion.Kernel[object],
        expected: torch.Tensor,
        *inputs: object,
        tangent: torch.Tensor | None = None,
    ) -> None:
        refs = tuple(t for t in inputs if isinstance(t, torch.Tensor))
        args = tuple(t.detach() if isinstance(t, torch.Tensor) else t for t in inputs)
        torch.testing.assert_close(forward(*args), expected)
        g = torch.randn_like(expected) if tangent is None else tangent
        gradients = torch.autograd.grad(expected, refs, g)
        actual = helion.experimental.backward(forward, g, *args)
        torch.testing.assert_close(
            actual, gradients[0] if len(refs) == 1 else gradients
        )

    @pytest.mark.parametrize("width", [12, 4])
    def test_runtime_integer_coordinate(self, width: int) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def product(x, w, row: int):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape):
                out[m, n] = x[m, n] * w[row, n]
            return out

        # With equal shapes a spurious whole-matrix load looks valid. Vary
        # the coordinate on the same binding and revisit a cached backward.
        for row in (3, -2, 3):
            x, w = (torch.randn(4, width, requires_grad=True) for _ in range(2))
            self._check(product, x * w[row], x, w, row)

    @pytest.mark.parametrize("shape", [(2049,), (4, 12)])
    def test_fully_indexed_weight(self, shape: tuple[int, ...]) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def scale(x, w, row: int):
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * w[row]
            return out

        x = torch.ones(shape, requires_grad=True)
        w = torch.randn(4, requires_grad=True)
        self._check(scale, x * w[2], x, w, 2, tangent=torch.ones_like(x))

    def test_scalar_input_and_output(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def scale(x, row: int):
            out = torch.zeros_like(x)
            for _tile in hl.tile(1, block_size=1):
                out[row] = 2 * x[row]
            return out

        x = torch.randn(12, requires_grad=True)
        expected = torch.zeros_like(x)
        expected[2] = 2 * x[2]
        self._check(scale, expected, x, 2)

    def test_scalar_store_broadcast(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def fill(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = 2 * x[0]
            return out

        x = torch.randn(4, requires_grad=True)
        self._check(fill, (2 * x[0]).expand_as(x), x, tangent=torch.ones_like(x))

    def test_singleton_store_broadcast_reload(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def fill(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[0, None]
                out[t] = out[None, t].squeeze(0).sin()
            return out

        # The reload changes rank, so it needs the full stored vector.
        x = torch.randn(8, requires_grad=True)
        self._check(fill, x[0].sin().expand_as(x), x, tangent=torch.arange(1.0, 9.0))

    def test_reduction_store_broadcast(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def fill(x):
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[:, :].sum(0).sum(0)
            return out

        x = torch.ones(4, 8, requires_grad=True)
        self._check(fill, x.sum().expand_as(x), x, tangent=torch.ones_like(x))

    def test_grid_store_broadcast(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x):
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                out[i, :] = 2 * x[i, 0]
            return out

        x = torch.randn(4, 4, requires_grad=True)
        self._check(rows, (2 * x[:, 0, None]).expand_as(x), x)

    def test_row_store_broadcast(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape):
                out[m, n] = x[1, None, n].sin()
            return out

        x = torch.randn(4, 4, requires_grad=True)
        self._check(rows, x[1].sin().expand_as(x), x)

    def test_dynamic_mean_store_broadcast(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(x):
            out = torch.empty_like(x)
            for m in hl.tile(x.size(0)):
                out[m, :] = x[m, :].mean(1, keepdim=True)
            return out

        # The divisor and the tangent must both follow the new row width.
        for shape in ((4, 12), (6, 8)):
            x = torch.randn(shape, requires_grad=True)
            self._check(rows, x.mean(1, keepdim=True).expand_as(x), x)

    def test_dynamic_full_slice_store_broadcast(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(x):
            out = torch.empty_like(x)
            for m in hl.tile(x.size(0)):
                out[m, :] = x[m, :].sum(1, keepdim=True)
            return out

        # Warm the dynamic binding with a non-singleton slice. Keep the
        # stride fixed so the first backward can reuse it at width one.
        base = torch.ones(4, 16)
        torch.testing.assert_close(rows(base[:, :8]), torch.full((4, 8), 8.0))
        bound = rows.bind((base[:, :8],))
        for width in (1, 8, 5, 1):
            x = base[:, :width]
            assert rows.bind((x,)) is bound
            actual, source, _ = helion.experimental.backward(
                rows, torch.ones_like(x), x, return_code=True
            )
            torch.testing.assert_close(actual, torch.full_like(x, width))
            if width > 1:
                assert "torch.sum(grad_out_tile" in source
        assert len(bound._backward_compiled_cache) == 2

    def test_dynamic_full_slice_reduced(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(x):
            out = x.new_empty(x.size(0))
            for t in hl.tile(x.size(0)):
                out[t] = (x[t, :] ** 2).sum(-1)
            return out

        # At 4097 columns the backward's store needs more than one tile.
        # Reusing a singleton trace would load the entire row in each.
        base = torch.randn(4, 4100)
        rows(base[:, :8])
        bound = rows.bind((base[:, :8],))
        for width in (1, 8, 4097, 1):
            x = base[:, :width]
            assert rows.bind((x,)) is bound
            actual = helion.experimental.backward(rows, torch.ones(4), x)
            torch.testing.assert_close(actual, 2 * x)
        assert len(bound._backward_compiled_cache) == 2

    def test_dynamic_full_slice_singleton_axis(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rows(x):
            out = torch.empty_like(x)
            for m in hl.tile(x.size(0)):
                out[m, :, :] = x[m, :, :].sum(-1, keepdim=True)
            return out

        # Both full slices can be singletons. The sum in the backward
        # depends on which one, even when the total size stays the same.
        base = torch.randn(4, 8, 12)
        rows(base[:, :3, :5])
        bound = rows.bind((base[:, :3, :5],))
        for height, width in ((1, 5), (5, 1), (1, 7)):
            x = base[:, :height, :width].requires_grad_()
            assert rows.bind((x.detach(),)) is bound
            self._check(rows, x.sum(-1, keepdim=True).expand_as(x), x)
        assert len(bound._backward_compiled_cache) == 2

    def test_dynamic_full_slice_and_tile(self) -> None:
        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[2, 4]))
        def chunks(x):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape):
                whole = x[m, :].sum(1, keepdim=True)
                local = x[m, n].sum(1, keepdim=True)
                out[m, n] = (whole + local).expand(m, n)
            return out

        # The same host dimension is tiled on one load and read whole
        # on the other. The latter still needs the singleton distinction.
        base = torch.randn(4, 16)
        chunks(base[:, :8])
        bound = chunks.bind((base[:, :8],))
        for width in (1, 8, 5, 1):
            x = base[:, :width].requires_grad_()
            assert chunks.bind((x.detach(),)) is bound
            local = torch.cat(
                [v.sum(1, True).expand_as(v) for v in x.split(4, dim=1)], dim=1
            )
            self._check(chunks, x.sum(1, True) + local, x)
        assert len(bound._backward_compiled_cache) == 2

    def test_dynamic_singleton_tile_with_weight(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def scale(x, w):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t, :] = x[t, :] * w[:]
            return out

        # Tracing the first row as two rows would make both dimensions
        # look like the weight axis.
        w = torch.randn(2, requires_grad=True)
        base = torch.randn(7, 2)
        torch.testing.assert_close(scale(base, w.detach()), base * w)
        bound = scale.bind((base, w.detach()))
        for height in (1, 2, 5, 1):
            x = base[:height].requires_grad_()
            self._check(scale, x * w, x, w)
            assert scale.bind((x.detach(), w.detach())) is bound
            assert len(bound._backward_compiled_cache) == 1

    def test_scan_store_broadcast(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def chunks(x):
            out = torch.empty_like(x)
            for m in hl.tile(x.size(0), block_size=4):
                for n in hl.tile(x.size(1), block_size=4):
                    out[m, n] = x[m, n].sum(1, keepdim=True)
            return out

        x = torch.randn(4, 8, requires_grad=True)
        totals = x.view(4, 2, 4).sum(-1)
        self._check(chunks, totals.repeat_interleave(4, dim=1), x)

    def test_root_tile_store_broadcast(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def chunks(x):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape, block_size=[4, 4]):
                out[m, n] = x[m, n].sum(1, keepdim=True)
            return out

        x = torch.arange(32.0, requires_grad=True).reshape(4, 8)
        totals = x.view(4, 2, 4).sum(-1)
        # Only the left tile contributes to the loss.
        tangent = torch.zeros_like(x)
        tangent[:, :4] = 1
        self._check(chunks, totals.repeat_interleave(4, dim=1), x, tangent=tangent)

    def test_root_tile_scalar_reduction_store(self) -> None:
        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4]))
        def chunks(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t].sum()
                hl.store(out, [t], 0.0, extra_mask=x[t] < 3)
            return out

        # The first shape fits in one program. Reuse the dynamic backward
        # with several programs, a tail, and a different forward config.
        bound = chunks.bind((torch.empty(4),))
        for length, width in ((4, 4), (11, 4), (11, 2)):
            x = torch.arange(1.0, length + 1, requires_grad=True)
            if width == 2:
                bound.set_config(helion.Config(block_sizes=[width]))
            expected = torch.cat([v.sum().expand_as(v) for v in x.split(width)])
            self._check(
                chunks, torch.where(x < 3, 0.0, expected), x, tangent=x.detach()
            )
            assert chunks.bind((x.detach(),)) is bound
            assert len(bound._backward_compiled_cache) == (2 if width == 2 else 1)

    def test_root_tile_scalar_reduction_singleton_first(self) -> None:
        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4]))
        def chunks(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t].sum()
            return out

        # A singleton still represents a tile. On reuse, only the first
        # program should see the four nonzero tangent components.
        x = torch.ones(1)
        torch.testing.assert_close(chunks(x), x)
        bound = chunks.bind((x,))
        torch.testing.assert_close(helion.experimental.backward(chunks, x, x), x)
        x = torch.ones(8)
        tangent = torch.tensor([1.0] * 4 + [0.0] * 4)
        torch.testing.assert_close(chunks(x), torch.full_like(x, 4))
        actual, source, _ = helion.experimental.backward(
            chunks, tangent, x, return_code=True
        )
        assert chunks.bind((x,)) is bound
        assert len(bound._backward_compiled_cache) == 1
        torch.testing.assert_close(actual, 4 * tangent)
        assert "hl.tile(_dim_0, block_size=4)" in source

    def test_root_tile_keepdim_singleton_first(self) -> None:
        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4]))
        def chunks(x, weight):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = (x[t] * weight[:]).sum(0, keepdim=True)
            return out

        # With one element the store looks like an identity. On reuse its
        # backward must sum the tangents per tile. The shared weight stays
        # a singleton and receives contributions from every tile.
        weight = torch.tensor([1.5], requires_grad=True)
        bound = chunks.bind((torch.empty(1), weight.detach()))
        for length in (1, 7, 1):
            x = torch.arange(1.0, length + 1, requires_grad=True)
            values = x * weight
            expected = torch.cat([v.sum(0, True).expand_as(v) for v in values.split(4)])
            self._check(chunks, expected, x, weight)
            assert chunks.bind((x.detach(), weight.detach())) is bound
            assert len(bound._backward_compiled_cache) == 1

    def test_root_tile_singleton_first_reload(self) -> None:
        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4]))
        def chunks(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t].sum()
                out[t] = out[t, None].squeeze(1).square()
            return out

        bound = chunks.bind((torch.empty(1),))
        for length in (1, 7):
            x = torch.arange(1.0, length + 1, requires_grad=True)
            expected = torch.cat([v.sum().square().expand_as(v) for v in x.split(4)])
            self._check(chunks, expected, x)
            assert chunks.bind((x.detach(),)) is bound
            assert len(bound._backward_compiled_cache) == 1

    def test_root_tile_singleton_first_extra_axis(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _interpret_libdevice(monkeypatch)

        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[2, 4]))
        def chunks(x):
            out = torch.empty((3, x.size(0)), dtype=x.dtype, device=x.device)
            for m, n in hl.tile(out.shape):
                out[m, n] = x[n].max()
            return out

        # The output adds a broadcast axis. A zero tie on the tail must
        # count only live lanes even after reusing a singleton trace.
        bound = chunks.bind((torch.empty(1),))
        for values in ([1.0], [5.0, 1, 1, 1, -2, 0, 0]):
            x = torch.tensor(values, requires_grad=True)
            local = torch.cat([v.max().expand_as(v) for v in x.split(4)])
            self._check(chunks, local.expand(3, -1), x, tangent=torch.ones(3, len(x)))
            assert chunks.bind((x.detach(),)) is bound
            assert len(bound._backward_compiled_cache) == 1

    def test_root_tile_singleton_first_pointwise(self) -> None:
        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[128]))
        def chunks(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = x[t].square()
            return out

        # A full slice from the singleton trace would be larger than
        # the backward's store tile on the second call.
        bound = chunks.bind((torch.empty(1),))
        for length in (1, 4097):
            x = torch.arange(1.0, length + 1, requires_grad=True)
            self._check(chunks, x.square(), x)
            assert chunks.bind((x.detach(),)) is bound
            assert len(bound._backward_compiled_cache) == 1

    def test_root_tile_and_whole_slice_store(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def chunks(x):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape, block_size=[2, 4]):
                whole = x[m, :].sum(1, keepdim=True)
                local = x[m, n].sum(1, keepdim=True)
                out[m, n] = (whole + local).expand(m, n)
            return out

        # The two views cover the same host cells, but a tangent for one
        # tile contributes to the whole row only through the full slice.
        x = torch.arange(1.0, 33).reshape(4, 8).requires_grad_()
        local = x.view(4, 2, 4).sum(-1).repeat_interleave(4, dim=1)
        self._check(chunks, x.sum(1, True) + local, x, tangent=x.detach())

    def test_root_tile_broadcast_extra_axis(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def chunks(x):
            out = torch.empty((4, x.size(0)), dtype=x.dtype, device=x.device)
            for m, n in hl.tile(out.shape, block_size=[2, 4]):
                out[m, n] = x[n].sum()
            return out

        x = torch.arange(1.0, 9, requires_grad=True)
        local = x.view(2, 4).sum(-1).repeat_interleave(4)
        self._check(
            chunks, local.expand(4, -1), x, tangent=torch.arange(32.0).view(4, 8)
        )

    def test_root_tile_mean_store_with_shared_weights(self) -> None:
        @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[4, 2]))
        def chunks(x, w, scale):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape):
                avg = (x[m, n] * w[m, None]).mean(0, keepdim=True)
                out[m, n] = avg.square() * scale[0]
            return out

        # The weight and scale gradients both combine column tiles. Only
        # the scale combines row tiles. The last mean has a shorter divisor.
        x = torch.arange(1.0, 43).reshape(7, 6).requires_grad_()
        w = torch.arange(1.0, 8, requires_grad=True)
        scale = torch.tensor([0.5], requires_grad=True)
        values = x * w[:, None]
        means = torch.cat([v.mean(0).expand_as(v) for v in values.split(4)])
        self._check(chunks, means.square() * scale[0], x, w, scale, tangent=x.detach())

    def test_root_tile_reduction_counts_broadcast_bias(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def chunks(x, bias):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape, block_size=[2, 4]):
                out[m, n] = (x[m, n] + bias[m, None]).sum(-1, keepdim=True)
            return out

        # The bias gradient counts the four lanes in the first tile and
        # only the two live lanes in the tail.
        x = torch.arange(1.0, 25).reshape(4, 6).requires_grad_()
        bias = torch.arange(4.0, requires_grad=True)
        values = x + bias[:, None]
        expected = torch.cat(
            [v.sum(1, True).expand_as(v) for v in values.split(4, 1)], dim=1
        )
        self._check(chunks, expected, x, bias, tangent=x.detach())

    def test_root_tile_reduction_with_full_scan(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def chunks(x):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape, block_size=[64, 4]):
                v = x[m, n]
                out[m, n] = torch.cumsum(v, 0) * v.sum(-1, keepdim=True)
            return out

        # The reduction restarts every four columns. The scan still
        # spans all rows in both recomputation and the reverse pass.
        x = torch.arange(512.0).remainder(7).reshape(64, 8).requires_grad_()
        local = x.view(64, 2, 4).sum(-1).repeat_interleave(4, dim=1)
        self._check(chunks, x.cumsum(0) * local, x, tangent=x.detach())

    def test_root_tile_scalar_extrema(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The no-dim extremum backward counts NaNs among tied extrema.
        _interpret_libdevice(monkeypatch)
        _check_root_tile_scalar_extrema("cpu")

    def test_root_tile_extrema_broadcast(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def chunks(x):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape, block_size=[2, 4]):
                v = x[m, n]
                out[m, n] = (v.amax(-1) - v.amin(-1))[:, None]
            return out

        # Both the extremum and the count of tied values must be local,
        # including on the tail where masked zeros would change the result.
        x = torch.tensor(
            [[3.0, 1, 3, 1, -2, -2, -4], [4, 1, 2, 3, 4, 2, 2]], requires_grad=True
        )
        expected = torch.cat(
            [(v.amax(1, True) - v.amin(1, True)).expand_as(v) for v in x.split(4, 1)],
            dim=1,
        )
        self._check(chunks, expected, x, tangent=torch.arange(1.0, 15).reshape_as(x))

    def test_root_tile_two_reduction_axes(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def chunks(x):
            out = torch.empty_like(x)
            rows = torch.empty_like(x)
            cols = torch.empty_like(x)
            for m, n in hl.tile(x.shape, block_size=[2, 4]):
                v = x[m, n]
                out[m, n] = v.mean((0, 1), keepdim=True)
                rows[m, n] = v.sum(1)[:, None]
                cols[m, n] = v.sum(0)[None, :]
            return cols, rows, out

        x = torch.arange(1.0, 36).reshape(5, 7).requires_grad_()
        means = torch.cat(
            [
                torch.cat([v.mean().expand_as(v) for v in rows.split(4, 1)], dim=1)
                for rows in x.split(2)
            ]
        )
        # Opposite rank drops share one loop, with tails on both axes.
        cols = torch.cat([v.sum(0).expand_as(v) for v in x.split(2)])
        rows = torch.cat([v.sum(1, True).expand_as(v) for v in x.split(4, 1)], dim=1)
        expected = cols, rows, means
        torch.testing.assert_close(chunks(x.detach()), expected)
        g = x.detach()
        tangents = (g, g.flip(0), g.flip(1))
        (dx,) = torch.autograd.grad(expected, x, tangents)
        torch.testing.assert_close(
            helion.experimental.backward(chunks, tangents, g), dx
        )

    def test_configured_block_size_coordinate(self) -> None:
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2, 4]))
        def product(x, w):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape):
                out[m, n] = x[m, n] * w[m.block_size, n]
            return out

        # The configured width selects just row 2, even though the inputs
        # have the same shape and a whole-tensor multiply would also bind.
        x, w = (torch.randn(4, 12, requires_grad=True) for _ in range(2))
        self._check(product, x * w[2], x, w)
        product.bind((x.detach(), w.detach())).set_config(
            helion.Config(block_sizes=[1, 4])
        )
        self._check(product, x * w[1], x, w)

    def test_configured_block_size_store(self) -> None:
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
        def rows(x):
            out = torch.zeros((5, x.size(0)), dtype=x.dtype, device=x.device)
            for n in hl.tile(x.size(0)):
                out[0, n] = 2 * x[n]
                out[n.block_size, n] = 3 * x[n]
            return out

        x = torch.randn(12, requires_grad=True)
        expected = torch.zeros(5, 12)
        expected[0] = 2 * x
        expected[4] = 3 * x
        self._check(rows, expected, x)

    def test_unresolved_coordinate(self) -> None:
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2, 4]))
        def product(x, w):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape):
                out[m, n] = x[m, n] * w[m.begin, n]
            return out

        # The first element of a two-row tile is shared by both rows.
        x, w = (torch.randn(4, 12) for _ in range(2))
        torch.testing.assert_close(product(x, w), x * w[::2].repeat_interleave(2, 0))
        with pytest.raises(
            helion.exc.AutodiffNotSupported, match="unresolved integer coordinate"
        ):
            helion.experimental.backward(product, torch.ones_like(x), x, w)

    def test_dynamic_host_coordinate(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def product(x, w, row: int):
            out = torch.empty_like(x)
            for m, n in hl.tile(x.shape):
                out[m, n] = x[m, n] * w[w.size(0) - 1 - row, n]
            return out

        for rows in (4, 6):
            x, w = (torch.randn(rows, 12, requires_grad=True) for _ in range(2))
            self._check(product, x * w[-2], x, w, 1)

    def test_grid_row_sum(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x):
            out = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
            for i in hl.grid(x.size(0)):
                out[i] = x[i, :].sum(0)
            return out

        # A column sum has the same shape but broadcasts the tangent
        # along the wrong axis.
        x = torch.arange(16.0).reshape(4, 4).requires_grad_()
        self._check(rows, x.sum(1), x, tangent=torch.arange(1.0, 5.0))

    def test_grid_column_sum(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def columns(x):
            out = torch.empty(x.size(1), device=x.device, dtype=x.dtype)
            for i in hl.grid(x.size(1)):
                out[i] = x[:, i].sin().sum(-1)
            return out

        x = torch.randn(4, 4, requires_grad=True)
        self._check(columns, x.sin().sum(0), x, tangent=torch.arange(1.0, 5.0))

    def test_grid_middle_reduction(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x):
            out = torch.empty((x.size(0), x.size(2)), device=x.device, dtype=x.dtype)
            for i, j in hl.grid((x.size(0), x.size(2))):
                out[i, j] = x[i, :, j].sum()
            return out

        x = torch.randn(4, 4, 4, requires_grad=True)
        self._check(rows, x.sum(1), x, tangent=torch.arange(16.0).reshape(4, 4))

    @pytest.mark.parametrize("keepdim", [False, True])
    def test_dynamic_grid_mean(self, keepdim: bool) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def center(x, keep: hl.constexpr):
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                v = x[i, :]
                out[i, :] = v - v.mean(0, keepdim=keep)
            return out

        # AOT specializes the divisor to the width of the current row.
        # Without keepdim, the row scalar has to broadcast back along
        # the reduced axis, even when the dimensions are equal.
        for width in (8, 12, 8):
            x = torch.randn(8, width, requires_grad=True)
            self._check(center, x - x.mean(1, keepdim=True), x, keepdim)

    def test_unit_tile_and_grid_operand(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def product(x, w):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0), block_size=1):
                out[t, :] = x[t, :] * w[t.begin, :]
            return out

        x, w = (torch.randn(4, 8, requires_grad=True) for _ in range(2))
        self._check(product, x * w, x, w)

    def test_grid_incompatible_operands(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def crossed(x):
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                out[i, :] = x[i, :] - x[:, i]
            return out

        x = torch.randn(4, 4)
        torch.testing.assert_close(crossed(x), x - x.T)
        with pytest.raises(
            helion.exc.AutodiffNotSupported, match="incompatible grid axes"
        ):
            helion.experimental.backward(crossed, torch.randn_like(x), x)

    def test_grid_unit_tile_scan(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x):
            out = torch.zeros_like(x)
            for t in hl.tile(1, 5, block_size=1):
                row = x[t.begin, None, :].squeeze(0)
                out[t.begin, :] = torch.cumsum(row, 0)
            return out

        x = torch.randn(6, 8, requires_grad=True)
        expected = torch.zeros_like(x)
        expected[1:5] = x[1:5].cumsum(1)
        self._check(rows, expected, x)

    @pytest.mark.parametrize("leading", [True, False])
    def test_grid_singleton_store(self, leading: bool) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x, first: hl.constexpr):
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                row = x[i, :]
                if first:
                    out[None, i, :] = row[None, :].sin()
                else:
                    out[i, None, :] = row.unsqueeze(0).sin()
            return out

        x = torch.randn(4, 8, requires_grad=True)
        self._check(rows, x.sin(), x, leading)

    @pytest.mark.parametrize("grid", [True, False])
    def test_repeated_loop_index(self, grid: bool) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def diagonal(x):
            out = torch.zeros_like(x)
            for i in hl.grid(x.size(0)):
                out[i, i] = 2 * x[i, i]
            return out

        @helion.kernel(static_shapes=True, autotune_effort="none")
        def blocks(x):
            out = torch.zeros_like(x)
            for t in hl.tile(x.size(0), block_size=2):
                out[t, t] = 2 * x[t, t]
            return out

        x = torch.randn(4, 4)
        forward = diagonal if grid else blocks
        index = torch.arange(4) // (1 if grid else 2)
        torch.testing.assert_close(forward(x), 2 * x * (index[:, None] == index))
        with pytest.raises(helion.exc.AutodiffNotSupported, match="repeated loop"):
            helion.experimental.backward(forward, torch.ones_like(x), x)

    def test_grid_coordinate_permutation(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def transpose(x):
            out = torch.empty_like(x)
            for i, j in hl.grid(x.shape):
                out[i, j] = 2 * x[j, i]
            return out

        x = torch.randn(4, 4)
        torch.testing.assert_close(transpose(x), 2 * x.T)
        with pytest.raises(
            helion.exc.AutodiffNotSupported, match="subscript permutation"
        ):
            helion.experimental.backward(transpose, torch.randn_like(x), x)

    @pytest.mark.parametrize("loop", ["grid", "unit", "tile"])
    def test_dynamic_pointwise_coordinate_cache(self, loop: str) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def grid_pointwise(x):
            out = torch.empty_like(x)
            for i, j in hl.grid(x.shape):
                out[i, j] = x[i, j] * 2
            return out

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def unit_pointwise(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0), block_size=1):
                out[t.begin] = x[t.begin] * 2
            return out

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def tile_pointwise(x):
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * 2
            return out

        pointwise = {
            "grid": grid_pointwise,
            "unit": unit_pointwise,
            "tile": tile_pointwise,
        }[loop]
        # A dynamic binding may already exist at a third shape before
        # the first backward traces the computation.
        warmup = torch.randn((16,) if loop == "unit" else (8, 8))
        torch.testing.assert_close(pointwise(warmup), 2 * warmup)
        bound = pointwise.bind((warmup,))
        # Equal numel must not cause a reshape to the cached dimensions.
        for shape in ((12,), (20,)) if loop == "unit" else ((4, 12), (6, 8)):
            x = torch.randn(shape, requires_grad=True)
            self._check(pointwise, 2 * x, x)
            assert pointwise.bind((x.detach(),)) is bound
            assert len(bound._backward_compiled_cache) == 1
            scalar = torch.tensor(3.0)
            torch.testing.assert_close(
                helion.experimental.backward(pointwise, scalar, x.detach()),
                torch.full_like(x, 6.0),
            )

    def test_dynamic_grid_with_derived_extent(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def flatten(x):
            flat = x.view(-1)
            out = torch.empty_like(flat)
            for i in hl.grid(flat.size(0)):
                out[i] = 2 * flat[i]
            return out

        for rows in (4, 6):
            x = torch.randn(rows, 8)
            torch.testing.assert_close(flatten(x), 2 * x.flatten())
            torch.testing.assert_close(
                helion.experimental.backward(flatten, torch.tensor(3.0), x),
                torch.full_like(x, 6.0),
            )

    def test_dynamic_tile_with_derived_extent(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def flatten(x):
            flat = x.view(-1)
            out = torch.empty_like(flat)
            for t in hl.tile(flat.size(0)):
                out[t] = 2 * flat[t]
            return out.view(x.shape)

        # The tangent must be flattened to the current product of both sizes.
        for rows in (4, 6):
            x = torch.randn(rows, 8, requires_grad=True)
            self._check(flatten, 2 * x, x)

    def test_two_stores_one_output(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x):
            out = torch.empty((2, x.size(0)), dtype=x.dtype, device=x.device)
            for n in hl.tile(x.size(0)):
                out[0, n] = 2 * x[n]
                out[1, n] = 3 * x[n]
            return out

        x = torch.randn(12, requires_grad=True)
        for g in (torch.ones(2, 12), torch.randn(2, 12)):
            self._check(rows, torch.stack((2 * x, 3 * x)), x, tangent=g)

    def test_store_order_and_omitted_tangent(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def pair(x, row: int):
            out = torch.empty((2, x.size(0)), dtype=x.dtype, device=x.device)
            aux = torch.empty_like(x)
            for n in hl.tile(x.size(0)):
                out[0, n] = x[n]
                out[1, n] = 2 * x[n]
                aux[n] = out[0, n] * 4
                out[row, n] = 3 * x[n]
            return aux, out

        # The direct copy needs its own tangent. The last write replaces
        # row 1, and the intermediate read must still see row 0.
        x = torch.randn(12, requires_grad=True)
        args = x.detach(), -1
        expected = 4 * x, torch.stack((x, 3 * x))
        torch.testing.assert_close(pair(*args), expected)
        for include_out in (True, False):
            g, h = (torch.randn_like(t) for t in expected)
            tangents = (g, h) if include_out else g
            (dx,) = torch.autograd.grad(
                expected,
                x,
                (g, h if include_out else torch.zeros_like(h)),
                retain_graph=True,
            )
            torch.testing.assert_close(
                helion.experimental.backward(pair, tangents, *args), dx
            )

    def test_partial_tile_overwrite(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.empty_like(x)
            for t in hl.tile(4, block_size=4):
                out[:] = 2 * x[:]
                out[t] = 0.0
            return out

        x = torch.arange(1.0, 9.0, requires_grad=True)
        expected = 2 * x
        expected[:4] = 0
        self._check(replace, expected, x, tangent=torch.ones_like(x))

    def test_differentiable_partial_tile_overwrite(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.empty_like(x)
            for t in hl.tile(4, block_size=4):
                head = x[t].sin()
                out[:] = 2 * x[:]
                out[t] = 3 * head
            return out

        # The two live primals and their tangents have different lengths.
        x = torch.randn(8, requires_grad=True)
        expected = 2 * x
        expected[:4] = 3 * x[:4].sin()
        self._check(replace, expected, x, tangent=torch.arange(1.0, 9.0))

    def test_partial_tile_overwrites_reduction(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x, y):
            out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
            for t in hl.tile(4, block_size=4):
                out[:] = x[:, :].sum(1)
                out[t] = 3 * y[t]
            return out

        # The short tangent has the size of the reduced axis. It still
        # belongs to the first four rows.
        x = torch.randn(8, 4, requires_grad=True)
        y = torch.randn(4, requires_grad=True)
        expected = torch.cat((3 * y, x[4:].sum(1)))
        self._check(replace, expected, x, y, tangent=torch.arange(1.0, 9.0))

    def test_data_dependent_tile_bounds(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def prefix(x, limits):
            out = torch.zeros_like(x)
            for i in hl.grid(x.size(0)):
                for n in hl.tile(limits[i], block_size=4):
                    out[i, n] = 2 * x[i, n]
            return out

        x = torch.randn(4, 8)
        limits = torch.tensor([1, 3, 4, 8], dtype=torch.int32)
        expected = torch.where(torch.arange(8) < limits[:, None], 2 * x, 0.0)
        torch.testing.assert_close(prefix(x, limits), expected)
        with pytest.raises(
            helion.exc.AutodiffNotSupported, match="unknown loop bounds"
        ):
            helion.experimental.backward(prefix, torch.ones_like(x), x, limits)

    def test_dynamic_partial_tile(self) -> None:
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def interior(x, first: int):
            out = torch.zeros_like(x)
            for t in hl.tile(first, x.size(0) - 1, block_size=4):
                out[t] = x[t.index].sin()
            return out

        # Change both endpoints, then revisit the first backward.
        for size, first in ((12, 2), (16, 2), (16, 3), (12, 2)):
            x = torch.randn(size, requires_grad=True)
            expected = torch.zeros_like(x)
            expected[first:-1] = x[first:-1].sin()
            self._check(interior, expected, x, first)

    def test_partial_tile_scan(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x):
            out = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
            for m in hl.tile(1, 5, block_size=2):
                acc = hl.zeros([m], dtype=x.dtype)
                for n in hl.tile(2, 9, block_size=4):
                    acc = acc + x[m, n].sum(1)
                out[m] = acc
            return out

        x = torch.randn(6, 12, requires_grad=True)
        expected = torch.zeros(6)
        expected[1:5] = x[1:5, 2:9].sum(1)
        self._check(rows, expected, x)

    def test_literal_overwrite(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.empty_like(x)
            for n in hl.tile(x.size(0)):
                out[n] = 2 * x[n]
                out[n] = 3.0
            return out

        x = torch.randn(12, requires_grad=True)
        self._check(replace, x * 0 + 3.0, x)

    def test_masked_literal_overwrite(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t] = 2 * x[t]
                hl.store(out, [t], 0.0, extra_mask=x[t] > 0)
            return out

        for sign in (1, -1):
            x = (sign * torch.arange(-6.0, 6.0)).requires_grad_()
            self._check(replace, torch.where(x > 0, 0.0, 2 * x), x)

    def test_masked_store_reload(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x, y):
            temp = torch.empty_like(x)
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                temp[t] = 2 * x[t]
                hl.store(temp, [t], y[t], extra_mask=x[t] > 0)
                out[t] = temp[t].sin()
            return out

        x = torch.arange(-6.0, 6.0, requires_grad=True)
        y = torch.randn_like(x, requires_grad=True)
        self._check(replace, torch.where(x > 0, y, 2 * x).sin(), x, y)

    def test_masked_partial_overwrite(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(1)):
                out[:, t] = 2 * x[:, t]
                hl.store(out, [1, t], 0.0, extra_mask=x[1, t] > 0)
            return out

        x = torch.arange(-12.0, 12.0).reshape(3, 8)
        expected = 2 * x
        expected[1].masked_fill_(x[1] > 0, 0.0)
        torch.testing.assert_close(replace(x), expected)
        with pytest.raises(
            helion.exc.AutodiffNotSupported,
            match="masked overwrite through a different view",
        ):
            helion.experimental.backward(replace, torch.ones_like(x), x)

    def test_masked_first_store(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def select(x):
            out = torch.zeros_like(x)
            for t in hl.tile(x.size(0)):
                hl.store(out, [t], 2 * x[t], extra_mask=x[t] > 0)
            return out

        x = torch.arange(-6.0, 6.0, requires_grad=True)
        self._check(select, torch.where(x > 0, 2 * x, 0.0), x)

    def test_masked_overwrite_after_load(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x, keep):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                y = hl.load(x, [t], extra_mask=keep[t])
                out[t] = 2 * y
                hl.store(out, [t], 0.0, extra_mask=y > 0)
            return out

        x = torch.arange(-6.0, 6.0)
        keep = x % 2 == 0
        expected = torch.where(keep & (x <= 0), 2 * x, 0.0)
        torch.testing.assert_close(replace(x, keep), expected)
        g = torch.randn_like(x)
        actual = helion.experimental.backward(replace, g, x, keep)
        torch.testing.assert_close(
            actual, (torch.where(keep & (x <= 0), 2 * g, 0.0), torch.zeros_like(keep))
        )

    def test_masked_scan_store(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.empty_like(x)
            for m in hl.tile(x.size(0), block_size=4):
                for n in hl.tile(x.size(1), block_size=4):
                    out[m, n] = 2 * x[m, n]
                    hl.store(out, [m, n], 0.0, extra_mask=x[m, n] > 0)
            return out

        x = torch.arange(-28.0, 28.0).reshape(4, 14).requires_grad_()
        self._check(replace, torch.where(x > 0, 0.0, 2 * x), x)

    def test_stepped_literal_overwrite(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t, :] = 2 * x[t, :]
                out[t, ::2] = 0.0
            return out

        x = torch.randn(4, 12, requires_grad=True)
        expected = 2 * x
        expected[:, ::2] = 0.0
        self._check(replace, expected, x)

    def test_disjoint_stepped_stores_and_reload(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def interleave(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t, ::2] = 2 * x[t, ::2]
                out[t, 1::2] = 3 * x[t, 1::2]
                out[t, ::2] = out[t, ::2].sin()
            return out

        x = torch.randn(4, 12, requires_grad=True)
        expected = 3 * x
        expected[:, ::2] = (2 * x[:, ::2]).sin()
        self._check(interleave, expected, x)

    def test_intersecting_stepped_stores(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.zeros_like(x)
            for t in hl.tile(x.size(0)):
                out[t, ::2] = 2 * x[t, ::2]
                out[t, 1::3] = 0.0
            return out

        x = torch.randn(4, 12, requires_grad=True)
        expected = torch.zeros_like(x)
        expected[:, ::2] = 2 * x[:, ::2]
        expected[:, 1::3] = 0.0
        self._check(replace, expected, x)

    def test_unresolved_slice_does_not_overwrite_tensor(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def clear_diagonal(x):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0), block_size=1):
                out[t, :] = 2 * x[t, :]
                out[t, t.begin : t.begin + 1] = 0.0
            return out

        x = torch.randn(8, 8)
        torch.testing.assert_close(clear_diagonal(x), (2 * x).fill_diagonal_(0))
        with pytest.raises(
            helion.exc.AutodiffNotSupported, match="unresolved integer coordinate"
        ):
            helion.experimental.backward(clear_diagonal, torch.ones_like(x), x)

    def test_runtime_slice_overwrite(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def clear(x, first: int):
            out = torch.empty_like(x)
            for t in hl.tile(x.size(0)):
                out[t, :] = 2 * x[t, :]
                out[t, first : first + 4] = 0.0
            return out

        for first in (1, 3):
            x = torch.randn(4, 12, requires_grad=True)
            expected = 2 * x
            expected[:, first : first + 4] = 0
            self._check(clear, expected, x, first)

    def test_partial_overwrite(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x):
            out = torch.empty_like(x)
            for n in hl.tile(x.size(1)):
                out[:, n] = 2 * x[:, n]
                out[1, n] = 3 * x[1, n]
            return out

        x = torch.randn(8, 8, requires_grad=True)
        expected = 2 * x
        expected[1] = 3 * x[1]
        g = torch.randn_like(x)
        original = g.clone()
        self._check(replace, expected, x, tangent=g)
        torch.testing.assert_close(g, original)

    @pytest.mark.parametrize("start", [1, 2])
    def test_sliced_stores(self, start: int) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def replace(x, first: hl.constexpr):
            out = torch.empty_like(x)
            for n in hl.tile(x.size(1)):
                out[:2, n] = 2 * x[:2, n]
                out[first:, n] = 3 * x[first:, n]
            return out

        # Overlapping equal-length slices, then unequal disjoint slices.
        x = torch.randn(3 if start == 1 else 5, 12, requires_grad=True)
        expected = 2 * x
        expected[start:] = 3 * x[start:]
        self._check(replace, expected, x, start)

    def test_reduced_and_indexed_stores(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def rows(x):
            out = torch.empty((2, x.size(0)), dtype=x.dtype, device=x.device)
            for m in hl.tile(x.size(0)):
                out[0, m] = x[m, :].sum(-1)
                out[1, m] = 3 * x[m, 1]
            return out

        # The second store must not erase the first one's reduction axis.
        x = torch.randn(8, 8, requires_grad=True)
        self._check(rows, torch.stack((x.sum(-1), 3 * x[:, 1])), x)

    def test_scan_output_tail(self) -> None:
        x = torch.randn(8, 14, requires_grad=True)
        self._check(_scan_without_carry, x.sin(), x)

    def test_dynamic_scan_tail(self) -> None:
        scan = helion.kernel(
            _scan_without_carry.fn, static_shapes=False, autotune_effort="none"
        )
        # Same number of steps, different amounts of padding.
        for width in (14, 16, 15):
            x = torch.randn(8, width, requires_grad=True)
            self._check(scan, x.sin(), x)

    def test_indexed_scan_stores(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def scan(x, w, row: int):
            out = torch.empty((3, *x.shape), dtype=x.dtype, device=x.device)
            for m in hl.tile(x.size(0), block_size=4):
                for n in hl.tile(x.size(1), block_size=4):
                    tile = x[m, n]
                    value = tile * w[row + 1, None, n]
                    out[row, m, n] = value
                    out[0, m, n] = out[-2, m, n].sin()
                    out[2, m, n] = tile
            return out

        x = torch.randn(8, 14, requires_grad=True)
        w = torch.randn(4, 14, requires_grad=True)
        value = x * w[2]
        self._check(scan, torch.stack((value.sin(), value, x)), x, w, 1)
