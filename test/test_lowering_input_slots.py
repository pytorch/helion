from __future__ import annotations

import ast
import contextlib
import re

import pytest
import sympy
import torch
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.common import get_backend_features
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FixedLayout
from torch._inductor.ir import Pointwise
from torch._inductor.lowering import lowerings
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

import helion
from helion import exc
from helion._compiler.inductor_lowering import FakeGraphLowering
from helion._compiler.inductor_lowering import InductorLowering
from helion._compiler.inductor_lowering import PointwiseLowering
from helion._compiler.inductor_lowering import lowering_input_nodes
from helion._compiler.inductor_lowering import opmath_scalar_dtype
from helion._compiler.inductor_lowering import prepare_graph_lowerings
from helion._compiler.inductor_lowering import strip_unused_inputs
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.inductor_cpu import require_cuda_build
from helion.autotuner._metadata.ir_features import _has_networkx_node_link
from helion.autotuner._metadata.ir_features import _lowering_features
from helion.autotuner._metadata.ir_features import extract_ir_graph
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render,
    skipUnlessBackends(["triton", "cute"]),
]


@pytest.mark.skipif(not _has_networkx_node_link(), reason="networkx>=3.4 required")
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_rolled_placeholder_metadata_is_not_a_lowered_call():
    bound = cpu_bind(import_example("softmax").softmax, (torch.empty(128, 128),))
    ir = bound.host_function.device_ir
    before = ir.semantic_debug_str()
    placeholders = [
        node
        for info in ir.graphs
        for node in info.graph.nodes
        if node.op == "placeholder"
        and isinstance(node.meta.get("lowering"), InductorLowering)
    ]
    assert placeholders
    for node in placeholders:
        assert not node.all_input_nodes
        assert node.meta["lowering"].input_slots
        assert node.meta["lowering"].input_nodes(node) == []
        assert node.meta["lowering"].input_fake_tensors(node) == []
    # Dataset extraction is valid outside CompileEnvironment/HostFunction.
    graph = extract_ir_graph(ir)
    assert graph["graph"]["rolled_reductions"]
    assert any(
        node["op_kind"] == "call_function"
        and node["lowering_class"] == "ReductionLowering"
        and node["input_shapes"]
        for node in graph["nodes"]
    )
    assert ir.semantic_debug_str() == before


class _CpuPointwise:
    """Execute the actual Inductor comparison recipe on IEEE-class CPU values."""

    def __init__(self, values):
        self.values = values

    def load(self, name, index):
        return self.values

    @staticmethod
    def ne(left, right):
        return left != right

    @staticmethod
    def isnan(value):
        return torch.isnan(value)

    @staticmethod
    def to_dtype(value, dtype, src_dtype=None, use_compute_types=True):
        return value.to(dtype)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _self_compare(x: torch.Tensor, reduce: hl.constexpr, isnan: hl.constexpr):
    out = torch.empty((x.size(0),), dtype=torch.bool, device=x.device)
    for rows in hl.tile(x.size(0)):
        if reduce:
            value = torch.amax(x[rows, :], dim=1)
        else:
            value = x[rows, 0]
        if isnan:
            result = torch.isnan(value)
        else:
            result = value != value
        out[rows] = result
    return out


@pytest.mark.parametrize("reduce", [False, True])
@pytest.mark.parametrize("isnan", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_bound_self_comparison_operands(reduce, isnan):
    cuda_initialized = torch.cuda.is_initialized()
    bound = cpu_bind(_self_compare, (torch.empty(31, 8), reduce, isnan))
    ir = bound.host_function.device_ir
    before = ir.semantic_debug_str()
    nodes = [
        node
        for info in ir.graphs
        for node in info.graph.nodes
        if node.target in (torch.ops.aten.ne.Tensor, torch.ops.aten.isnan.default)
    ]
    assert len(nodes) == 1
    if nodes[0].target is torch.ops.aten.ne.Tensor:
        assert nodes[0].args[0] is nodes[0].args[1]
    lowering = nodes[0].meta["lowering"]
    assert len(lowering.input_names) == len(lowering.input_nodes(nodes[0])) == 1
    values = torch.tensor([0.0, -0.0, 1.0, -float("inf"), float("inf"), float("nan")])
    with V.set_ops_handler(_CpuPointwise(values)):
        result = lowering.buffer.data.inner_fn([0] * len(lowering.buffer.data.ranges))
    assert torch.equal(result.value, torch.isnan(values))
    config = bound.config_spec.default_config()
    source = bound.to_code(config)
    ast.parse(source)
    assert ir.semantic_debug_str() == before
    assert torch.cuda.is_initialized() == cuda_initialized


@helion.kernel(static_shapes=True, autotune_effort="none")
def _repeated_binary(x: torch.Tensor, multiply: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        value = x[tile]
        if multiply:
            out[tile] = value * value
        else:
            out[tile] = value + value
    return out


@pytest.mark.parametrize("multiply", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_repeated_binary_keeps_semantic_args_and_unique_lowered_inputs(multiply):
    bound = cpu_bind(_repeated_binary, (torch.empty(31), multiply))
    target = torch.ops.aten.mul.Tensor if multiply else torch.ops.aten.add.Tensor
    nodes = [
        node
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.target is target
    ]
    assert len(nodes) == 1
    node = nodes[0]
    assert node.args[0] is node.args[1]
    lowering = node.meta["lowering"]
    assert lowering.input_nodes(node) == [node.args[0]]
    assert len(lowering.input_names) == 1
    assert lowering.input_fake_tensors(node) == [node.args[0].meta["val"]]
    features = _lowering_features(node)
    assert len(features.input_shapes) == len(features.input_dtypes) == 1
    # Rendering includes padded-lane value analysis for a 31-element tail.
    ast.parse(bound.to_code(helion.Config(block_sizes=[32])))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _merged_comparison(x: torch.Tensor):
    out = torch.empty((x.size(0),), dtype=torch.bool, device=x.device)
    for rows in hl.tile(x.size(0)):
        value = x[rows, :]
        first = torch.amax(value, dim=1)
        second = torch.amax(value, dim=1)
        out[rows] = first != second
    return out


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_cse_preserves_distinct_lowering_names_after_input_merge():
    bound = cpu_bind(_merged_comparison, (torch.empty(31, 8),))
    nodes = [
        node
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.target is torch.ops.aten.ne.Tensor
    ]
    assert len(nodes) == 1
    node = nodes[0]
    lowering = node.meta["lowering"]
    assert len(lowering.input_names) == 2
    assert lowering.input_slots == (0, 1)
    assert lowering.input_nodes(node) == list(node.args)
    assert lowering_input_nodes(node) == list(node.args)
    if bound.env.backend.name == "cute":
        # Actual CSE has joined the reductions, but both Inductor names
        # must still receive the surviving value during code generation.
        assert node.args[0] is node.args[1]
    ast.parse(bound.to_code(bound.config_spec.default_config()))


def test_pruning_keeps_keyword_order_and_excludes_scheduler_dependencies():
    graph = torch.fx.Graph()
    left, right, unused, dependency = [
        graph.placeholder(name) for name in ("left", "right", "unused", "dependency")
    ]
    # A multi-output operation's individual lowered buffer can read only a
    # subset of the original operands, including repeated keyword arguments.
    node = graph.call_function(
        torch.ops.aten.native_layer_norm.default,
        (left, [8]),
        {"weight": left, "bias": unused, "eps": right},
    )
    names, slots = strip_unused_inputs(
        node,
        OrderedSet(["right_buffer", "left_buffer"]),
        {left: "left_buffer", right: "right_buffer", unused: "unused_buffer"},
    )
    assert names == ["left_buffer", "right_buffer"]
    assert slots == (0, 0, 1)
    assert node.kwargs["weight"] is left
    assert node.kwargs["bias"] is None
    buffer = ComputedBuffer(
        name="result",
        layout=FixedLayout(torch.device("cpu"), torch.float32, [sympy.Integer(8)]),
        data=Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float32,
            inner_fn=lambda index: 0,
            ranges=[sympy.Integer(8)],
        ),
    )
    lowering = PointwiseLowering(buffer, names, slots)
    node.kwargs = {**node.kwargs, "_extra_deps": [dependency]}
    assert lowering.input_nodes(node) == [left, right]
    assert lowering_input_nodes(node) == [left, right]
    # FX replacement does not rewrite arbitrary metadata. Occurrence indices
    # keep the association correct without storing old Node references there.
    right.replace_all_uses_with(left)
    assert lowering.input_nodes(node) == [left, left]
    node.meta["lowering"] = lowering
    assert lowering_input_nodes(node) == [left, left]
    node.meta.pop("lowering")
    assert lowering_input_nodes(node) == [left]
    copied_graph = torch.fx.Graph()
    mapping = {}
    for current in graph.nodes:
        mapping[current] = copied_graph.node_copy(current, mapping.__getitem__)
    assert lowering.input_nodes(mapping[node]) == [mapping[left], mapping[left]]


@pytest.mark.parametrize("replace_first", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_changed_lowered_occurrence_count_refuses_before_render(replace_first):
    bound = cpu_bind(_repeated_binary, (torch.empty(31), True))
    node = next(
        node
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.target is torch.ops.aten.mul.Tensor
    )
    source = node.args[0]
    node.args = (2.0, source) if replace_first else (source, 2.0)
    with pytest.raises(exc.InternalError, match="lowered value inputs changed"):
        node.meta["lowering"].input_nodes(node)
    # Removing one repeated occurrence used to silently retain the old
    # square recipe. The normal codegen boundary must reject stale IR.
    with pytest.raises(exc.InternalError, match="lowered value inputs changed"):
        bound.to_code(helion.Config(block_sizes=[32]))


@pytest.mark.cuda
@pytest.mark.parametrize("reduce", [False, True])
def test_self_comparison_native_ieee_classes(reduce):
    classes = torch.tensor([0.0, -0.0, 1.0, -float("inf"), float("inf"), float("nan")])
    values = classes[torch.arange(31) % len(classes), None].expand(31, 8).contiguous()
    source = values.to(DEVICE)
    expected = torch.isnan(values.amax(1) if reduce else values[:, 0]).to(DEVICE)
    for isnan in (False, True):
        assert torch.equal(_self_compare(source, reduce, isnan), expected)
    if reduce:
        assert torch.equal(_merged_comparison(source), expected)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _square_and_other(x: torch.Tensor, y: torch.Tensor):
    square = torch.empty_like(x)
    other = torch.empty_like(y)
    for rows in hl.tile(x.size(0)):
        left = x[rows]
        right = y[rows]
        square[rows] = left * left
        other[rows] = right + 1.0
    return square, other


@pytest.mark.parametrize("keyword", [False, True])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_splitting_repeated_lowering_input_refuses_before_render(keyword):
    bound = cpu_bind(_square_and_other, (torch.empty(31), torch.empty(31)))
    nodes = [
        node
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
    ]
    multiply = next(n for n in nodes if n.target is torch.ops.aten.mul.Tensor)
    addition = next(n for n in nodes if n.target is torch.ops.aten.add.Tensor)
    left, right = multiply.args[0], addition.args[0]
    assert left is not right
    assert multiply.args == (left, left)
    if keyword:
        multiply.args = (left,)
        multiply.kwargs = {"other": right}
    else:
        multiply.args = (left, right)
    # Both source operands still exist, but one original repeated-input
    # group has split. Reusing the old x*x recipe would ignore y entirely.
    with pytest.raises(exc.InternalError, match="repeated lowered value input changed"):
        bound.to_code(helion.Config(block_sizes=[32]))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _square_and_scale(x: torch.Tensor, scale: float):
    square = torch.empty_like(x)
    scaled = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        value = x[rows]
        scaled[rows] = value * scale
        square[rows] = value * value
    return square, scaled


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_reprepare_uses_current_operands_for_opmath_dtype():
    bound = cpu_bind(_square_and_scale, (torch.empty(31, dtype=torch.bfloat16), 1.1))
    graph = next(
        info.graph
        for info in bound.host_function.device_ir.graphs
        if any(n.target is torch.ops.aten.mul.Tensor for n in info.graph.nodes)
    )
    multiplies = [n for n in graph.nodes if n.target is torch.ops.aten.mul.Tensor]
    square = next(n for n in multiplies if n.args[0] is n.args[1])
    scaled = next(n for n in multiplies if n.args[0] is not n.args[1])
    scalar = scaled.args[1]
    assert isinstance(scalar, torch.fx.Node)
    assert isinstance(scalar.meta["val"], torch.SymFloat)
    previous = square.meta["lowering"]
    square.args = (square.args[0], scalar)
    graph.lint()
    # Re-preparation consumes the rewritten operands. The old slot contract
    # remains useful for detecting consumption before a new recipe is built.
    with pytest.raises(exc.InternalError, match="repeated lowered value input changed"):
        previous.input_nodes(square)
    with bound.env, bound.host_function:
        prepare_graph_lowerings(graph)
    current = square.meta["lowering"]
    assert current is not previous
    assert current.input_slots == (0, 1)
    assert current.input_nodes(square) == list(square.args)
    assert opmath_scalar_dtype(square) is torch.bfloat16
    ast.parse(bound.to_code(helion.Config(block_sizes=[32])))


@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_device_without_an_inductor_scheduling_has_no_backend_feature():
    # Inductor has no scheduling for ``meta``: asked for a feature of it,
    # Inductor raises "no scheduling registered for device meta", and since
    # PyTorch 2.17 the lowering of every reduction asks. This bind lowers
    # softmax's reductions on ``meta`` tensors.
    example = torch.empty(128, 128, device="meta")  # @ignore-device-lint
    bound = cpu_bind(import_example("softmax").softmax, (example,))
    assert bound.host_function.device_ir.graphs
    with bound.env:
        graph = FakeGraphLowering()
    for feature in BackendFeature:
        assert not graph.has_feature(torch.device("meta"), feature)
        assert graph.has_feature(None, feature) is False
        assert graph.has_feature(torch.device("cpu"), feature) == (
            feature in get_backend_features("cpu")
        )


@helion.kernel(static_shapes=True, autotune_effort="none")
def _write_through_an_index(
    x: torch.Tensor,
    y: torch.Tensor,
    rows: torch.Tensor,
    columns: torch.Tensor,
    operation: hl.constexpr,
) -> torch.Tensor:
    """The rows of a tile of ``x`` with ``y``'s values written at the
    positions that ``rows`` (one index a row) or ``columns`` (one a value)
    give; or, for the last two operations, selected without such a write."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        values = x[tile, :]
        other = y[tile, :]
        row = rows[tile]
        column = columns[tile, :]
        if operation == "index_put":
            result = values.index_put((row,), other)
        elif operation == "index_put that accumulates":
            result = values.index_put((row,), other, accumulate=True)
        elif operation == "index_put with two index tensors":
            result = values.index_put((row[:, None], column), other)
        elif operation == "_unsafe_index_put":
            result = torch.ops.aten._unsafe_index_put(values, [row], other)
        elif operation == "put":
            result = values.put(row, y[tile, 0])
        elif operation == "index_put_":
            values.index_put_((row,), other)
            result = values
        elif operation == "index_copy":
            result = values.index_copy(0, row, other)
        elif operation == "index_fill":
            result = values.index_fill(0, row, 1.0)
        elif operation == "index_add":
            result = values.index_add(0, row, other)
        elif operation == "scatter":
            result = values.scatter(1, column, other)
        elif operation == "scatter of a number":
            result = values.scatter(1, column, 1.0)
        elif operation == "scatter_":
            values.scatter_(1, column, other)
            result = values
        elif operation == "scatter that adds":
            result = values.scatter(1, column, other, reduce="add")
        elif operation == "scatter_add":
            result = values.scatter_add(1, column, other)
        elif operation == "scatter_reduce":
            result = values.scatter_reduce(1, column, other, reduce="sum")
        elif operation == "index_put of one value under a mask":
            result = values.index_put((column > 0,), y[0, 0])
        else:
            result = torch.gather(values, 1, column)
        out[tile, :] = result
    return out


def _index_write_arguments(operation: str) -> tuple[object, ...]:
    values = torch.empty(8, 16)
    rows = torch.empty(8, dtype=torch.int64)
    columns = torch.empty(8, 16, dtype=torch.int64)
    return values, values.clone(), rows, columns, operation


@pytest.mark.parametrize(
    "operation",
    # The two Inductor lowerings that build a Scatter buffer (``index_put``
    # and ``scatter_reduce``) by each path into them: the forms of the two
    # operations themselves (accumulating, two index tensors, in place, a
    # number, ``reduce=``) and the operations that decompose into them.
    [
        "index_put",
        "index_put that accumulates",
        "index_put with two index tensors",
        "_unsafe_index_put",
        "put",
        "index_put_",
        "index_copy",
        "index_fill",
        "index_add",
        "scatter",
        "scatter of a number",
        "scatter_",
        "scatter that adds",
        "scatter_add",
        "scatter_reduce",
    ],
)
@skipIfRefEager("ref mode runs the operation eagerly and prepares no lowering")
def test_a_write_through_an_index_is_refused(operation):
    """Inductor lowers these to a ``Scatter``: a write of the values into
    another buffer, at the positions that its ``output_indexer`` computes
    from the index.  ``Scatter`` subclasses ``Pointwise``, and prepared as
    one it became the node's value position by position: the kernel stored
    the values where the loop stood and never read the index.  (The trace
    sees a CUDA device: on a CPU Inductor takes the adding forms to a
    fallback kernel, which was refused already.)"""
    refusal = r"writes its values at the positions that an index gives"
    with (
        cuda_metadata_trace(),
        pytest.raises(exc.InductorLoweringError, match=refusal),
    ):
        cpu_bind(_write_through_an_index, _index_write_arguments(operation))


@pytest.mark.parametrize(
    "operation", ["index_put of one value under a mask", "a gather"]
)
@skipIfRefEager("ref mode runs the operation eagerly and prepares no lowering")
def test_a_selection_that_is_no_write_through_an_index_compiles(operation):
    """Inductor lowers an ``index_put`` of one value under a boolean mask as
    a ``where``, and a gather reads through its index: neither is a
    ``Scatter``, and both compile as before."""
    with cuda_metadata_trace():
        bound = cpu_bind(_write_through_an_index, _index_write_arguments(operation))
        code = bound.to_code(helion.Config(block_sizes=[8]))
    ast.parse(code)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _write_into_a_view(
    x: torch.Tensor, y: torch.Tensor, operation: hl.constexpr
) -> torch.Tensor:
    """The 8 by 8 values of ``x`` with values of ``y`` written into a view
    of them; or, for the last operation, over the whole of them."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0), block_size=8):
        values = x[tile, :]
        if operation == "diagonal_scatter":
            result = torch.diagonal_scatter(values, y[tile, 0])
        elif operation == "as_strided_scatter into the transpose":
            result = torch.as_strided_scatter(values, y[tile, :], (8, 8), (1, 8))
        elif operation == "as_strided_scatter into the whole":
            result = torch.as_strided_scatter(values, y[tile, :], (8, 8), (8, 1))
        else:
            result = values.clone()
            result.copy_(y[tile, :])
        out[tile, :] = result
    return out


@pytest.mark.parametrize(
    "operation",
    [
        "diagonal_scatter",
        "as_strided_scatter into the transpose",
        "as_strided_scatter into the whole",
    ],
)
@skipIfRefEager("ref mode runs the operation eagerly and prepares no lowering")
def test_a_write_into_a_view_is_refused(operation):
    """Inductor lowers these to a clone and a copy whose mutation layout
    has a view of the clone for its target.  Prepared as a value at the
    loop's positions, the copy became the node's: the kernel stored the
    diagonal's values across every row, and the other tensor untransposed.
    (Into the view that is the whole tensor the store was right; the write
    still goes through a view, and is refused with the others.)"""
    values = torch.empty(8, 8)
    refusal = r"writes its values into a view of another value"
    with (
        cuda_metadata_trace(),
        pytest.raises(exc.InductorLoweringError, match=refusal),
    ):
        cpu_bind(_write_into_a_view, (values, values.clone(), operation))


@skipIfRefEager("ref mode runs the operation eagerly and prepares no lowering")
def test_an_in_place_copy_of_a_whole_value_compiles():
    """``copy_`` on a clone compiles as before: Helion lowers it as the
    functional ``copy``, so Inductor registers no write for it and neither
    refusal applies.  The trace runs ``copy_`` on fake CUDA tensors, which a
    PyTorch without CUDA refuses."""
    require_cuda_build()
    values = torch.empty(8, 8)
    with cuda_metadata_trace():
        bound = cpu_bind(_write_into_a_view, (values, values.clone(), "copy_"))
        code = bound.to_code(helion.Config(block_sizes=[]))
    ast.parse(code)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _through_an_eager_kernel(
    x: torch.Tensor, y: torch.Tensor, rows: torch.Tensor, operation: hl.constexpr
) -> torch.Tensor:
    """The rows of a tile of ``x`` through an operation that Inductor does
    not lower element-wise: it calls the operation's eager kernel."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        values = x[tile, :]
        other = y[tile, :]
        if operation == "index_reduce":
            result = values.index_reduce(0, rows[tile], other, "prod")
        elif operation == "index_reduce_":
            values.index_reduce_(0, rows[tile], other, "amax")
            result = values
        elif operation == "masked_scatter":
            result = values.masked_scatter(other > 0, other)
        else:
            result = torch.isin(values, other).to(x.dtype)
        out[tile, :] = result
    return out


@pytest.mark.parametrize(
    ("operation", "trace", "target"),
    [
        # The whole lowering is Inductor's fallback handler, on any device.
        ("index_reduce", cuda_metadata_trace, "aten.index_reduce.default"),
        # No lowering at all: Inductor would register the handler at the
        # call, so the refusal is taken ahead of it.
        ("index_reduce_", cuda_metadata_trace, "aten.index_reduce_.default"),
        # The handler with a CPU device (a decomposition with a CUDA one).
        ("masked_scatter", contextlib.nullcontext, "aten.masked_scatter.default"),
        # With a CPU device the lowering of searchsorted, which isin
        # decomposes into, asks for the eager kernel itself.
        ("isin", contextlib.nullcontext, "aten.searchsorted.Tensor"),
    ],
)
@skipIfRefEager("ref mode runs the operation eagerly and prepares no lowering")
def test_a_call_of_an_eager_kernel_is_refused_by_name(operation, trace, target):
    """Where Inductor has no element-wise lowering it lowers an operation
    to a call of its eager kernel, which a device loop cannot make.  The
    refusal says so and names the operation.  It was the text of the
    failure inside Inductor: ``TypeError: 'NullHandler' object does not
    support the context manager protocol``, with the operands' buffers."""
    values = torch.empty(8, 16)
    rows = torch.empty(8, dtype=torch.int64)
    refusal = rf"Lowering {re.escape(target)} calls the operation's eager kernel"
    with trace(), pytest.raises(exc.InductorLoweringError, match=refusal) as raised:
        cpu_bind(_through_an_eager_kernel, (values, values.clone(), rows, operation))
    assert "NullHandler" not in str(raised.value)


@pytest.mark.parametrize("ci", ["true", None], ids=["CI set", "CI unset"])
@skipIfRefEager("ref mode runs the operation eagerly and prepares no lowering")
def test_an_operation_without_a_lowering_is_refused_ahead_of_inductor(
    ci: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inductor has no lowering for ``aten.index_reduce_.default``.  Its
    ``GraphLowering.call_function`` registers the fallback handler for such
    an overload at the call; where the environment sets ``CI``, as every CI
    job does, and the overload has a decomposition, it raises instead:
    ``AssertionError: make_fallback(aten.index_reduce_.default): a
    decomposition exists, we should switch to it``.  The refusal is taken
    ahead of that call, so it is the same with and without the variable,
    and Inductor's table of lowerings is as it was."""
    target = torch.ops.aten.index_reduce_.default
    # Whatever ran in this process before: the overload has no lowering.
    monkeypatch.delitem(lowerings, target, raising=False)
    if ci is None:
        monkeypatch.delenv("CI", raising=False)
    else:
        monkeypatch.setenv("CI", ci)
    values = torch.empty(8, 16)
    rows = torch.empty(8, dtype=torch.int64)
    refusal = (
        r"Lowering aten\.index_reduce_\.default calls the operation's eager kernel"
    )
    with (
        cuda_metadata_trace(),
        pytest.raises(exc.InductorLoweringError, match=refusal),
    ):
        cpu_bind(
            _through_an_eager_kernel, (values, values.clone(), rows, "index_reduce_")
        )
    assert target not in lowerings
