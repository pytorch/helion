"""``hl.store`` through a stack tensor: what the call takes.

``hl.store(tensors, index, value, extra_mask=...)`` is the spelling of a
store through a stack tensor (``hl.stacktensor_like``) under an
``extra_mask``.  Of its value the call takes what ``tensors[index] = value``
takes, a tensor of the stack's rank or a number, and fails as the subscript
form does otherwise: it adds the mask and nothing else.  The rank is the one
the subscript form's rule counts (``StackTensorType.propagate_setitem``), so
the two spellings take the same value at every index.

Only CuTe takes the explicit call. Other backends raise ``NotInsideKernel``
during type propagation. Capture still rejects the explicit call by name.
A stack store alone runs on the original graph. Functionalization refuses
it because it cannot track mutations through device addresses.

The capture checks bind on CPU. Triton's CPU interpreter and native Inductor
tests check the writes in caller storage and the identity of returned tensors.
Which kernel with a store under an ``extra_mask`` CuTe then compiles is the
question of its list of forms (``test/test_cute_second_reads.py``), and the
list is shorter than the rule.
"""

from __future__ import annotations

import ast
import logging
import sys
from types import ModuleType
from typing import NamedTuple

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.backends.registry import lookup_backend
from torch._dynamo.eval_frame import remove_from_cache
from torch._dynamo.exc import BackendCompilerFailed
from torch._dynamo.testing import CompileCounterWithBackend
from torch._functorch import config as functorch_config
from torch._functorch.aot_autograd import make_boxed_func
from torch._inductor.compile_fx import compile_fx
from torch._inductor.utils import fresh_cache
from torch._inductor.utils import run_and_get_code
from torch.utils.checkpoint import checkpoint

import helion
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler._dynamo.config_digest import CONFIGS_AND_SETTINGS
from helion._compiler._dynamo.variables import _EFFECTFUL
from helion._compiler._dynamo.variables import _HOST_SEMANTIC_FINGERPRINT
from helion._compiler._dynamo.variables import _HOST_SEMANTIC_INPUT_NORMALIZATION
from helion._compiler._dynamo.variables import _PRESERVE_VIEW_LAYOUT
from helion._compiler._dynamo.variables import _REQUIRES_ISOLATED_LOWERING
from helion._compiler._dynamo.variables import _RESULT_OFFSET_GUARDS
from helion._compiler._dynamo.variables import _STACK_TENSOR_STORES_ALONE
from helion._compiler._dynamo.variables import _writes_through_a_view
from helion._compiler._dynamo.variables import infer_output_spec
from helion._compiler._dynamo.variables import torch_compile_captures_kernel_hop
from helion._testing import DEVICE
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessTritonBarriers
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import patch_target_facts
from helion._testing.triton_codegen import use_triton_cpu_interpreter
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("ref eager mode propagates no types"),
]

# The tests of what the call takes run where the backend takes it.
_takes_the_call = skipUnlessBackends(["cute"])


def _a_backend_is_handed_the_call() -> bool:
    """Whether ``torch.compile`` hands its backend a graph that holds the
    kernel's call.  The capture has to take the call as it stands, not trace
    the launch, and a build without Helion's Inductor template lowering
    refuses to capture a kernel whose launch it cannot trace before any graph
    exists."""
    return (
        torch_compile_captures_kernel_hop(_get_backend())
        and supports_torch_compile_template_lowering()
    )


@helion.kernel(autotune_effort="none")
def _store(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    x: torch.Tensor,
    spelling: hl.constexpr,
    value: hl.constexpr,
) -> None:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        if spelling == "call":
            if value == "of the stack's rank":
                hl.store(tensors, [tile], x[tile][None, :])
            elif value == "of the tile's rank":
                hl.store(tensors, [tile], x[tile])
            else:
                hl.store(tensors, [tile], 7.0)
        else:
            if value == "of the stack's rank":
                tensors[tile] = x[tile][None, :]
            elif value == "of the tile's rank":
                tensors[tile] = x[tile]
            else:
                tensors[tile] = 7.0


def _bind(spelling: str, value: str) -> None:
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    cpu_bind(_store, (*args, spelling, value))


@_takes_the_call
@pytest.mark.parametrize("spelling", ["call", "subscript"])
@pytest.mark.parametrize("value", ["of the stack's rank", "a number"])
def test_the_call_takes_the_values_the_subscript_form_takes(
    spelling: str, value: str
) -> None:
    _bind(spelling, value)


@_takes_the_call
def test_the_call_refuses_a_value_of_another_rank_as_the_subscript_form_does() -> None:
    messages = []
    for spelling in ("call", "subscript"):
        with pytest.raises(exc.RankMismatch) as raised:
            _bind(spelling, "of the tile's rank")
        messages.append(str(raised.value).split("While processing")[0].strip())
    assert messages[0] == messages[1]
    assert messages[0].startswith("Expected ndim=2, but got ndim=1 (LHS shape: (")
    assert "You have too few indices" in messages[0]


@helion.kernel(autotune_effort="none")
def _store_at_a_block_size(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    values: torch.Tensor,
    spelling: hl.constexpr,
    value: hl.constexpr,
) -> None:
    # ``tile.block_size`` is a number to the subscript form's rule: the index
    # takes no dim, and the store takes a value of the pointer table's rank.
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        if spelling == "call under a mask":
            hl.store(
                tensors, [tile.block_size], values[:, 0], extra_mask=values[:, 1] > 0
            )
        elif spelling == "call":
            if value == "of the table's rank":
                hl.store(tensors, [tile.block_size], values[:, 0])
            else:
                hl.store(tensors, [tile.block_size], values[:, :])
        else:
            if value == "of the table's rank":
                tensors[tile.block_size] = values[:, 0]
            else:
                tensors[tile.block_size] = values[:, :]


def _bind_at_a_block_size(spelling: str, value: str) -> None:
    pointers = torch.zeros(3, dtype=torch.uint64)
    args = (pointers, torch.zeros(8), torch.zeros(3, 4))
    cpu_bind(_store_at_a_block_size, (*args, spelling, value))


@_takes_the_call
@pytest.mark.parametrize("spelling", ["call", "subscript"])
def test_an_index_the_rule_counts_as_a_number_takes_no_dim(spelling: str) -> None:
    """A scalar index leaves only the table's dimensions."""
    _bind_at_a_block_size(spelling, "of the table's rank")


@_takes_the_call
def test_both_spellings_refuse_another_rank_at_such_an_index() -> None:
    messages = []
    for spelling in ("call", "subscript"):
        with pytest.raises(exc.RankMismatch) as raised:
            _bind_at_a_block_size(spelling, "of one dim more")
        messages.append(str(raised.value).split("While processing")[0].strip())
    assert messages[0] == messages[1]
    assert messages[0].startswith("Expected ndim=1, but got ndim=2 (LHS shape: (")


@_takes_the_call
def test_a_call_under_a_mask_types_a_block_size_as_a_scalar() -> None:
    _bind_at_a_block_size("call under a mask", "of the table's rank")


@helion.kernel(autotune_effort="none")
def _store_at_a_coordinate(
    dev_ptrs: torch.Tensor, example: torch.Tensor, index: hl.constexpr
) -> None:
    # A grid index, a tile's begin and a tile's id are coordinates to the
    # subscript form's rule and where the device IR is traced alike: each
    # takes a dim of the stack away.
    for i in hl.grid(example.size(0)):
        for tile in hl.tile(example.size(1), block_size=4):
            tensors = hl.stacktensor_like(example, dev_ptrs[:])
            if index == "a grid index":
                hl.store(tensors, [i, tile], 7.0, extra_mask=tile.index < 2)
            elif index == "a tile's begin":
                hl.store(tensors, [tile.begin, tile], 7.0, extra_mask=tile.index < 2)
            else:
                hl.store(tensors, [tile.id, tile], 7.0, extra_mask=tile.index < 2)


@_takes_the_call
@pytest.mark.parametrize("index", ["a grid index", "a tile's begin", "a tile's id"])
def test_a_call_under_a_mask_takes_a_coordinate_as_its_index(index: str) -> None:
    """A store under a mask takes the same scalar coordinates."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8, 8))
    cpu_bind(_store_at_a_coordinate, (*args, index))


@helion.kernel(autotune_effort="none")
def _store_unpacked(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    x: torch.Tensor,
    spelling: hl.constexpr,
) -> None:
    # Type propagation expands a starred sequence and a ``**`` dict before the
    # call's rule sees its arguments, a second name of ``hl.store`` is the
    # same callee, and a function of the kernel is typed with the kernel:
    # each of these is ``hl.store`` on a stack tensor.
    put = hl.store

    def put_through(tensors: object, tile: object, value: object) -> None:
        hl.store(tensors, [tile], value)

    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        if spelling == "a starred tuple":
            hl.store(*(tensors, [tile], x[tile][None, :]))
        elif spelling == "a starred tuple and a mask":
            hl.store(*(tensors, [tile], x[tile][None, :]), extra_mask=tile.index < 2)
        elif spelling == "a second name of the call":
            put(tensors, [tile], x[tile][None, :])
        elif spelling == "a function of the kernel":
            put_through(tensors, tile, x[tile][None, :])
        else:
            arguments = {"tensor": tensors, "index": [tile], "value": x[tile][None, :]}
            hl.store(**arguments)


@_takes_the_call
def test_a_capture_refuses_the_call_by_name() -> None:
    """Capture still refuses explicit calls with and without a mask, even
    through argument unpacking, aliases and nested functions."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    masked = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8, 8), "a grid index")
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        for kernel, call in (
            (_store, (*args, "call", "of the stack's rank")),
            (_store_at_a_coordinate, masked),
            (_store_unpacked, (*args, "a starred tuple")),
            (_store_unpacked, (*args, "a starred tuple and a mask")),
            (_store_unpacked, (*args, "a second name of the call")),
            (_store_unpacked, (*args, "a function of the kernel")),
            (_store_unpacked, (*args, "a dict of keywords")),
        ):
            with pytest.raises(
                RuntimeError,
                match="hl.store on a stack tensor is not supported with torch.compile",
            ):
                infer_output_spec(kernel, call)


@helion.kernel(autotune_effort="none")
def _store_and_write(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> None:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = x[tile][None, :]
        out[tile] = x[tile]


@helion.kernel(autotune_effort="none")
def _store_and_return(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = x[tile][None, :]
        out[tile] = x[tile]
    return out


@helion.kernel(autotune_effort="none")
def _store_in_a_function_of_the_kernel(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> None:
    def put_through(tensors: object, tile: object, value: object) -> None:
        tensors[tile] = value

    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        put_through(tensors, tile, x[tile][None, :])


@helion.kernel(autotune_effort="none")
def _store_and_return_a_number(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> int:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = x[tile][None, :]
    return 7


@helion.kernel(autotune_effort="none")
def _store_beside_a_store_by_keyword(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> None:
    for tile in hl.tile(example.size(0), block_size=4):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = x[tile][None, :]
        hl.store(tensor=out, index=[tile], value=x[tile])


# Returning a value also adds direct_aliases to the common metadata.
_A_RESULTLESS_SPEC = {
    "leaf_specs",
    "tree_spec_str",
    "mutated_inputs",
    _HOST_SEMANTIC_FINGERPRINT,
    _HOST_SEMANTIC_INPUT_NORMALIZATION,
    _REQUIRES_ISOLATED_LOWERING,
    CONFIGS_AND_SETTINGS,
}


def test_a_capture_marks_a_kernel_of_subscript_stores_alone() -> None:
    """The subscript form, under every backend: of a kernel that returns no
    tensor and of which it records no param as written the capture declares
    no effect.  The captured call runs the kernel as long as the graph holds
    it, so the capture takes the kernel and its spec says that nothing would
    keep the call: of a kernel that returns nothing, of one whose store
    stands in a function of the kernel, and of one that returns a number,
    which is a constant of the capture.  The last kernel does write a param,
    by a keyword store alongside an opaque address operation, outside the
    direct logical-tensor case. Its ordinary mutation record still contains
    no written parameter."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        for kernel, call, returns in (
            (_store, (*args, "subscript", "of the stack's rank"), False),
            (_store_in_a_function_of_the_kernel, args, False),
            (_store_and_return_a_number, args, True),
            (_store_beside_a_store_by_keyword, (*args, torch.zeros(8)), False),
        ):
            spec = infer_output_spec(kernel, call)
            assert spec[_STACK_TENSOR_STORES_ALONE] is True
            assert spec["mutated_inputs"] == []
            assert set(spec) == (
                _A_RESULTLESS_SPEC
                | {_STACK_TENSOR_STORES_ALONE}
                | ({"direct_aliases"} if returns else set())
            )


def test_a_capture_keeps_a_subscript_store_beside_another_effect() -> None:
    """A kernel that also writes a param, or returns a tensor, is captured as
    it was, by that effect alone, and its spec holds what main records and
    nothing more.  Nothing of the capture says whether the caller uses a
    returned value: where it drops the value, an AOT backend removes the
    kernel's call from the compiled function (KNOWN_GAPS.md,
    torch-compile-drops-stack-tensor-stores)."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        written = infer_output_spec(_store_and_write, (*args, torch.zeros(8)))
        returned = infer_output_spec(_store_and_return, args)
    assert written["leaf_specs"] == []
    assert written["mutated_inputs"] == ["out"]
    assert set(written) == _A_RESULTLESS_SPEC
    assert [leaf["type"] for leaf in returned["leaf_specs"]] == ["tensor"]
    assert returned["mutated_inputs"] == []
    assert set(returned) == _A_RESULTLESS_SPEC | {"direct_aliases"}


def _a_function_that_calls(kernel: object) -> object:
    def step(dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor) -> None:
        kernel(dev_ptrs, example, x)

    return step


@pytest.mark.parametrize(
    "kernel",
    [_store_in_a_function_of_the_kernel, _store_and_return_a_number],
    ids=["returns nothing", "returns a number"],
)
def test_such_a_kernel_is_refused_where_the_graph_is_made_functional(
    kernel: object,
) -> None:
    """Where the call of such a kernel would be lost.  ``torch.compile`` hands
    the captured graph to its backend with the kernel's call in it, and a
    backend that runs the graph as it is runs the kernel.  A backend that
    makes the graph functional replaces the call by one that declares what
    the capture recorded, nothing, which no later pass has to keep and which
    aot_eager and Inductor remove: that step refuses the kernel by name, and
    the capture does not."""
    if not _a_backend_is_handed_the_call():
        pytest.skip("this build hands a backend no graph with the kernel's call")
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    handed_over: list[list[str]] = []

    def takes_the_graph(graph: torch.fx.GraphModule, example_inputs: object) -> object:
        handed_over.append(
            [
                str(node.target)
                for node in graph.graph.nodes
                if node.op == "call_function"
            ]
        )
        return lambda *inputs: ()

    step = _a_function_that_calls(kernel)
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        torch._dynamo.reset()
        torch.compile(step, backend=takes_the_graph, fullgraph=True)(*args)
        assert handed_over == [["helion_kernel_wrapper_mutation"]]
        torch._dynamo.reset()
        with pytest.raises(
            BackendCompilerFailed,
            match=(
                "stores through a stack tensor, returns no tensor and has no "
                "argument that the capture records as written in place is not "
                "supported with torch.compile where the backend makes the "
                "captured graph functional"
            ),
        ):
            torch.compile(step, backend="aot_eager", fullgraph=True)(*args)
    torch._dynamo.reset()


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_resultless_container_store_with_offset(monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(items, src):
        dst = items[0]
        off = src.storage_offset()
        for t in hl.tile(4, block_size=4):
            dst[t] = src[t] + off + 1

    def step(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        write((dst,), src)
        return dst.clone()

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        src = torch.arange(4.0)
        dst = torch.zeros_like(src)
        got = torch.compile(step, backend="aot_eager", fullgraph=True)(dst, src)
        torch.testing.assert_close(got, src + 1)
        torch.testing.assert_close(dst, got)


def _the_calls_a_functional_graph_keeps(
    step: object, args: tuple[object, ...]
) -> list[str]:
    """The kernel calls in the graph that an AOT backend's forward compiler
    is handed for ``step``.  The compiler compiles nothing, and what it
    returns runs no graph."""
    handed_over: list[list[str]] = []

    def forward_compiler(graph: torch.fx.GraphModule, example_inputs: object) -> object:
        handed_over.append(
            [
                str(node.target)
                for node in graph.graph.nodes
                if "helion" in str(node.target)
            ]
        )
        (results,) = next(
            node for node in graph.graph.nodes if node.op == "output"
        ).args
        return make_boxed_func(lambda *inputs: [torch.zeros(()) for _ in results])

    torch._dynamo.reset()
    backend = aot_autograd(fw_compiler=forward_compiler)
    torch.compile(step, backend=backend, fullgraph=True)(*args)
    torch._dynamo.reset()
    (calls,) = handed_over
    return calls


def _drops_the_returned_tensor(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> None:
    _store_and_return(dev_ptrs, example, x)


def _discards_the_written_tensor(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> None:
    _store_and_write(dev_ptrs, example, x, torch.empty_like(x))


def _returns_the_written_tensor(
    dev_ptrs: torch.Tensor, example: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    _store_and_write(dev_ptrs, example, x, out)
    return out


def test_a_functional_graph_drops_a_store_beside_an_unused_effect() -> None:
    """KNOWN_GAPS.md, torch-compile-drops-stack-tensor-stores: an AOT backend,
    which makes the captured graph functional and removes dead calls, keeps
    the kernel's call for what the capture declares.  Where the function
    drops the tensor that the kernel returns, or gives for the written param
    a tensor that it makes and never reads, the graph that the backend
    compiles holds no call of the kernel, and the store through the stack
    tensor goes with it.  Where the function returns the written tensor, the
    call is there."""
    if not _a_backend_is_handed_the_call():
        pytest.skip("this build hands a backend no graph with the kernel's call")
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        dropped = _the_calls_a_functional_graph_keeps(_drops_the_returned_tensor, args)
        discarded = _the_calls_a_functional_graph_keeps(
            _discards_the_written_tensor, args
        )
        returned = _the_calls_a_functional_graph_keeps(
            _returns_the_written_tensor, args
        )
    assert dropped == []
    assert discarded == []
    assert returned == ["helion_kernel_wrapper_functional"]


@helion.kernel(autotune_effort="none")
def _store_by_keyword_alone(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        hl.store(tensor=out, index=[tile], value=x[tile])


@helion.kernel(autotune_effort="none")
def _store_by_position_alone(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile], x[tile])


def _copies_by_keyword(x: torch.Tensor, out: torch.Tensor) -> None:
    _store_by_keyword_alone(x, out)


def _copies_by_position(x: torch.Tensor, out: torch.Tensor) -> None:
    _store_by_position_alone(x, out)


def test_a_capture_records_a_direct_store_by_keyword() -> None:
    """Both spellings keep the functional HOP when its return is discarded."""
    args = (torch.zeros(8), torch.zeros(8))
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        by_keyword = infer_output_spec(_store_by_keyword_alone, args)
        by_position = infer_output_spec(_store_by_position_alone, args)
        assert by_keyword["mutated_inputs"] == ["out"]
        assert by_position["mutated_inputs"] == ["out"]
        assert set(by_position) == _A_RESULTLESS_SPEC
        assert set(by_keyword) == _A_RESULTLESS_SPEC | {"_direct_keyword_writes"}
        if not _a_backend_is_handed_the_call():
            return
        kept_by_keyword = _the_calls_a_functional_graph_keeps(_copies_by_keyword, args)
        kept_by_position = _the_calls_a_functional_graph_keeps(
            _copies_by_position, args
        )
    assert kept_by_keyword == kept_by_position == ["helion_kernel_wrapper_functional"]


def _put_by_keyword(dst, index, value) -> None:
    hl.store(tensor=dst, index=[index], value=value)


def _store_handed_over(tensors: object, tile: object, value: object) -> None:
    tensors[tile] = value


def _store_call_handed_over(tensors: object, tile: object, value: object) -> None:
    hl.store(tensors, [tile], value)


def _make_and_store(
    dev_ptrs: torch.Tensor, example: torch.Tensor, tile: object, value: object
) -> None:
    tensors = hl.stacktensor_like(example, dev_ptrs[:])
    tensors[tile] = value


@helion.kernel(autotune_effort="none")
def _store_in_a_function_outside_the_kernel(
    dev_ptrs: torch.Tensor,
    example: torch.Tensor,
    x: torch.Tensor,
    form: hl.constexpr,
) -> None:
    for tile in hl.tile(example.size(0), block_size=4):
        if form == "made in the function":
            _make_and_store(dev_ptrs, example, tile, x[tile][None, :])
        elif form == "handed to the function":
            tensors = hl.stacktensor_like(example, dev_ptrs[:])
            _store_handed_over(tensors, tile, x[tile][None, :])
        else:
            tensors = hl.stacktensor_like(example, dev_ptrs[:])
            _store_call_handed_over(tensors, tile, x[tile][None, :])


@pytest.mark.parametrize(
    "form",
    [
        "made in the function",
        "handed to the function",
        "handed to the function that calls hl.store",
    ],
)
def test_a_function_outside_the_kernel_stores_through_no_stack_tensor(
    form: str,
) -> None:
    """A function outside the kernel takes no stack tensor and makes none.
    Capture checks explicit store calls in the kernel's own source."""
    args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8), torch.zeros(8))
    with pytest.raises((exc.NotInsideKernel, exc.TorchOpTracingError)):
        cpu_bind(_store_in_a_function_outside_the_kernel, (*args, form))


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("masked", [False, True])
def test_a_backend_that_does_not_take_the_call_ends_as_it_did(masked: bool) -> None:
    """A backend without ``takes_stack_tensor_store_calls`` runs the statement
    it ran before any backend took the call: with a mask and without one the
    call ends in ``NotInsideKernel``, and the subscript form binds."""
    with pytest.raises(exc.NotInsideKernel):
        if masked:
            args = (torch.zeros(3, dtype=torch.uint64), torch.zeros(8, 8))
            cpu_bind(_store_at_a_coordinate, (*args, "a grid index"))
        else:
            _bind("call", "of the stack's rank")
    _bind("subscript", "of the stack's rank")


@helion.kernel(static_shapes=True, autotune_effort="none")
def _direct_keyword_update(src: torch.Tensor, dst: torch.Tensor, add: hl.constexpr):
    for t in hl.tile(src.numel(), block_size=4):
        if add:
            hl.atomic_add(target=dst, index=[t], value=src[t])
        else:
            hl.store(tensor=dst, index=[t], value=src[t] + 1)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _direct_keyword_returns_source(src: torch.Tensor, dst: torch.Tensor):
    dst: torch.Tensor
    n = src.size(0)
    for t in hl.tile(n, block_size=4):
        hl.store(tensor=dst, index=[t], value=src[t] + 2)
    return src


def _check_direct_keyword_writes(device: str, backend: str) -> None:
    def discarded(src, dst, add):
        _direct_keyword_update(src, dst, add)
        return dst

    def retained(src, dst):
        return _direct_keyword_returns_source(src, dst)

    # CPU and native tests may share this code object in one CI worker.
    # Each backend exercises its own alias, stride and constexpr variants.
    remove_from_cache(discarded)
    run = torch.compile(discarded, backend=backend, fullgraph=True)
    keep = torch.compile(retained, backend=backend, fullgraph=True)
    src = torch.arange(4, dtype=torch.float32, device=device)
    for add in (False, True):
        backing = torch.full((8,), -5.0, device=device)
        out = backing[::2]
        assert run(src, out, add) is out
        expected = torch.full_like(backing, -5)
        expected[::2] = src - 5 if add else src + 1
        torch.testing.assert_close(backing, expected)

        duplicate = src.clone()
        assert run(duplicate, duplicate, add) is duplicate
        torch.testing.assert_close(duplicate, src + src if add else src + 1)
    same_storage = torch.arange(8, dtype=src.dtype, device=device)
    left, right = same_storage[:4], same_storage[4:]
    assert keep(left, right) is left
    torch.testing.assert_close(right, left + 2)
    overlapping = torch.arange(5, dtype=src.dtype, device=device)
    original = overlapping.clone()
    with pytest.raises(RuntimeError, match="storage|overlap"):
        run(overlapping[:-1], overlapping[1:], False)
    torch.testing.assert_close(overlapping, original)
    scalar = torch.full((1,), -3.0, device=device)
    with pytest.raises(RuntimeError, match="overlap|view"):
        run(src, scalar.expand_as(src), True)
    torch.testing.assert_close(scalar, torch.full_like(scalar, -3))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the functional Helion HOP"
)
def test_direct_keyword_store_and_atomic_effects(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.empty(4)
        for add in (False, True):
            assert infer_output_spec(_direct_keyword_update, (x, x.clone(), add))[
                "mutated_inputs"
            ] == ["dst"]
        _check_direct_keyword_writes("cpu", "aot_eager")
        report = infer_output_spec(_direct_keyword_returns_source, (x, x.clone()))
        assert set(report["mutated_inputs"]) == {"src", "dst"}
        buffer = bytearray(5 * 4)
        left = torch.frombuffer(buffer, dtype=torch.float32, count=4)
        right = torch.frombuffer(buffer, dtype=torch.float32, count=4, offset=4)
        assert left.untyped_storage() != right.untyped_storage()

        def write(a, b):
            _direct_keyword_update(a, b, False)
            return b

        with pytest.raises(RuntimeError, match="storage|overlap"):
            torch.compile(write, backend="aot_eager", fullgraph=True)(left, right)
        assert buffer == bytearray(len(buffer))

        def read_outside(src, out, peer):
            _direct_keyword_update(src, out, False)
            return peer + 1

        with pytest.raises(RuntimeError, match="storage|overlap"):
            torch.compile(read_outside, backend="aot_eager", fullgraph=True)(
                torch.ones(4), left, right
            )
        assert buffer == bytearray(len(buffer))


@pytest.mark.cuda
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_native_direct_keyword_store_and_atomic_effects() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    _check_direct_keyword_writes(DEVICE, "inductor")


@helion.kernel(static_shapes=True, autotune_effort="none")
def _container_fill(arg: tuple[torch.Tensor]):
    dst = arg[0]
    for t in hl.tile(dst.numel(), block_size=4):
        dst[t] = 1.0


@helion.kernel(static_shapes=True, autotune_effort="none")
def _container_update(arg):
    src, dims, outputs = arg
    assert dims[0] == src.size(0)
    dst = outputs["dst"][0]
    for t in hl.tile(src.size(0), block_size=4):
        hl.store(tensor=dst, index=[t], value=src[t] + 1.0)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _container_result(src, outputs, fresh: hl.constexpr):
    dst = outputs[0]
    other = torch.empty_like(src)
    for t in hl.tile(src.size(0), block_size=4):
        dst[t] = src[t] + 1.0
        other[t] = src[t] + 2.0
    return other if fresh else dst


def _check_container_writes(device: str, backend: str) -> None:
    def fill(out):
        _container_fill((out,))
        return out.clone()

    def update(src, out):
        _container_update((src, [4], {"dst": [out]}))
        return out.clone()

    def drop(src, out):
        _container_result(src, [out], True)
        return out.clone()

    def keep(src, out):
        return _container_result(src, [out], False)

    # These kernels declare static_shapes=True. The strided output
    # and later aliasing calls can trigger automatic stride dynamism.
    for fn in (fill, update, drop, keep):
        remove_from_cache(fn)
    src = torch.arange(4, dtype=torch.float32, device=device)
    dst = torch.zeros_like(src)
    got = torch.compile(fill, backend=backend, fullgraph=True, dynamic=False)(dst)
    torch.testing.assert_close(got, torch.ones_like(src))
    torch.testing.assert_close(dst, got)

    run = torch.compile(update, backend=backend, fullgraph=True, dynamic=False)
    backing = torch.full((8,), -5.0, device=device)
    view = backing[::2]
    torch.testing.assert_close(run(src, view), src + 1)
    torch.testing.assert_close(view, src + 1)
    torch.testing.assert_close(backing[1::2], torch.full_like(src, -5))
    repeated = src.clone()
    torch.testing.assert_close(run(repeated, repeated), src + 1)
    torch.testing.assert_close(repeated, src + 1)
    overlap = torch.arange(5, dtype=src.dtype, device=device)
    before = overlap.clone()
    with pytest.raises(RuntimeError, match="storage|overlap"):
        run(overlap[:-1], overlap[1:])
    torch.testing.assert_close(overlap, before)

    torch.testing.assert_close(
        torch.compile(drop, backend=backend, fullgraph=True, dynamic=False)(src, dst),
        src + 1,
    )
    torch.testing.assert_close(dst, src + 1)
    dst.zero_()
    assert (
        torch.compile(keep, backend=backend, fullgraph=True, dynamic=False)(src, dst)
        is dst
    )
    torch.testing.assert_close(dst, src + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_container_writes_reach_aot(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.ones(4)
        assert infer_output_spec(_container_fill, ((x,),))["mutated_inputs"] == [
            "arg.0"
        ]
        spec = infer_output_spec(_container_update, ((x, [4], {"dst": [x.clone()]}),))
        assert spec["mutated_inputs"] == ["arg.2"]
        _check_container_writes("cpu", "aot_eager")


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
def test_container_symbolic_tile_extent(monkeypatch) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def add_one(arg):
        x, n = arg
        out = x.new_empty([n])
        for t in hl.tile(n, block_size=4):
            out[t] = x[t] + 1
        return out

    def step(x):
        return add_one((x, x.size(0)))

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        run = torch.compile(step, backend="aot_eager", fullgraph=True, dynamic=True)
        for n in (5, 9, 5):
            x = torch.arange(n, dtype=torch.float32)
            torch.testing.assert_close(run(x), x + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
def test_nested_scalar_guards_preserve_dynamic_tensor_shapes(monkeypatch) -> None:
    from helion._compiler._dynamo.higher_order_ops import helion_kernel_wrapper_mutation

    class Update(NamedTuple):
        extent: int
        dst: torch.Tensor

    @helion.kernel(static_shapes=False, autotune_effort="none")
    def write(arg):
        update = arg["updates"][0]
        dst = update.dst
        for t in hl.tile(update.extent, block_size=4):
            dst[t] = 1
        return dst, dst.size(0) + 1

    def step(x, count):
        return write(arg={"updates": [Update(count, x)]})

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        counter = CompileCounterWithBackend("aot_eager")
        run = torch.compile(step, backend=counter, fullgraph=True, dynamic=True)
        for n, count in ((6, 3), (9, 3), (9, 5)):
            x = torch.zeros(n)
            dst, size = run(x, count)
            assert dst is x
            assert size == n + 1
            expected = torch.zeros_like(x)
            expected[:count] = 1
            torch.testing.assert_close(x, expected)
        # Only the explicit scalar changes the graph. The tensor keeps its
        # original position among all leaves, including the guarded ones.
        for gm, count in zip(counter.graphs, (3, 5), strict=True):
            (hop,) = gm.graph.find_nodes(
                op="call_function", target=helion_kernel_wrapper_mutation
            )
            assert hop.kwargs["constant_args"]["arg.0"] == count
            assert set(hop.kwargs["tensor_args"]) == {"arg.1"}


def test_container_alias_rebinds_once_for_undefined_placeholder() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    @helion.kernel(static_shapes=False, autotune_effort="none")
    def write(items):
        dst = items[0]
        for t in hl.tile(dst.size(0), block_size=4):
            dst[t] = 1
        return dst, 128 // (dst.size(0) - 64)

    # A guard on the whole slice need not make the original length a
    # constant. Both the rebind and a second capture must see the same
    # literal, even though the input remains symbolic in the outer graph.
    shapes = ShapeEnv()
    base = torch.zeros(17)
    with FakeTensorMode(shape_env=shapes) as mode:
        dst = mode.from_tensor(base, static_shapes=False)[::2]
    with cpu_render_target():
        layouts = {}
        first = infer_output_spec(write, ((dst,),), bound_layouts=layouts)
        assert layouts[id(dst)][0] == (9,)
        assert first["direct_aliases"] == {0: "items.0"}
        assert first["mutated_inputs"] == ["items.0"]
        assert first["leaf_specs"][1]["scalar_value"] == 128 // (9 - 64)
        guards = tuple(shapes.guards)
        assert infer_output_spec(write, ((dst,),)) == first
        assert tuple(shapes.guards) == guards


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
def test_container_alias_guards_host_choice_of_count(monkeypatch) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def write(items):
        dst = items[0]
        for t in hl.tile(dst.size(0), block_size=4):
            dst[t] = dst[t] + 1
        return dst, min(dst.size(0), 128) + 1

    def step(x):
        return write((x,))

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        counter = CompileCounterWithBackend(_inspect_schedule(lambda graph: None))
        run = torch.compile(step, backend=counter, fullgraph=True, dynamic=True)
        for n in (8, 11, 130, 9):
            x = torch.zeros(n)
            dst, count = run(x)
            assert dst is x
            assert count == min(n, 128) + 1
            torch.testing.assert_close(x, torch.ones_like(x))
        assert counter.frame_count == 2


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
def test_symbolic_scalar_only_options(monkeypatch) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def scale(x, options):
        factor, increase = options
        out = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            out[t] = x[t] * factor + increase
        return out

    def step(x):
        return scale(x, [x.size(0) / 2, x.size(0) > 6])

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        run = torch.compile(step, backend="aot_eager", fullgraph=True, dynamic=True)
        for n in (5, 9):
            x = torch.arange(n, dtype=torch.float32)
            torch.testing.assert_close(run(x), x * (n / 2) + (n > 6))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_container_write_with_layout_observation(monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(items, method: hl.constexpr):
        dst = items[0]
        for t in hl.tile(dst.numel(), block_size=4):
            if method == "attribute":
                dst[t] = dst.stride(0)
            elif method == "getattr":
                dst[t] = getattr(dst, "stride")(0)  # noqa: B009
            else:
                dst[t] = torch.ops.aten.sym_stride.int(dst, 0)

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def snapshot(items):
        dst = items[0]
        before = dst.contiguous()
        for t in hl.tile(dst.numel(), block_size=4):
            dst[t] = 1.0
        return before.clone()

    def run(dst, method):
        write((dst,), method)
        return dst.clone()

    def take_snapshot(dst):
        return snapshot((dst,))

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        call = torch.compile(run, backend="aot_eager", fullgraph=True)
        for method in ("attribute", "getattr", "aten"):
            backing = torch.zeros(8)
            got = call(backing[::2], method)
            torch.testing.assert_close(got, torch.full((4,), 2.0))
            torch.testing.assert_close(backing[::2], got)
            assert torch.count_nonzero(backing[1::2]) == 0
        dst = torch.zeros(8)[::2]
        got = torch.compile(take_snapshot, backend="aot_eager", fullgraph=True)(dst)
        torch.testing.assert_close(got, torch.zeros(4))
        torch.testing.assert_close(dst, torch.ones(4))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_container_write_preserves_returned_input_identity(monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def read_only(items):
        src, dst = items
        for t in hl.tile(src.numel(), block_size=4):
            dst[t] = src[t]
        return src

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def selected(src, items, fresh: bool, dims=[4]):  # noqa: B006
        dst = items[0]
        other = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            dst[t] = src[t] + 1.0
            other[t] = src[t] + 2.0
        return other if fresh else dst

    def keep(src, dst):
        return read_only((src, dst))

    def select(src, dst):
        return selected(src, [dst], False)

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        expanded = torch.ones(1).expand(4)
        out = torch.zeros(4)
        assert (
            torch.compile(keep, backend="aot_eager", fullgraph=True)(expanded, out)
            is expanded
        )
        torch.testing.assert_close(out, expanded)
        src = torch.arange(4.0)
        assert (
            torch.compile(select, backend="aot_eager", fullgraph=True)(src, out) is out
        )
        torch.testing.assert_close(out, src + 1)


_absolute_view = torch.as_strided


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_container_fallback_preserves_live_writes(monkeypatch) -> None:
    held = torch.ones(4)

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(items, src=held):
        dst = items[0]
        for t in hl.tile(dst.numel(), block_size=4):
            dst[t] = src[t] + 1
        return dst

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def snapshot(items):
        dst = items[0]
        before = _absolute_view(dst, (1,), (1,), 0).clone()
        for t in hl.tile(dst.numel(), block_size=4):
            dst[t] = 1.0
        return before

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def scatter(items, src):
        dst = items[0]
        before = dst.as_strided_scatter(src, (1,), (1,), 0).clone()
        for t in hl.tile(dst.numel(), block_size=4):
            dst[t] = 1.0
        return before

    def spread(dst, src):
        return scatter((dst,), src)

    def defaulted(dst):
        return write((dst,))

    def take(dst):
        return snapshot((dst,))

    def take_private(dst):
        y = dst.clone()
        return snapshot((y[1:],)), y

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        dst = torch.zeros(4)
        actual = torch.compile(defaulted, backend="aot_eager", fullgraph=True)(dst)
        torch.testing.assert_close(actual, torch.full_like(dst, 2))
        torch.testing.assert_close(dst, actual)
        backing = torch.arange(5.0)
        actual = torch.compile(take, backend="aot_eager", fullgraph=True)(backing[1:])
        torch.testing.assert_close(actual, torch.zeros(1))
        torch.testing.assert_close(backing[1:], torch.ones(4))
        original = torch.arange(5.0)
        before, after = torch.compile(
            take_private, backend="aot_eager", fullgraph=True
        )(original)
        torch.testing.assert_close(before, torch.zeros(1))
        torch.testing.assert_close(after, torch.tensor([0.0, 1, 1, 1, 1]))
        torch.testing.assert_close(original, torch.arange(5.0))
        backing = torch.arange(5.0)
        actual = torch.compile(spread, backend="aot_eager", fullgraph=True)(
            backing[1:], torch.tensor([9.0])
        )
        torch.testing.assert_close(actual, torch.arange(1.0, 5.0))
        torch.testing.assert_close(backing[1:], torch.ones(4))


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "method", ["method", "view", "out", "descriptor", "relu", "schema"]
)
def test_indirect_host_write_survives_a_discarded_result(monkeypatch, method):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(dst, src, stop: int, use_method: hl.constexpr):
        if use_method == "method":
            getattr(dst, "copy_")(src)  # noqa: B009
        elif use_method == "out":
            torch.add(src, 1, out=dst)
        elif use_method == "descriptor":
            torch.Tensor.add_(dst, 1)
        elif use_method == "relu":
            torch.nn.functional.relu(dst, inplace=True)
        elif use_method == "schema":
            torch.ops.aten.add_.Tensor(dst, src)
        else:
            view = dst[slice(1, stop)]
            view[:] = 7.0
        out = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            out[t] = src[t]
        return out

    def call(dst, src):
        write(dst, src, 3, method)
        return dst + 1

    use_triton_cpu_interpreter(monkeypatch)
    dst = torch.full((4,), -1.0)
    src = torch.arange(4.0)
    expected = {
        "method": src,
        "out": src + 1,
        "descriptor": dst + 1,
        "schema": dst + src,
        "relu": dst.relu(),
        "view": torch.tensor([-1.0, 7.0, 7.0, -1.0]),
    }[method]
    with cpu_render_target():
        assert (
            "dst" in infer_output_spec(write, (dst, src, 3, method))["mutated_inputs"]
        )
        result = torch.compile(call, backend="aot_eager", fullgraph=True)(dst, src)
        torch.testing.assert_close(dst, expected)
        torch.testing.assert_close(result, expected + 1)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _store_beside_computed_destination(ptrs, template, x, dst, i: int):
    coords = ((0,), (1,))
    v = dst[coords[i]].reshape(-1)
    out = torch.zeros_like(x)
    for tile in hl.tile(template.size(0), block_size=4):
        tensors = hl.stacktensor_like(template, ptrs[:])
        tensors[tile] = x[tile][None, :]
        out[tile] = x[tile]
        v[tile] = x[tile]
    return out


def test_stack_store_keeps_the_owner_of_a_computed_destination():
    args = (
        torch.zeros(3, dtype=torch.uint64),
        torch.zeros(8),
        torch.zeros(8),
        torch.zeros(2, 2, 4),
        1,
    )
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        spec = infer_output_spec(_store_beside_computed_destination, args)
        assert spec["mutated_inputs"] == ["dst"]
        assert spec[_PRESERVE_VIEW_LAYOUT]
        assert not spec.get(_EFFECTFUL)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
@pytest.mark.parametrize("backend", ["aot_eager", "inductor_schedule"])
def test_stack_store_preserves_computed_destination_layout(monkeypatch, backend):
    from helion._compiler._dynamo.higher_order_ops import (
        helion_kernel_wrapper_functional,
    )

    def step(ptrs, template, x, dst):
        return _store_beside_computed_destination(ptrs, template, x, dst, 1)

    def check(graph):
        (hop,) = graph.module.graph.find_nodes(
            op="call_function", target=helion_kernel_wrapper_functional
        )
        assert hop.meta["val"][1]["dst"].stride() == dst.stride()
        (launch,) = [
            template
            for node in graph.scheduler.nodes
            if (template := node.get_template_node()) is not None
        ]
        assert tuple(launch._named_inputs["dst"].get_stride()) == dst.stride()

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        if backend == "inductor_schedule":
            backend = _inspect_schedule(check)
        run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
        x = torch.arange(1.0, 9.0)
        members = torch.zeros(2, 8)
        ptrs = torch.tensor([row.data_ptr() for row in members], dtype=torch.uint64)
        for dst in (torch.zeros(2, 2, 4), torch.zeros(2, 2, 5)[:, :, :4]):
            members.zero_()
            expected = torch.zeros_like(dst)
            # A padded row flattens to a copy. A contiguous clone would
            # turn it into a view and wrongly publish the device store.
            if dst.is_contiguous():
                expected[1] = x.view(2, 4)
            torch.testing.assert_close(run(ptrs, torch.empty_like(x), x, dst), x)
            torch.testing.assert_close(members, x.expand_as(members))
            torch.testing.assert_close(dst, expected)


@pytest.mark.parametrize("local", [True, False])
def test_constant_slice_keeps_its_output_size(local):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def part(x, n: int, use_local: hl.constexpr):
        stop = 3
        if use_local:
            view = x[slice(1, stop)]
        else:
            view = x[slice(1, n)]
        out = torch.empty(view.size(0), device=x.device)
        for t in hl.tile(view.size(0), block_size=2):
            out[t] = view[t]
        return out

    with cpu_render_target():
        spec = infer_output_spec(part, (torch.arange(4.0), 3, local))
        assert spec["leaf_specs"][0]["shape"] == [2]


@pytest.mark.parametrize("tuple_index", [True, False])
def test_tuple_tensor_index_keeps_its_input_extent(tuple_index):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def part(x, idx, use_tuple: hl.constexpr):
        count = idx.numel()
        assert count == idx.shape[0]
        m, n = x.shape
        scratch = torch.empty((m, n), device=x.device)
        if use_tuple:
            view = x[idx, :]
        else:
            view = x[idx]
        assert count == view.size(0)
        out = torch.empty(view.size(0), device=x.device)
        for t in hl.tile(view.size(0), block_size=2):
            out[t] = scratch.size(1)
        return out

    with cpu_render_target():
        spec = infer_output_spec(
            part, (torch.empty(4, 8), torch.arange(2), tuple_index)
        )
        assert spec["leaf_specs"][0]["shape"] == [2]


@pytest.mark.parametrize("form", ["tuple", "size", "shape"])
def test_typed_host_index_keeps_the_tensor_extent(form):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def part(x, kind: hl.constexpr):
        if kind == "tuple":
            view = x[slice(1, 3), :]
        elif kind == "size":
            view = x[x.size(0) - 1, :]
        else:
            rows, cols = x.shape
            view = x[rows - 1, :]
        out = torch.empty(view.size(0), device=x.device)
        for t in hl.tile(view.size(0), block_size=2):
            out[t] = 1
        return out

    with cpu_render_target():
        spec = infer_output_spec(part, (torch.zeros(4, 8), form))
        assert spec["leaf_specs"][0]["shape"] == [8 if form in ("shape", "size") else 2]


def _conditional_copy(src, dst):
    if src.storage_offset() != 0:
        torch.add(src, 1, out=dst)


def _conditional_fill(offset, fill):
    if offset() != 0:
        fill(7)


class _Copy:
    @classmethod
    def conditional(cls, src, dst):
        _conditional_copy(src, dst)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("method", ["bound", "function", "arguments", "getattr"])
def test_opaque_helper_may_write_only_on_reuse(monkeypatch, method):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def copy(src, dst, kind: hl.constexpr):
        if kind == "arguments":
            _conditional_fill(src.storage_offset, dst.fill_)
        elif kind == "getattr":
            offset = getattr(src, "storage_offset")  # noqa: B009
            _conditional_fill(offset, getattr(dst, "fill_"))  # noqa: B009
        elif kind == "bound":
            _Copy.conditional(src, dst)
        else:
            _conditional_copy(src, dst)
        out = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            out[t] = src[t]
        return out

    def call(src, dst):
        copy(src, dst, method)
        return dst + 1

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        dst = torch.zeros(4)
        src = torch.arange(5.0)[1:]
        assert "dst" in infer_output_spec(copy, (src, dst, method))["mutated_inputs"]
        result = torch.compile(call, backend="aot_eager", fullgraph=True)(src, dst)
        expected = (
            torch.full_like(dst, 7) if method in ("arguments", "getattr") else src + 1
        )
        torch.testing.assert_close(dst, expected)
        torch.testing.assert_close(result, expected + 1)


def _at_zero(x):
    return x.storage_offset() == 0


def _not_at_zero(x):
    return x.storage_offset() != 0


@pytest.mark.parametrize("helper", ["helper", "direct", "augment"])
def test_offset_selected_result_stride_requires_a_guard(helper):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def layout(x, opaque: hl.constexpr):
        a = torch.empty_strided((1, 4), (8, 1), device=x.device)
        b = torch.empty((1, 4), device=x.device)
        for t in hl.tile(4, block_size=4):
            a[0, t] = x[t]
            b[0, t] = x[t]
        if opaque == "helper":
            at_zero = _at_zero(x)
        elif opaque == "augment":
            off = 0
            off += x.storage_offset()
            at_zero = off == 0
        else:
            at_zero = x.storage_offset() == 0
        return a if at_zero else b

    with (
        cpu_render_target(),
        pytest.raises(RuntimeError, match="selected by storage offset"),
    ):
        infer_output_spec(layout, (torch.arange(5.0)[1:], helper))


def test_integer_helper_preserves_padded_result():
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def layout(x):
        m, n = x.shape
        out = torch.empty_strided(
            (m, n), (helion.next_power_of_2(n), 1), device=x.device
        )
        for t in hl.tile(m, block_size=4):
            out[t, 0] = x[t, 0]
        return out

    with cpu_render_target():
        spec = infer_output_spec(layout, (torch.arange(24.0).reshape(4, 6),))
        assert spec["leaf_specs"][0]["stride"] == [8, 1]


def _identity(value):
    return value


def test_integer_call_does_not_inherit_another_calls_tensor_operands():
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def layout(x):
        v = _identity(x)
        out = torch.empty_strided((2, 4), (_identity(8), 1), device=x.device)
        for t in hl.tile(4, block_size=4):
            out[0, t] = v[t]
        return out

    with cpu_render_target():
        spec = infer_output_spec(layout, (torch.arange(4.0),))
        assert spec["leaf_specs"][0]["stride"] == [8, 1]


def test_unrelated_offset_assertion_keeps_strided_result():
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def layout(x):
        assert x.storage_offset() == 0
        a = torch.empty_strided((1, 4), (8, 1), device=x.device)
        for t in hl.tile(4, block_size=4):
            a[0, t] = x[t]
        pair = (a, x.storage_offset())
        return [{"pair": pair}]

    with cpu_render_target():
        spec = infer_output_spec(layout, (torch.arange(4.0),))
        assert spec["leaf_specs"][0]["stride"] == [8, 1]


@skipUnlessBackends(["triton"])
def test_container_capture_unproven_effects() -> None:
    held = torch.zeros(4)

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(items, src=held):
        dst = items[0]
        for t in hl.tile(dst.numel(), block_size=4):
            dst[t] = 1.0
        return src.clone()

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def host_write(items):
        src = items[0][0]
        src.zero_()
        out = torch.empty_like(src)
        for t in hl.tile(out.numel(), block_size=4):
            out[t] = 1.0
        return out

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def host_assignment(items):
        src = items[0][0]
        src[0] = 7.0
        out = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            out[t] = 1.0
        return out

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def offset_selects_dtype(items):
        src = items[0][0]
        a = torch.empty_like(src)
        b = torch.empty_like(src, dtype=torch.int32)
        for t in hl.tile(src.numel(), block_size=4):
            a[t] = src[t] + 1
            b[t] = src[t].int() + 2
        return a, (a if src.storage_offset() == 0 else b)

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def return_default(items, fallback=(held,)):
        x = items[0]
        dst = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            dst[t] = x[t] + 1
        return fallback[0]

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def unmodeled(items):
        x = items[0][0]
        dst = torch.empty_like(x)
        off = x.storage_offset()
        for t in hl.tile(x.numel(), block_size=4):
            dst[t] = x[t] + off + 1
        return dst, x

    with cpu_render_target():
        # A default argument is not among the operands that can be guarded.
        spec = infer_output_spec(update, ((held,), held), supplied={"items"})
        assert spec["mutated_inputs"] == ["items.0"]
        assert spec[_EFFECTFUL]
        spec = infer_output_spec(
            return_default, ((held.clone(),), (held,)), supplied={"items"}
        )
        assert spec["direct_aliases"] == {}
        for kernel in (host_write, host_assignment, unmodeled, offset_selects_dtype):
            with pytest.raises(RuntimeError, match="unproven destination"):
                infer_output_spec(kernel, (([torch.arange(5.0)[1:]],),))


@pytest.mark.cuda
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_container_writes_reach_inductor() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    _check_container_writes(DEVICE, "inductor")
    _check_conditional_writes(DEVICE, "inductor")
    _check_computed_host_subscript_write(DEVICE, "inductor")
    _check_selected_reshape_write(DEVICE, "inductor")
    _check_runtime_result(DEVICE, "inductor")
    _check_read_order(DEVICE, "inductor")
    _check_input_views(DEVICE, "inductor")
    _check_input_views(DEVICE, "inductor", "chain")
    _check_input_views(DEVICE, "inductor", "nested")
    with pytest.raises(BackendCompilerFailed, match="would copy a misaligned input"):
        _check_input_views(DEVICE, "inductor", "wrapped")


def _check_conditional_writes(device: str, backend: str) -> None:
    held = torch.zeros(4, device=device)

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(x, fresh: bool, fallback=(held,)):
        out = torch.empty_like(x) if fresh else fallback[0]
        for t in hl.tile(4, block_size=4):
            out[t] = x[t] + 1
        return out

    def step(x, fresh):
        before = held + 1
        write(x, fresh)
        return before * 2, held + 1

    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    x = torch.arange(4, dtype=torch.float32, device=device)
    for fresh in (True, False):
        held.zero_()
        before, after = run(x, fresh)
        torch.testing.assert_close(before, torch.full_like(x, 2))
        torch.testing.assert_close(held, torch.zeros_like(x) if fresh else x + 1)
        torch.testing.assert_close(after, held + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_host_choice_of_default_container_destination(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_conditional_writes("cpu", "aot_eager")


def _check_computed_host_subscript_write(device: str, backend: str) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(x, i: int):
        coords = ((0,), (1,))
        row = x[coords[i]]
        for t in hl.tile(row.numel(), block_size=4):
            row[t] = 1.0

    def step(x, i):
        write(x, i)
        return x.clone()

    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    for i in (1, 0):
        x = torch.zeros(2, 4, device=device)
        expected = x.clone()
        expected[i] = 1
        torch.testing.assert_close(run(x, i), expected)
        torch.testing.assert_close(x, expected)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_computed_host_subscript_write_reaches_aot(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_computed_host_subscript_write("cpu", "aot_eager")


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
def test_nested_write_rebuilds_compound_results(monkeypatch) -> None:
    from torch._higher_order_ops.wrap import wrap

    @helion.kernel(static_shapes=False, autotune_effort="none")
    def write(x, i: int):
        coords = ((0,), (1,))
        row = x[coords[i]]
        n = x.size(1)
        out = x.new_empty([n // 2])
        for t in hl.tile(out.size(0), block_size=4):
            value = row[t] + 1
            row[t] = value
            out[t] = value
        return out, n + 1

    def update(x):
        out, count = write(x, 1)
        return out + count

    def step(x, peer):
        before = peer + 1
        out = wrap(update, x)
        return before, out, peer + 2

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        counter = CompileCounterWithBackend("aot_eager")
        run = torch.compile(step, backend=counter, fullgraph=True, dynamic=True)
        for n in (8, 13):
            x = torch.zeros(2, n)
            before, out, after = run(x, x[1])
            expected = torch.zeros_like(x)
            expected[1, : n // 2] = 1
            torch.testing.assert_close(x, expected)
            torch.testing.assert_close(before, torch.ones(n))
            torch.testing.assert_close(out, torch.full((n // 2,), n + 2.0))
            torch.testing.assert_close(after, expected[1] + 2)
        assert counter.frame_count == 1


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_computed_host_subscript_reshape_write_reaches_aot(monkeypatch) -> None:
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(x, src, i: int):
        coords = ((0,), (1,))
        row = x[coords[i]]
        dst = row.reshape(-1)[1::2]
        for t in hl.tile(dst.numel(), block_size=4):
            # This direct write already puts x in the mutation record.
            x[0, 0, t] = -1.0
            hl.store(tensor=dst, index=[t], value=src[t])

    def step(x, src):
        write(x, src, 1)
        return x.clone()

    def check(graph):
        (launch,) = [
            buf
            for node in graph.scheduler.nodes
            if isinstance(buf := node.get_template_node(), HelionTemplateBuffer)
        ]
        (mutation,) = launch.mutation_outputs
        (target,) = mutation.get_mutation_names()
        assert target == launch._named_inputs["x"].get_name()

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        src = torch.arange(1.0, 5.0)
        run = torch.compile(
            step, backend=_inspect_schedule(check), fullgraph=True, dynamic=False
        )
        # Flattening a padded row copies it. Cloning x first would compact
        # the input and mistakenly publish the write to the caller.
        for x in (torch.zeros(2, 2, 4), torch.zeros(2, 2, 5)[:, :, :4]):
            expected = torch.zeros_like(x)
            expected[0, 0] = -1
            if x.is_contiguous():
                expected[1, :, 1::2] = src.view(2, 2)
            torch.testing.assert_close(run(x, src), expected)
            torch.testing.assert_close(x, expected)
        spec = infer_output_spec(write, (x, src, 1))
        assert spec["mutated_inputs"] == ["x"]
        assert spec[_EFFECTFUL]


def _first(record):
    return record[0] + 1


@helion.kernel(static_shapes=True, autotune_effort="none")
def _write_selected_reshape(x, p: int):
    dims = min((3, 2, p), (2, 3, 0), key=_first)[:2]
    dst = x.reshape(dims)
    for t in hl.tile(dst.size(0)):
        dst[t, :] = 1


def test_selected_reshape_write_tracks_receiver() -> None:
    # The first candidate would copy the transpose. The selected
    # (2, 3) leaves the write visible through x.
    with cpu_render_target():
        x = torch.zeros(3, 2).t()
        spec = infer_output_spec(_write_selected_reshape, (x, 4))
        assert spec["mutated_inputs"] == ["x"]
        assert spec[_EFFECTFUL]
        assert _writes_through_a_view(_write_selected_reshape, (x, 4))


def _check_selected_reshape_write(device, backend) -> None:
    def step(x, p):
        _write_selected_reshape(x, p)
        return x.clone()

    x = torch.zeros(3, 2, device=device).t()
    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(run(x, 4), torch.ones_like(x))
    torch.testing.assert_close(x, torch.ones_like(x))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_selected_reshape_write_reaches_aot(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_selected_reshape_write("cpu", "aot_eager")


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_selected_reshape_write_reuses_shape_choice(monkeypatch) -> None:
    @helion.kernel(static_shapes=False, autotune_effort="none")
    def write(x, p: int):
        m, n = x.shape
        dims = min((m, n, m), (p, m, n), key=_first)[1:]
        dst = torch.reshape(x, dims)
        for t in hl.tile(dst.size(0)):
            dst[t, :] = 1

    def step(x, p):
        write(x, p)
        return x.clone()

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        counter = CompileCounterWithBackend("aot_eager")
        run = torch.compile(step, backend=counter, fullgraph=True, dynamic=True)
        for m, n in ((2, 3), (5, 7), (3, 6)):
            x = torch.zeros(n, m).t()
            expected = torch.ones_like(x) if m > 4 else torch.zeros_like(x)
            torch.testing.assert_close(run(x, 4), expected)
            torch.testing.assert_close(x, expected)
        assert counter.frame_count == 1
        # A new selection key must not reuse the previous guarded value.
        x = torch.zeros(6, 3).t()
        torch.testing.assert_close(run(x, 2), torch.ones_like(x))
        torch.testing.assert_close(x, torch.ones_like(x))


def test_computed_host_subscript_tracks_possible_bases_until_a_clone() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(a, b, choose: bool, i: int, copy: hl.constexpr):
        coords = ((0,), (1,))
        base = a if choose else b
        row = base[coords[i]]
        dst = row.clone() if copy else row
        view = dst[::2]
        for t in hl.tile(view.numel(), block_size=4):
            view[t] = 1.0

    with cpu_render_target():
        args = (torch.zeros(2, 8), torch.zeros(2, 8), True, 1)
        bound = cpu_bind(write, (*args, False))
        row = bound.host_function.local_types["row"].fake_value
        assert bound.env.tensor_storage_provenance(row) is None
        assert bound.written_arg_indices((*args, False)) == {0, 1}
        spec = infer_output_spec(write, (*args, False))
        assert spec["mutated_inputs"] == ["a", "b"]
        assert spec[_EFFECTFUL]
        assert _writes_through_a_view(write, (*args, False))
        spec = infer_output_spec(write, (*args, True))
        assert spec["mutated_inputs"] == []
        assert _EFFECTFUL not in spec
        assert not _writes_through_a_view(write, (*args, True))


def test_reshape_of_selected_tensor_tracks_possible_owners() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(a, b, choose: bool):
        src = a if choose else b
        dst = src.reshape(-1)
        for t in hl.tile(dst.numel(), block_size=4):
            dst[t] = 1

    with cpu_render_target():
        args = (torch.zeros(4, 2).t(), torch.zeros(2, 4), True)
        spec = infer_output_spec(write, args)
        assert spec["mutated_inputs"] == ["a", "b"]
        assert spec[_EFFECTFUL]
        assert _writes_through_a_view(write, args)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_keyword_helper_writes_the_selected_view(monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def update(x, a, b, choose: bool):
        selected = a if choose else b
        view = selected[1::2]
        for tile in hl.tile(4, block_size=4):
            _put_by_keyword(view, tile, x[tile] + 3)

    def step(x, a, b, choose):
        update(x, a, b, choose)
        return a + b

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        run = torch.compile(step, backend="aot_eager", fullgraph=True)
        x = torch.arange(4.0)
        expected = torch.zeros(8)
        expected[1::2] = x + 3
        for choose in (False, True):
            a, b = torch.zeros(8), torch.zeros(8)
            torch.testing.assert_close(run(x, a, b, choose), expected)
            torch.testing.assert_close(a if choose else b, expected)
            torch.testing.assert_close(b if choose else a, torch.zeros_like(a))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _existing_runtime_result(items: tuple[torch.Tensor, ...], src: torch.Tensor):
    out = items[0]
    fresh = torch.empty_like(src)
    for t in hl.tile(out.numel(), block_size=4):
        hl.store(tensor=out, index=[t], value=src[t] + 1)
        fresh[t] = src[t] + 2
    return {"value": out if src.storage_offset() == 0 else fresh}


@helion.kernel(static_shapes=True, autotune_effort="none")
def _runtime_read_only_result(items: tuple[torch.Tensor, ...], src: torch.Tensor):
    out = items[0]
    fresh = torch.empty_like(src)
    for t in hl.tile(out.numel(), block_size=4):
        hl.store(tensor=out, index=[t], value=src[t] + 1)
        fresh[t] = src[t] + 2
    return src if src.storage_offset() == 0 else fresh


@skipUnlessBackends(["triton"])
def test_opaque_helper_does_not_pin_a_sampled_alias(monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(items, src):
        out = items[0]
        fresh = torch.empty_like(src)
        for t in hl.tile(out.numel(), block_size=4):
            hl.store(tensor=out, index=[t], value=src[t] + 1)
            fresh[t] = src[t] + 2
        return src if _at_zero(src) else fresh

    def select(dst, x):
        return choose((dst,), x)

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.arange(5.0)[1:]
        dst = torch.zeros_like(x)
        spec = infer_output_spec(choose, ((dst,), x))
        assert spec["direct_aliases"] == {}
        actual = torch.compile(select, backend="aot_eager", fullgraph=True)(dst, x)
        torch.testing.assert_close(actual, x + 2)
        torch.testing.assert_close(dst, x + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_direct_store_does_not_pin_a_sampled_alias(monkeypatch):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(src):
        fresh = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            value = src[t]
            src[t] = value + 1
            fresh[t] = value + 2
        return (src if _at_zero(src) else fresh), (fresh if _at_zero(src) else src)

    def call(src):
        a, b = choose(src)
        return a, b, a.stride(0), b.stride(0)

    def check(graph):
        # AOT may also return an effect token.
        assert (
            tuple(
                v.get_stride()[0]
                for v in graph.graph_outputs
                if tuple(v.get_size()) == (4,)
            )
            == expected_strides
        )

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        counter = CompileCounterWithBackend(_inspect_schedule(check))
        run = torch.compile(call, backend=counter, fullgraph=True, dynamic=False)
        for src in (
            torch.arange(5.0)[1:],
            torch.arange(9.0)[1::2],
            torch.arange(11.0)[3::2],
            torch.arange(8.0)[::2],
        ):
            before = src.clone()
            expected_strides = (
                (src.stride(0), 1) if _at_zero(src) else (1, src.stride(0))
            )
            a, b, sa, sb = run(src)
            torch.testing.assert_close(src, before + 1)
            torch.testing.assert_close(
                (a, b) if _at_zero(src) else (b, a), (before + 1, before + 2)
            )
            assert (a if _at_zero(src) else b) is src
            assert (sa, sb) == (a.stride(0), b.stride(0)) == expected_strides
        # Both strided slices at nonzero offsets share a graph.
        assert counter.frame_count == 3

        # The wrapper reads the helper at runtime. Even the same function
        # object can have the opposite meaning on the next call.
        monkeypatch.setattr(_at_zero, "__code__", _not_at_zero.__code__)
        src = torch.arange(8.0)[::2]
        expected_strides = (1, 2)
        a, b, sa, sb = run(src)
        assert b is src
        assert (sa, sb) == (a.stride(0), b.stride(0)) == expected_strides
        assert counter.frame_count == 4


def _same_offset(x, y):
    return x.storage_offset() == y.storage_offset()


def _either_at_zero(src, other):
    return other.storage_offset() == 0 or src.storage_offset() == 0


def _either_at_zero_if_int(src, other):
    off = other.storage_offset()
    return (type(off) is int and off == 0) or src.storage_offset() == 0


def _same_object_or_at_zero(src, other):
    return other is src or src.storage_offset() == 0


def _at_zero_or_three(src, other):
    return src.storage_offset() == 3 or src.storage_offset() == 0


def _at_zero_or_not_a_view(src, other):
    return not other._is_view() or src.storage_offset() == 0


@pytest.mark.parametrize(
    "condition, start, other_kind",
    [
        (_same_offset, 0, "shifted"),
        (_either_at_zero, 1, "base"),
        (_either_at_zero_if_int, 1, "base"),
        (_same_object_or_at_zero, 1, "same"),
        (_at_zero_or_three, 3, "base"),
        (_at_zero_or_not_a_view, 1, "base"),
    ],
)
def test_result_stride_cannot_be_guarded_by_just_the_alias_offset(
    condition, start, other_kind
):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(src, other, predicate: hl.constexpr):
        fresh = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            value = src[t]
            src[t] = value + 1
            fresh[t] = value + 2
        return src if predicate(src, other) else fresh

    src = torch.arange(start + 8, dtype=torch.float32)[start::2]
    other = {"shifted": torch.arange(5.0)[1:], "base": torch.arange(4.0), "same": src}[
        other_kind
    ]
    with (
        cpu_render_target(),
        pytest.raises(RuntimeError, match="Cannot capture nonstandard strides"),
    ):
        infer_output_spec(choose, (src, other, condition))


def _at_zero_or_one_if_int(src):
    off = src.storage_offset()
    return (type(off) is int and off == 1) or off == 0


def test_single_argument_offset_helper_can_short_circuit_on_type():
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(src):
        fresh = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            fresh[t] = src[t] + 1
        return src if _at_zero_or_one_if_int(src) else fresh

    with (
        cpu_render_target(),
        pytest.raises(RuntimeError, match="Cannot capture nonstandard strides"),
    ):
        infer_output_spec(choose, (torch.arange(9.0)[1::2],))


def _reset_offset(src):
    src.as_strided_(src.shape, src.stride(), 0)


@pytest.mark.parametrize("helper", ["direct", "helper", "skipped", "skipped_helper"])
def test_result_offset_guard_requires_unmodified_input_offset(helper):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(src, indirect: hl.constexpr):
        if indirect == "helper":
            _reset_offset(src)
        elif indirect == "direct":
            src.as_strided_(src.shape, src.stride(), 0)
        elif src.storage_offset() != 0:
            if indirect == "skipped":
                src.as_strided_(src.shape, src.stride(), 0)
            else:
                _reset_offset(src)
        fresh = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            fresh[t] = src[t] + 1
        return src if src.storage_offset() == 0 else fresh

    with (
        cpu_render_target(),
        pytest.raises(RuntimeError, match="Cannot capture nonstandard strides"),
    ):
        infer_output_spec(choose, (torch.arange(9.0)[1::2], helper))


def _other_at_four(src, offset):
    return offset == 4 and src.storage_offset() == 0


def test_an_earlier_guard_cannot_prove_the_result_offset_test():
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(src, other):
        offset = other.storage_offset()
        # An earlier equality can replace a symbolic offset by 4 before
        # the helper tests it again.
        bool(offset == 4)
        fresh = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            fresh[t] = src[t] + 1
        return src if _other_at_four(src, offset) else fresh

    with (
        cpu_render_target(),
        pytest.raises(RuntimeError, match="Cannot capture nonstandard strides"),
    ):
        infer_output_spec(choose, (torch.arange(8.0)[::2], torch.arange(4.0)))


def test_independent_offset_tests_keep_their_own_stride_guards():
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(src, other):
        # Neither the decision inside this helper nor the view check
        # selects a result. Only the two zero tests need guards.
        assert _either_at_zero(src, other) or other._is_view()
        fresh = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            fresh[t] = src[t] + other[t]
        return (
            src if _at_zero(src) else fresh,
            fresh if other.storage_offset() != 0 else other,
        )

    with cpu_render_target():
        spec = infer_output_spec(
            choose, (torch.arange(9.0)[1::2], torch.arange(12.0)[::3])
        )
        assert spec[_RESULT_OFFSET_GUARDS] == {0: ("src", False), 1: ("other", True)}
        assert [leaf["stride"] for leaf in spec["leaf_specs"]] == [[1], [3]]


def test_result_offset_guard_accepts_generated_rank_checks():
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def choose(src):
        indices = [0, 1]
        rows = src[indices]
        fresh = torch.empty_like(src)
        for t in hl.tile(src.numel(), block_size=4):
            fresh[t] = src[t] + rows[0]
        return src if src.storage_offset() == 0 else fresh

    with cpu_render_target():
        spec = infer_output_spec(choose, (torch.arange(9.0)[1::2],))
        assert spec[_RESULT_OFFSET_GUARDS] == {0: ("src", False)}
        assert spec["leaf_specs"][0]["stride"] == [1]


def _inspect_schedule(inspect_graph, *, execute=True, optimize=False):
    """Run Inductor's scheduler on CPU and optionally execute the AOT graph."""
    from torch._guards import detect_fake_mode
    from torch._inductor.debug import DebugContext
    from torch._inductor.graph import GraphLowering
    from torch._inductor.virtualized import V
    from torch.utils._python_dispatch import _disable_current_modes

    def forward_compiler(gm, examples):
        if optimize:
            from torch._functorch.compile_utils import fx_graph_cse
            from torch._inductor.fx_passes.joint_graph import (
                constant_fold_uniform_value,
            )
            from torch._inductor.fx_passes.post_grad import remove_noop_ops

            gm.graph = fx_graph_cse(gm.graph)
            constant_fold_uniform_value(gm)
            remove_noop_ops(gm.graph)
            gm.graph.lint()
            gm.recompile()
        # Keep the symbols of the AOT graph, as compile_fx does. A new
        # ShapeEnv renames tensor sizes but leaves scalar operands alone.
        fake_mode = detect_fake_mode(examples)
        assert fake_mode is not None
        graph = GraphLowering(
            gm, examples, shape_env=fake_mode.shape_env, is_inference=True
        )
        with (
            V.set_fake_mode(fake_mode),
            V.set_graph_handler(graph),
            DebugContext(),
            _disable_current_modes(),
        ):
            graph.run(*examples)
            graph.init_wrapper_code()
            graph._update_scheduler()
            inspect_graph(graph)
        if not execute:
            # The example pointer table used to inspect tuning isn't live.
            return make_boxed_func(
                lambda *args: [torch.zeros(()) for _ in graph.graph_outputs]
            )
        return make_boxed_func(gm.forward)

    return aot_autograd(fw_compiler=forward_compiler)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
@pytest.mark.parametrize("given", [False, True])
def test_synthetic_pointer_tables_never_reach_a_tuner(monkeypatch, given) -> None:
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer
    from helion._compiler._inductor.template_buffer import _FusionMetadata
    from helion.autotuner.base_cache import is_search_off
    from helion.autotuner.base_search import BaseSearch

    def lookup_only(bound, args):
        assert is_search_off.get()
        return BaseSearch(bound, args)

    def second(config):
        return config if config["num_warps"] == 2 else None

    @helion.kernel(
        static_shapes=True,
        autotune_effort="quick",
        autotune_with_torch_compile_fusion=True,
        autotuner_fn=lookup_only,
        configs=[helion.Config(num_warps=n) for n in (1, 2)] if given else [],
        autotune_config_filter=second if given else None,
    )
    def read(ptrs, x, dst, helper: hl.constexpr):
        out = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            values = hl.stacktensor_like(x, ptrs[0])[t]
            if helper:
                _put_by_keyword(dst, t, values)
            out[t] = values + 1
        return out

    def step(ptrs, x, dst):
        read(ptrs, x, dst, True)
        return read(ptrs, x, dst, False), _store_and_return(ptrs, x, x)

    def forbidden(self):
        pytest.fail("a synthetic pointer table reached autotuning")

    rendered = []

    def check(graph):
        for node in graph.scheduler.nodes:
            buf = node.get_template_node()
            if not isinstance(buf, HelionTemplateBuffer):
                continue
            buf._fusion_metadata = _FusionMetadata({}, set(), {}, set(), set())
            buf._prologue_source_buffers = {}
            buf._extra_params = []
            if buf._helion_kernel is read:
                # Exercise both branches with no prior choice on the binding.
                assert buf._bound_kernel._implicit_config() is None
                assert buf._finalize_codegen({"hook": "value"}) is not None
            assert buf._finalize_codegen({}) is not None
            assert buf._bound_kernel._config is None
            rendered.append(buf._helion_kernel)

    build = HelionTemplateBuffer._build_and_unparse

    def check_config(buf, cfg, **kwargs):
        if given and buf._helion_kernel is read:
            assert cfg["num_warps"] == 2
        return build(buf, cfg, **kwargs)

    monkeypatch.setattr(HelionTemplateBuffer, "_build_and_unparse", check_config)
    monkeypatch.setattr(HelionTemplateBuffer, "_tuning_kernel", forbidden)
    with cpu_render_target():
        table = torch.zeros(2, dtype=torch.uint64)
        x = torch.zeros(4)
        backend = _inspect_schedule(check, execute=False)
        torch.compile(step, backend=backend, fullgraph=True, dynamic=False)(
            table, x, x.clone()
        )
    assert rendered.count(read) == 2
    assert rendered.count(_store_and_return) == 1


def _check_read_order(device, backend):
    def step(out, src):
        before = out + 1
        value = _existing_runtime_result((out,), src)["value"]
        middle = value + 1
        _existing_runtime_result((out,), src * 2)
        return before * 2, middle * 2, value + 1, out + 1

    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    src = torch.arange(4.0, device=device) + 3
    out = torch.zeros_like(src)
    actual = run(out, src)
    after = src * 2 + 2
    torch.testing.assert_close(
        actual, (torch.full_like(out, 2), (src + 2) * 2, after, after)
    )
    torch.testing.assert_close(out, src * 2 + 1)


def _check_input_views(device, backend, form="direct", *, options=None):
    from torch._higher_order_ops.wrap import wrap

    def write(view, src):
        return _existing_runtime_result((view,), src)["value"]

    def step(view, base, src):
        before = base + 1
        result = wrap(write, view, src) if form == "nested" else write(view, src)
        if form == "chain":
            _layout_dependent_keyword_write(src * 2, result)
        return before * 2, base + 1, result

    # Each form and backend exercises its own storage guards.
    remove_from_cache(step)
    run = torch.compile(
        step, backend=backend, fullgraph=True, dynamic=False, options=options
    )
    src = torch.arange(4.0, device=device)
    for shared in (False, True, False):
        base = torch.zeros(6, device=device)
        out = (base if shared else base.clone())[1:-1]
        if form == "wrapped":
            out = torch.from_dlpack(out)
        before, after, result = run(out, base, src)
        assert result is out
        torch.testing.assert_close(before, torch.full_like(base, 2))
        expected = torch.zeros_like(base)
        updated = src * 2 + 1 if form == "chain" else src + 1
        if shared:
            expected[1:-1] = updated
        torch.testing.assert_close(out, updated)
        torch.testing.assert_close(base, expected)
        torch.testing.assert_close(after, expected + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
@pytest.mark.parametrize("form", ["direct", "chain", "nested", "wrapped"])
def test_inductor_orders_reads_through_other_graph_inputs(monkeypatch, form) -> None:
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    counts = []

    def check(graph):
        nodes = graph.scheduler.nodes
        launches = [
            (i, buf)
            for i, node in enumerate(nodes)
            if isinstance(buf := node.get_template_node(), HelionTemplateBuffer)
        ]
        assert len(launches) == (2 if form == "chain" else 1)
        # The interpreter executes the AOT graph. Check that Inductor also
        # returns the selected tensor itself, without a copy at graph exit.
        (selected,) = launches[0][1]._multi_output_children.values()
        assert selected.get_name() in graph.get_output_names()
        index, launch = launches[-1]
        mutations = {
            mutation.get_mutation_names()[0]: mutation.get_name()
            for mutation in launch.mutation_outputs
        }
        if form == "chain":
            # The second write can target any operand of the first.
            first = launches[0][1]
            assert first._named_inputs["items.0"].get_name() in mutations
            counts.append(len(mutations))
            return
        counts.append(len(mutations))
        del mutations[launch._named_inputs["items.0"].get_name()]
        for original, updated in mutations.items():
            assert any(
                dep.name == original
                for node in nodes[:index]
                for dep in node.read_writes.reads
            )
            assert any(
                dep.name == updated
                for node in nodes[index + 1 :]
                for dep in node.read_writes.reads
            )

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_input_views("cpu", _inspect_schedule(check), form)
    assert counts == ([3, 4] if form == "chain" else [1, 2])


def _check_read_only_result(device, backend, *, nested=False):
    from torch._higher_order_ops.wrap import wrap

    def select(out, src):
        return _runtime_read_only_result((out,), src)

    def step(src, base, out):
        before = base + 1
        result = wrap(select, out, src) if nested else select(out, src)
        _layout_dependent_keyword_write(out * 2, result)
        return before * 2, base + 1, result

    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    original = torch.arange(6.0, device=device)
    for shared in (False, True, False):
        base = original.clone()
        src = (base if shared else base.clone())[:4]
        out = torch.zeros_like(src)
        before, after, result = run(src, base, out)
        assert result is src
        torch.testing.assert_close(out, original[:4] + 1)
        torch.testing.assert_close(src, (original[:4] + 1) * 2 + 1)
        torch.testing.assert_close(before, (original + 1) * 2)
        expected = original.clone()
        if shared:
            expected[:4] = src
        torch.testing.assert_close(base, expected)
        torch.testing.assert_close(after, expected + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
@pytest.mark.parametrize("nested", [False, True])
def test_inductor_orders_writes_through_read_only_result(monkeypatch, nested) -> None:
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    shared = []

    def check(graph):
        nodes = graph.scheduler.nodes
        (_, first), (second, write) = [
            (i, buf)
            for i, node in enumerate(nodes)
            if isinstance(buf := node.get_template_node(), HelionTemplateBuffer)
        ]
        (base,) = [
            name
            for name, value in graph.graph_inputs.items()
            if value.get_size() == [6]
        ]
        assert {m.get_mutation_names()[0] for m in first.mutation_outputs} == {
            first._named_inputs["items.0"].get_name()
        }
        mutations = {
            mutation.get_mutation_names()[0]: mutation.get_name()
            for mutation in write.mutation_outputs
        }
        assert first._named_inputs["src"].get_name() in mutations
        shared.append(base in mutations)
        if base in mutations:
            assert any(
                dep.name == base
                for node in nodes[:second]
                for dep in node.read_writes.reads
            )
            assert any(
                dep.name == mutations[base]
                for node in nodes[second + 1 :]
                for dep in node.read_writes.reads
            )

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_read_only_result("cpu", _inspect_schedule(check), nested=nested)
    assert shared == [False, True]


@pytest.mark.cuda
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_native_write_through_read_only_result() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    _check_read_only_result(DEVICE, "inductor")


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_selected_result_and_its_owner_both_see_later_writes(monkeypatch) -> None:
    def step(src, out, dst):
        result = _runtime_read_only_result((out,), src)
        _direct_keyword_update(result, dst, False)
        snapshot = result + 10
        _container_fill((result,))
        return snapshot, src + 20

    effects = []

    def capture(gm, examples):
        effects.append(
            [
                bool(node.kwargs["output_spec"].get(_EFFECTFUL))
                for node in gm.graph.nodes
                if "output_spec" in node.kwargs
            ]
        )
        return lookup_backend("aot_eager")(gm, examples)

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        run = torch.compile(step, backend=capture, fullgraph=True, dynamic=False)
        for shared in (False, True, False):
            original = torch.arange(4.0)
            src = original.clone()
            dst = torch.from_dlpack(src) if shared else torch.zeros_like(src)
            out = torch.zeros_like(src)
            snapshot, after = run(src, out, dst)
            torch.testing.assert_close(out, original + 1)
            torch.testing.assert_close(snapshot, original + (11 if shared else 10))
            torch.testing.assert_close(after, torch.full_like(src, 21))
            torch.testing.assert_close(src, torch.ones_like(src))
            torch.testing.assert_close(dst, src if shared else original + 1)
        # A reader of a selected result can still use a functional call when
        # its destination is independent. A write through the result cannot.
        assert effects == [[True, False, True], [True, True, True]]

        # Keeping the original storage must not admit overlapping writes
        # within a single destination.
        src = torch.arange(4.0)
        out = torch.zeros_like(src)
        with pytest.raises(BackendCompilerFailed, match="overlapping coordinates"):
            run(src, out, src[:1].expand_as(src))
        torch.testing.assert_close(src, torch.arange(4.0))
        torch.testing.assert_close(out, torch.zeros_like(src))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_inductor_orders_reads_of_operand_and_runtime_result(monkeypatch) -> None:
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    def check(graph):
        nodes = graph.scheduler.nodes
        (first, launch), (second, update) = [
            (i, buf)
            for i, node in enumerate(nodes)
            if isinstance(buf := node.get_template_node(), HelionTemplateBuffer)
        ]
        out = launch._named_inputs["items.0"].get_name()
        (result,) = launch._multi_output_children.values()
        assert not graph.wrapper_code.can_reuse(result)
        assert result.get_name() in graph.unaligned_buffers
        mutations = {
            mutation.get_mutation_names()[0]: mutation.get_name()
            for mutation in update.mutation_outputs
        }

        def reads(name):
            return [
                i
                for i, node in enumerate(nodes)
                if i not in (first, second)
                and any(dep.name == name for dep in node.read_writes.reads)
            ]

        # Check dependencies on the actual versions. On CPU the scheduler
        # runs, but the interpreter executes the original AOT graph.
        assert max(reads(out)) < first
        (middle,) = reads(result.get_name())
        assert first < middle < second
        assert min(reads(mutations[result.get_name()])) > second
        assert min(reads(mutations[out])) > second

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_read_order("cpu", _inspect_schedule(check))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_inductor_scheduler_keeps_discarded_writes(monkeypatch, caplog) -> None:
    """Inspect Inductor after dead-code elimination and run the host wrapper."""
    from torch._inductor.codecache import PyCodeCache

    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer
    from helion._compiler._inductor.template_buffer import _FusionMetadata

    held = torch.arange(4.0)

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def with_default(items, fallback=(held,)):
        x = items[0]
        bias = fallback[0]
        dst = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            dst[t] = x[t] + bias[t]
        return dst, bias

    def step(x, out, other):
        _layout_dependent_keyword_write(x, other)
        _existing_runtime_result((out,), x)
        return with_default((x,))

    scheduled = []
    use_triton_cpu_interpreter(monkeypatch)

    def collect(graph):
        scheduled.extend(
            buf
            for node in graph.scheduler.nodes
            if isinstance(buf := node.get_template_node(), HelionTemplateBuffer)
        )

    with cpu_render_target():
        run = torch.compile(
            step, backend=_inspect_schedule(collect), fullgraph=True, dynamic=False
        )
        x = torch.arange(4.0)
        out = torch.zeros_like(x)
        other = torch.zeros_like(x)
        # PyTorch can disable propagation on its loggers, so capture the
        # schema fallback warning directly where Inductor emits it.
        logger = logging.getLogger("torch._inductor.lowering")
        with caplog.at_level(logging.WARNING, logger=logger.name):
            logger.addHandler(caplog.handler)
            try:
                value, same = run(x, out, other)
            finally:
                logger.removeHandler(caplog.handler)
        assert (
            "Failed to get schema for helion_kernel_wrapper_effectful_"
            not in caplog.text
        )
        assert same is held
        torch.testing.assert_close(value, x + held)
        torch.testing.assert_close(other, x + 1)
        torch.testing.assert_close(out, x + 1)
        kernels = [buf._helion_kernel for buf in scheduled]
        assert kernels.index(_layout_dependent_keyword_write) < kernels.index(
            _existing_runtime_result
        )
        default = scheduled[kernels.index(with_default)]
        assert "fallback.0" in default._named_inputs
        order, constants = default._call_order_and_constant_repr(set(), [])
        assert order == ["items", "fallback"]
        assert (
            constants["fallback"]
            == f"({default._named_inputs['fallback.0'].get_name()},)"
        )
        selected = scheduled[kernels.index(_existing_runtime_result)]
        selected._fusion_metadata = _FusionMetadata({}, set(), {}, set(), set())
        selected._extra_params = []
        _, source = selected._build_and_unparse(
            selected._bound_kernel.config_spec.default_config()
        )
        wrapper = PyCodeCache.load(source)
        offset = torch.arange(5.0)[1:]
        (result,) = wrapper._existing_runtime_result((out,), offset)
        torch.testing.assert_close(out, offset + 1)
        torch.testing.assert_close(result, offset + 2)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_effectful_call_with_multiple_live_outputs(monkeypatch) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(x, dst):
        a = torch.empty_like(x)
        b = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            hl.store(tensor=dst, index=[t], value=x[t] + dst.stride(0))
            a[t] = x[t] + 2
            b[t] = x[t] + 3
        return a, b

    def step(x, dst):
        a, b = write(x, dst)
        return a * 2, b * 3

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.arange(4.0)
        dst = torch.zeros_like(x)
        assert infer_output_spec(write, (x, dst))[_EFFECTFUL]
        run = torch.compile(
            step, backend=_inspect_schedule(lambda graph: None), fullgraph=True
        )
        torch.testing.assert_close(run(x, dst), ((x + 2) * 2, (x + 3) * 3))
        torch.testing.assert_close(dst, x + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the functional Helion HOP"
)
def test_runtime_selected_output_preserves_identity_and_writes(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_runtime_result("cpu", "aot_eager")


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
@pytest.mark.parametrize("nested", [False, True])
def test_alignment_guard_and_graph_key_agree(monkeypatch, nested) -> None:
    from torch._higher_order_ops.wrap import wrap

    from helion._compiler._dynamo import variables

    def read(out, src):
        return _existing_runtime_result((out,), src)["value"]

    def step(out, src):
        if nested:
            return wrap(read, out, src)
        return read(out, src)

    choices = []

    def capture(gm, examples):
        for module in gm.modules():
            if isinstance(module, torch.fx.GraphModule):
                for node in module.graph.nodes:
                    spec = node.kwargs.get("output_spec", {})
                    if spec.get(_EFFECTFUL):
                        choices.append(dict(spec[variables._GUARD_ALIGNMENT]))
        return gm.forward

    # Exercise the alignment decision with CPU tensors and their real
    # storage offsets. Only the device filter changes.
    monkeypatch.setattr(variables, "is_gpu", lambda device: device == "cpu")
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        remove_from_cache(step)
        run = torch.compile(step, backend=capture, fullgraph=True, dynamic=False)
        aligned = torch.zeros(4)
        shifted = torch.zeros(5)[1:]
        wrapped = torch.from_dlpack(shifted)
        realigned = torch.from_dlpack(torch.zeros(8)[1:])[3:]
        assert wrapped.storage_offset() == 0
        assert realigned.storage_offset() == 3
        for out in (aligned, shifted, wrapped, realigned, torch.zeros_like(aligned)):
            src = torch.arange(4.0)
            out.zero_()
            assert run(out, src) is out
            torch.testing.assert_close(out, src + 1)
    assert choices == [
        {"items.0": (True, True), "src": (True, True)},
        {"items.0": (False, False), "src": (True, True)},
        {"items.0": (True, False), "src": (True, True)},
        {"items.0": (False, True), "src": (True, True)},
    ]


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_alignment_uses_lowering_options(monkeypatch) -> None:
    from torch._inductor import config

    from helion._compiler._dynamo import variables

    def compile_graph(gm, examples, *, options):
        # Like compile_fx, apply the per-compile options after Dynamo capture.
        with config.patch(options):
            return _inspect_schedule(lambda graph: None)(gm, examples)

    monkeypatch.setattr(variables, "is_gpu", lambda device: device == "cpu")
    use_triton_cpu_interpreter(monkeypatch)
    with (
        cpu_render_target(),
        config.patch(assume_aligned_inputs=False),
        pytest.raises(BackendCompilerFailed, match="would copy a misaligned input"),
    ):
        _check_input_views(
            "cpu", compile_graph, options={"assume_aligned_inputs": True}
        )
    with cpu_render_target(), config.patch(assume_aligned_inputs=True):
        _check_input_views(
            "cpu", compile_graph, options={"assume_aligned_inputs": False}
        )


@pytest.mark.cuda
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_native_alignment_uses_lowering_options() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    with pytest.raises(BackendCompilerFailed, match="would copy a misaligned input"):
        _check_input_views(DEVICE, "inductor", options={"assume_aligned_inputs": True})


def _check_runtime_result(device: str, backend: str) -> None:
    def read(out, src):
        return _existing_runtime_result((out,), src)["value"]

    def drop(out, src):
        _existing_runtime_result((out,), src)
        return out

    def consume(out, src):
        return read(out, src) * 2

    scaled = torch.compile(consume, backend=backend, fullgraph=True, dynamic=False)
    base = torch.arange(5, dtype=torch.float32, device=device)
    call = torch.compile(read, backend=backend, fullgraph=True, dynamic=False)
    discard = torch.compile(drop, backend=backend, fullgraph=True, dynamic=False)
    for source, same in ((base[:4], True), (base[1:], False)):
        out = torch.zeros_like(source)
        got = call(out, source)
        assert (got is out) == same
        torch.testing.assert_close(got, source + (1 if same else 2))
        torch.testing.assert_close(out, source + 1)
        out.zero_()
        torch.testing.assert_close(discard(out, source), source + 1)
        torch.testing.assert_close(out, source + 1)
        out.zero_()
        torch.testing.assert_close(
            scaled(out, source), 2 * (source + (1 if same else 2))
        )
        torch.testing.assert_close(out, source + 1)
    backing = torch.full_like(base, -1)
    shifted = backing[1:]
    assert call(shifted, base[:4]) is shifted
    torch.testing.assert_close(scaled(shifted, base[:4]), 2 * (base[:4] + 1))
    torch.testing.assert_close(backing, torch.cat((base[:1] - 1, base[:4] + 1)))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _keyword_read_after_write(
    read: torch.Tensor, other: torch.Tensor, dst: torch.Tensor
):
    for t in hl.tile(dst.numel(), block_size=4):
        hl.store(tensor=dst, index=[t], value=hl.full([t], 1, dtype=dst.dtype))
        hl.atomic_add(target=dst, index=[t], value=read[t] + other[t] * 0)
    return dst


@helion.kernel(static_shapes=True, autotune_effort="none")
def _mixed_keyword_return(a: torch.Tensor, b: torch.Tensor):
    for t in hl.tile(a.numel(), block_size=4):
        a[t] = hl.full([t], 1, dtype=a.dtype)
        hl.atomic_add(target=b, index=[t], value=a[t])
    return b


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[4]))
def _keyword_scalar_choice(
    src: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    choose: hl.constexpr,
):
    span: int = torch.numel(src)
    width = hl.register_block_size(4, 8)
    for t in hl.tile(span, block_size=width):
        hl.store(tensor=a, index=[t], value=src[t] * scale) if choose else hl.store(
            tensor=b, index=[t], value=src[t] * scale
        )


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires functionalization"
)
def test_keyword_returned_destination_and_conditional_targets(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():

        def repeat(x):
            return _keyword_read_after_write(x, x, x)

        x = torch.zeros(4)
        assert torch.compile(repeat, backend="aot_eager", fullgraph=True)(x) is x
        torch.testing.assert_close(x, torch.full_like(x, 2))

        def mixed(x):
            return _mixed_keyword_return(x, x)

        x.zero_()
        assert torch.compile(mixed, backend="aot_eager", fullgraph=True)(x) is x
        torch.testing.assert_close(x, torch.full_like(x, 2))

        def local(x):
            read = torch.zeros_like(x)
            other = read.view_as(read)
            return _keyword_read_after_write(read, other, other)

        with pytest.raises(RuntimeError, match="storage|overlap"):
            torch.compile(local, backend="aot_eager", fullgraph=True)(x)

        def slices(x):
            left, right = x[:4], x[4:]
            _direct_keyword_returns_source(left, right)
            return x

        v = torch.arange(8, dtype=torch.float32)
        torch.testing.assert_close(
            torch.compile(slices, backend="aot_eager", fullgraph=True)(v),
            torch.tensor([0.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 5.0]),
        )

        def interleaved(x):
            _direct_keyword_returns_source(x[::2], x[1::2])
            return x

        v = torch.arange(8, dtype=torch.float32)
        torch.testing.assert_close(
            torch.compile(interleaved, backend="aot_eager", fullgraph=True)(v),
            torch.tensor([0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 8.0]),
        )

        def select(x, a, b, factor, choice):
            _keyword_scalar_choice(x, a, b, factor, choice)
            return x

        src = torch.arange(4, dtype=torch.float32)
        call = torch.compile(select, backend="aot_eager", fullgraph=True)
        for choose in (False, True):
            a, b = torch.full_like(src, -5), torch.full_like(src, -7)
            call(src, a, b, 2.5, choose)
            torch.testing.assert_close(
                a, src * 2.5 if choose else torch.full_like(src, -5)
            )
            torch.testing.assert_close(
                b, torch.full_like(src, -7) if choose else src * 2.5
            )


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the captured HOP"
)
def test_nested_graph_cannot_escape_a_peer_storage_window(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def read(dst, peer, flag):
        _direct_keyword_update(peer, dst, False)
        return torch.cond(
            flag,
            lambda p: p.as_strided((4,), (1,), 0).sum(),
            lambda p: p.sum(),
            (peer,),
        )

    with cpu_render_target():
        backing = torch.zeros(8)
        dst, peer = backing[:4], torch.from_dlpack(backing)[4:]
        assert dst.untyped_storage() != peer.untyped_storage()
        with pytest.raises(RuntimeError, match="storage|overlap"):
            torch.compile(read, backend="aot_eager", fullgraph=True)(
                dst, peer, torch.tensor(True)
            )
        torch.testing.assert_close(backing, torch.zeros_like(backing))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="requires a template-capable legacy route",
)
def test_legacy_inline_route_keeps_direct_keyword_view_mutations(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    monkeypatch.setattr(
        "helion._compiler._dynamo.variables.supports_torch_compile_fusion",
        lambda: False,
    )

    def write(src, out):
        _direct_keyword_update(src, out, False)
        return src

    with cpu_render_target():
        src = torch.arange(4, dtype=torch.float32)
        backing = torch.full((8,), -4.0)
        torch.compile(write, backend="aot_eager", fullgraph=True)(src, backing[::2])
        whole = torch.zeros(8)
        assert not _writes_through_a_view(
            _keyword_scalar_choice, (src, whole, whole[1:5], 2.5, True)
        )
        assert _writes_through_a_view(
            _keyword_scalar_choice, (src, whole, whole[1:5], 2.5, False)
        )
        expected = torch.full_like(backing, -4)
        expected[::2] = src + 1
        torch.testing.assert_close(backing, expected)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[1], num_warps=4))
def _keyword_cross_lane(scratch: torch.Tensor, read: torch.Tensor, out: torch.Tensor):
    for row in hl.tile(scratch.size(0)):
        hl.store(tensor=scratch, index=[row, slice(None)], value=scratch[row, :] * 2)
        half = hl.arange(64)
        out[row, half] = read[row, half + 64]
        out[row, half + 64] = read[row, half]


def _put_row(dst, row, value):
    hl.store(tensor=dst, index=[row, slice(None)], value=value)


@helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2], num_warps=4))
def _helper_cross_lane(scratch: torch.Tensor, read: torch.Tensor, out: torch.Tensor):
    for row in hl.tile(scratch.size(0)):
        _put_row(scratch, row, scratch[row, :] * 2)
        half = hl.arange(64)
        out[row, half] = read[row, half + 64]
        out[row, half + 64] = read[row, half]


@skipUnlessTritonBarriers
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_helper_write_binds_repeated_operands_for_barriers(monkeypatch) -> None:
    from helion._compiler._inductor.template_buffer import _FusionMetadata

    def step(scratch, read, out, selected):
        if selected:
            read = _selected_rows((scratch,), read)
        _helper_cross_lane(scratch, read, out)
        return out

    counts = []

    def check(graph):
        (buf,) = [
            t
            for node in graph.scheduler.nodes
            if (t := node.get_template_node()) is not None
            and t._helion_kernel is _helper_cross_lane
        ]
        scratch, read, _ = buf._autotune_args
        assert (scratch is read) == (kind == "same")
        buf._fusion_metadata = _FusionMetadata({}, set(), {}, set(), set())
        buf._extra_params = []
        _, source = buf._build_and_unparse(_helper_cross_lane.configs[0])
        counts.append(source.count("tl.debug_barrier()"))

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        source = torch.arange(256.0).reshape(2, 128)
        spec = infer_output_spec(
            _helper_cross_lane, (source, source, torch.zeros_like(source))
        )
        assert spec[_EFFECTFUL]
        run = torch.compile(
            step, backend=_inspect_schedule(check), fullgraph=True, dynamic=False
        )
        for kind in ("distinct", "same", "view", "distinct", "selected"):
            scratch = source.clone()
            if kind in ("distinct", "selected"):
                read = source + 3
            else:
                read = scratch if kind == "same" else scratch.view_as(scratch)
            out = torch.zeros_like(source)
            selected = kind == "selected"
            assert run(scratch, read, out, selected) is out
            expected = (read + 1 if selected else source) * 2
            torch.testing.assert_close(scratch, expected)
            torch.testing.assert_close(
                out, (expected if selected else read).roll(64, 1)
            )
    distinct, shared, view, selected = counts
    assert shared > distinct and view > distinct and selected > distinct


def _check_selected_keyword_read(device, backend, *, nested=False):
    from torch._higher_order_ops.wrap import wrap

    def update(scratch, read, out):
        _keyword_cross_lane(scratch, read, out)
        return out

    def step(scratch, src, out):
        read = _selected_rows((scratch,), src)
        if nested:
            read = read.view_as(scratch)
            return read, wrap(update, scratch, read, out)
        return read, update(scratch, read, out)

    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    source = torch.arange(3 * 128, dtype=torch.float32, device=device).reshape(3, 128)
    for start in (0, 1):
        src = source[start : start + 2]
        scratch, out = torch.zeros_like(src), torch.zeros_like(src)
        read, result = run(scratch, src, out)
        assert result is out
        assert (read is scratch) == (start == 0 and not nested)
        assert (read.untyped_storage() == scratch.untyped_storage()) == (start == 0)
        doubled = (src + 1) * 2
        expected = doubled if start == 0 else src + 2
        torch.testing.assert_close(scratch, doubled)
        torch.testing.assert_close(read, expected)
        torch.testing.assert_close(out, expected.roll(64, 1))


@skipUnlessTritonBarriers
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_selected_keyword_read_and_barrier(monkeypatch) -> None:
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer
    from helion._compiler._inductor.template_buffer import _FusionMetadata

    barriers = []

    def check(graph):
        first, buf = [
            template
            for node in graph.scheduler.nodes
            if isinstance(template := node.get_template_node(), HelionTemplateBuffer)
        ]
        assert buf._helion_kernel is _keyword_cross_lane
        assert not buf._cloned_inputs
        assert (
            buf._named_inputs["scratch"].get_name()
            == first._named_inputs["items.0"].get_name()
        )
        buf._fusion_metadata = _FusionMetadata({}, set(), {}, set(), set())
        buf._extra_params = []
        _, source = buf._build_and_unparse(_keyword_cross_lane.configs[0])
        barriers.append(source.count("tl.debug_barrier()"))

    use_triton_cpu_interpreter(monkeypatch)
    # Use the helper's JITFunction.run interpreter, which interprets the
    # already imported tl.zeros used by the one-row tile too.
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    with cpu_render_target():
        _check_selected_keyword_read("cpu", "aot_eager")
        _check_selected_keyword_read("cpu", _inspect_schedule(check), nested=True)
    assert min(barriers) > 0


@pytest.mark.cuda
@skipUnlessTritonBarriers
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_native_selected_keyword_read() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    _check_selected_keyword_read(DEVICE, "inductor")


@pytest.mark.cuda
@skipUnlessTritonBarriers
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
@pytest.mark.parametrize("writer", [_keyword_cross_lane, _helper_cross_lane])
def test_native_keyword_writer_binds_its_shared_read_for_barriers(writer) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def call(scratch, read, out):
        writer(scratch, read, out)
        return out

    source = torch.arange(64 * 128, device=DEVICE, dtype=torch.float32).reshape(64, 128)
    counts = []
    kinds = ["distinct", "same"]
    if writer is _helper_cross_lane:
        kinds.append("view")
    for kind in kinds:
        scratch = source.clone()
        if kind == "distinct":
            read = source + 3
        else:
            read = scratch if kind == "same" else scratch.view_as(scratch)
        expected = (source * 2 if kind != "distinct" else read).roll(64, 1)
        out = torch.zeros_like(scratch)
        with fresh_cache():
            result, codes = run_and_get_code(
                torch.compile(call, backend="inductor", fullgraph=True),
                scratch,
                read,
                out,
            )
        assert result is out
        torch.testing.assert_close(scratch, source * 2)
        torch.testing.assert_close(out, expected)
        counts.append(sum(code.count("tl.debug_barrier()") for code in codes))
    assert min(counts[1:]) > counts[0]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ordinary_positional_view(x: torch.Tensor):
    for t in hl.tile(x.numel(), block_size=4):
        x[t] = hl.full([t], 1, dtype=x.dtype)
    return (x.view(-1),)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="torch-compile-positional-clone-can-escape-through-a-view",
)
def test_positional_returned_view_publishes_a_later_write(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def after(x):
        _ordinary_positional_view(x)[0].fill_(7)
        return x

    with cpu_render_target():
        x = torch.zeros(4)
        torch.testing.assert_close(
            torch.compile(after, backend="aot_eager", fullgraph=True)(x),
            torch.full_like(x, 7),
        )


@helion.kernel(static_shapes=True, autotune_effort="none")
def _layout_dependent_keyword_write(src: torch.Tensor, out: torch.Tensor):
    for t in hl.tile(out.numel(), block_size=4):
        hl.store(tensor=out, index=[t], value=src[t] + out.stride(0))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_resultless_keyword_layout_observer(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def apply(src, out):
        _layout_dependent_keyword_write(src, out)
        return out

    with cpu_render_target():
        src = torch.arange(4, dtype=torch.float32)
        backing = torch.zeros(8)
        out = backing[1::2]
        got = torch.compile(apply, backend="aot_eager", fullgraph=True)(src, out)
        torch.testing.assert_close(got, src + 2)
        torch.testing.assert_close(backing[1::2], got)
        torch.testing.assert_close(backing[::2], torch.zeros_like(src))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the captured HOP"
)
def test_nested_keyword_writer_does_not_treat_external_placeholders_as_fresh(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def outer(src, dst, peer, inside):
        def run(s, d, p):
            if inside:
                _keyword_read_after_write(p, p, d)
            else:
                _direct_keyword_update(s, d, False)
            return d.sum()

        return checkpoint(run, src, dst, peer, use_reentrant=False) + peer.sum()

    reasons = []

    def inspect_graph(gm, examples):
        for module in gm.modules():
            if isinstance(module, torch.fx.GraphModule):
                for node in module.graph.nodes:
                    spec = node.kwargs.get("output_spec", {})
                    if spec.get("_direct_keyword_writes"):
                        reasons.append(spec.get("_direct_keyword_write_error"))
        return lookup_backend("aot_eager")(gm, examples)

    with cpu_render_target():
        for inside in (False, True):
            reasons.clear()
            src = torch.zeros(4)
            dst = torch.zeros_like(src)
            peer = torch.from_dlpack(dst)
            with pytest.raises(
                RuntimeError, match="nested Helion write|_CachingTorchDispatchMode"
            ):
                torch.compile(outer, backend=inspect_graph, fullgraph=True)(
                    src, dst, peer, inside
                )
            assert any(reason and "nested Helion write" in reason for reason in reasons)
            torch.testing.assert_close(dst, torch.zeros_like(dst))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _storage_selected_grid_bound(src: torch.Tensor, out: torch.Tensor):
    n = (torch.numel if out[:].stride(0) == 2 else torch.Tensor.dim)(src)
    for t in hl.tile(n, block_size=2):
        hl.store(tensor=out, index=[t], value=src[t] + 1)
    return src


@helion.kernel(static_shapes=True, autotune_effort="none")
def _same_destination_two_spellings(
    peer: torch.Tensor, dst: torch.Tensor, flag: hl.constexpr
):
    for t in hl.tile(peer.numel(), block_size=4):
        one = hl.full([t], 1, dtype=dst.dtype)
        hl.store(tensor=dst, index=[t], value=one) if flag else hl.store(dst, [t], one)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires a functional Helion HOP"
)
def test_keyword_capture_requires_a_fixed_callee_and_the_emitted_call_site(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def dynamic_callee(src, out):
        return _storage_selected_grid_bound(src, out)

    def update(peer, dst, flag):
        _same_destination_two_spellings(peer, dst, flag)
        return dst

    with cpu_render_target():
        src = torch.arange(4, dtype=torch.float32)
        backing = torch.full((8,), -3.0)
        assert (
            torch.compile(dynamic_callee, backend="aot_eager", fullgraph=True)(
                src, backing[::2]
            )
            is src
        )
        expected = torch.full_like(backing, -3)
        expected[::2] = src + 1
        torch.testing.assert_close(backing, expected)
        # The same direct parameter can be written by either spelling on
        # one source line. The positional branch preserves the old behavior.
        bound = _same_destination_two_spellings._bind_isolated(
            (src, src.clone(), False)
        )
        assert bound.host_function is not None
        calls = [
            node
            for stmt in bound.host_function.body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "store"
        ]
        assert len(calls) == 2
        assert calls[0].lineno == calls[1].lineno
        assert calls[0].col_offset != calls[1].col_offset
        for flag in (False, True):
            spec = infer_output_spec(
                _same_destination_two_spellings, (src, src.clone(), flag)
            )
            assert ("_direct_keyword_writes" in spec) == flag
        whole = torch.zeros(5)
        got = torch.compile(update, backend="aot_eager", fullgraph=True)(
            whole[:-1], whole[1:], False
        )
        torch.testing.assert_close(got, torch.ones(4))
        torch.testing.assert_close(whole, torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0]))


_shape_module = ModuleType("_helion_test_keyword_shape_module")
_shape_api = torch


@helion.kernel(static_shapes=True, autotune_effort="none")
def _user_shape_reference(src: torch.Tensor, out: torch.Tensor):
    # The test installs and rebinds this attribute on a dedicated module.
    count = _shape_module._keyword_shape_query(out)
    for t in hl.tile(count, block_size=2):
        hl.store(tensor=out, index=[t], value=out[t] + 1)
    return src


@helion.kernel(static_shapes=True, autotune_effort="none")
def _root_name_can_change(src: torch.Tensor, out: torch.Tensor):
    count = _shape_api.numel(out)
    for t in hl.tile(count, block_size=2):
        hl.store(tensor=out, index=[t], value=out[t] + 1)
    return src


@helion.kernel(static_shapes=True, autotune_effort="none")
def _annotation_with_receiver(src: torch.Tensor, out: torch.Tensor):
    out.fill_(out.stride(0)).unused: int
    for t in hl.tile(src.numel(), block_size=2):
        hl.store(tensor=out, index=[t], value=out[t] + 1)
    return src


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
def test_live_module_reference_and_evaluated_annotation_keep_the_host_wrapper(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)
    monkeypatch.setitem(sys.modules, _shape_module.__name__, _shape_module)
    monkeypatch.setattr(
        _shape_module, "_keyword_shape_query", torch.numel, raising=False
    )

    def change(out):
        out.fill_(out.stride(0))
        return out.numel()

    def module_shape(src, out):
        return _user_shape_reference(src, out)

    def root_name(src, out):
        return _root_name_can_change(src, out)

    def annotated(src, out):
        return _annotation_with_receiver(src, out)

    with cpu_render_target():
        src = torch.ones(4)
        backing = torch.zeros(8)
        out = backing[::2]
        run = torch.compile(module_shape, backend="aot_eager", fullgraph=True)
        assert run(src, out) is src
        torch.testing.assert_close(out, torch.ones_like(out))
        backing.zero_()
        monkeypatch.setattr(_shape_module, "_keyword_shape_query", change)
        assert run(src, out) is src
        torch.testing.assert_close(out, torch.full_like(out, 3))
        torch.testing.assert_close(backing[1::2], torch.zeros_like(out))
        backing.zero_()
        root_call = torch.compile(root_name, backend="aot_eager", fullgraph=True)
        assert root_call(src, out) is src
        torch.testing.assert_close(out, torch.ones_like(out))
        backing.zero_()
        monkeypatch.setattr(_shape_module, "numel", change, raising=False)
        monkeypatch.setattr(sys.modules[__name__], "_shape_api", _shape_module)
        assert root_call(src, out) is src
        torch.testing.assert_close(out, torch.full_like(out, 3))
        torch.testing.assert_close(backing[1::2], torch.zeros_like(out))
        backing.zero_()
        assert (
            torch.compile(annotated, backend="aot_eager", fullgraph=True)(src, out)
            is src
        )
        torch.testing.assert_close(out, torch.full_like(out, 3))
        torch.testing.assert_close(backing[1::2], torch.zeros_like(out))


@helion.kernel(static_shapes=True, autotune_effort="none")
def _selected_rows(items: tuple[torch.Tensor, ...], src: torch.Tensor):
    out = items[0]
    fresh = torch.empty_like(src)
    for t in hl.tile(out.size(0), block_size=2):
        hl.store(tensor=out, index=[t, slice(None)], value=src[t, :] + 1)
        fresh[t, :] = src[t, :] + 2
    return out if src.storage_offset() == 0 else fresh


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
def test_tensor_in_a_named_tuple_default(monkeypatch):
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_record_default("cpu", "aot_eager")


@pytest.mark.cuda
@skipUnlessBackends(["triton"])
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
def test_tensor_in_a_named_tuple_default_on_device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    _check_record_default(DEVICE, "inductor")


def _check_record_default(device, backend):
    class Options(NamedTuple):
        bias: torch.Tensor

    held = torch.arange(4.0, device=device)
    default = Options(held)

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def add(x, spec=default):
        out = torch.empty_like(x)
        for t in hl.tile(x.numel(), block_size=4):
            out[t] = x[t] + spec.bias[t]
        return out

    def call(x):
        return add(x)

    run = torch.compile(call, backend=backend, fullgraph=True, dynamic=False)
    x = torch.ones_like(held)
    torch.testing.assert_close(run(x), x + held)
    held.add_(2)
    torch.testing.assert_close(run(x), x + held)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the Helion HOP"
)
def test_nested_write_checks_late_aliases(monkeypatch):
    from torch._higher_order_ops.wrap import wrap

    def write(view, src):
        return _existing_runtime_result((view,), src)["value"]

    def step(view, src, base):
        result = wrap(write, view, src)
        return base + 1, result

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        run = torch.compile(step, backend="aot_eager", fullgraph=True, dynamic=False)
        base = torch.zeros(6)
        src = torch.arange(4.0)
        after, result = run(base.clone()[1:-1], src, base)
        torch.testing.assert_close(after, base + 1)
        torch.testing.assert_close(result, src + 1)
        with pytest.raises(RuntimeError, match="nested Helion write overlaps"):
            run(base[1:-1], src, base)


@pytest.mark.cuda
@skipUnlessBackends(["triton"])
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
@pytest.mark.parametrize("zeros", [False, True])
def test_native_effectful_write_uses_a_fresh_buffer(zeros):
    def step(x, src):
        y = torch.zeros_like(x) if zeros else x.clone()
        _existing_runtime_result((y,), src)
        return y * 2

    x = torch.arange(4.0, device=DEVICE)
    src = torch.arange(7.0, 11.0, device=DEVICE)
    original = x.clone()
    result = torch.compile(step, fullgraph=True, backend="inductor", dynamic=False)(
        x, src
    )
    torch.testing.assert_close(x, original)
    torch.testing.assert_close(result, (src + 1) * 2)


def _check_private_aliases(device, backend):
    def step(x, zeros):
        y = torch.full((8,), 0.0, device=x.device) if zeros else x.clone()
        _existing_runtime_result((y[:4],), y[4:])
        return y * 2

    x = torch.arange(8.0, device=device)
    original = x.clone()
    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    result = run(x, False)
    torch.testing.assert_close(x, original)
    torch.testing.assert_close(result, torch.cat((original[4:] + 1, original[4:])) * 2)
    torch.testing.assert_close(
        run(x, True), torch.tensor([2.0] * 4 + [0.0] * 4, device=device)
    )


def _check_multi_output_destination(device, backend):
    def step(x, src):
        # CSE may merge both sorts. Only the first result is written.
        a = torch.sort(x)[0]
        b = torch.sort(x)[0]
        _existing_runtime_result((a,), src)
        return a * 2, b * 3

    x = torch.tensor([3.0, 1.0, 2.0, 0.0], device=device)
    src = torch.arange(7.0, 11.0, device=device)
    expected = (src + 1) * 2, torch.sort(x)[0] * 3
    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(run(x, src), expected)


def _check_multi_output_view(device, backend):
    def step(x):
        a = torch.sort(x)[1]
        b = torch.sort(x)[1]
        # Both unbind results must remain views. The offset of the second
        # row changes when the same graph runs with a different row length.
        left, right = torch.unbind(a)
        _existing_runtime_result((right[:4],), left[:4])
        return a * 2, b * 3

    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=True)
    for n in (5, 9):
        row = torch.arange(n, device=device)
        x = torch.stack((row, row.flip(0)))
        original = torch.sort(x)[1]
        expected = original.clone()
        expected[1, :4] = original[0, :4] + 1
        torch.testing.assert_close(run(x), (expected * 2, original * 3))


def _check_selected_list_result(device, backend):
    def step(x, out, found_inf, inv_scale):
        # The functional AMP operator returns (Tensor[], Tensor).
        op = torch.ops.aten._amp_foreach_non_finite_check_and_unscale.default
        a = op([x], found_inf, inv_scale)[0][0]
        b = op([x], found_inf, inv_scale)[0][0]
        # Only the second call reveals the write to a. Keep the snapshot
        # taken through the first call's return distinct too.
        selected = _runtime_read_only_result((out,), a)
        before = selected.clone()
        _layout_dependent_keyword_write(x, selected)
        return a * 2, b * 3, before * 4

    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    x = torch.arange(4.0, device=device)
    out = torch.zeros_like(x)
    found_inf = torch.zeros(1, device=device)
    inv_scale = torch.full_like(found_inf, 3.0)
    original = x * 3
    expected = (x + 1) * 2, original * 3, original * 4
    torch.testing.assert_close(run(x, out, found_inf, inv_scale), expected)
    torch.testing.assert_close(out, original + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
@pytest.mark.parametrize(
    ("check", "path"),
    [
        (_check_multi_output_destination, (0,)),
        (_check_multi_output_view, (1,)),
        (_check_selected_list_result, (0, 0)),
    ],
)
def test_effectful_write_to_multi_output_destination(monkeypatch, check, path):
    from helion._compiler._dynamo.higher_order_ops import helion_storage_copy

    captures = []

    def inspect(graph):
        copies = graph.graph.find_nodes(op="call_function", target=helion_storage_copy)
        (copy,) = [node for node in copies if node.kwargs.get("preserve_strides")]
        (projection,) = copy.args
        storage = projection.meta["val"].untyped_storage()
        assert storage != copy.meta["val"].untyped_storage()
        for index in reversed(path):
            projection, key = projection.args
            assert key == index
        value = projection.meta["val"]
        for index in path:
            value = value[index]
        assert storage == value.untyped_storage()
        captures.append(copy.name)

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        check("cpu", _inspect_schedule(inspect, optimize=True))
    assert len(captures) == 1


@pytest.mark.cuda
@skipUnlessBackends(["triton"])
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_native_effectful_write_to_multi_output_destination():
    _check_multi_output_destination(DEVICE, "inductor")
    _check_multi_output_view(DEVICE, "inductor")
    _check_selected_list_result(DEVICE, "inductor")


@helion.kernel(static_shapes=True, autotune_effort="none")
def _bump_row(x: torch.Tensor, i: int):
    coords = ((0,), (1,))
    row = x[coords[i]]
    for t in hl.tile(row.numel(), block_size=4):
        row[t] = row[t] + 1


@helion.kernel(static_shapes=True, autotune_effort="none")
def _bump_row_and_return(x: torch.Tensor, i: int):
    coords = ((0,), (1,))
    row = x[coords[i]]
    out = x.new_empty(4)
    for t in hl.tile(4, block_size=4):
        value = row[t] + 1
        row[t] = value
        out[t] = value
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _make_rows(x: torch.Tensor):
    y = torch.empty_like(x)
    for t in hl.tile(x.size(0), block_size=2):
        y[t, :] = x[t, :] + 3
    return y


@torch.library.custom_op("helion_test::make_rows", mutates_args=())
def _custom_rows(x: torch.Tensor) -> torch.Tensor:
    return x + 3


@_custom_rows.register_fake
def _custom_rows_fake(x):
    return torch.empty_like(x)


def _check_effectful_write_in_training(device, backend, make):
    def step(x, w):
        if make is None:
            _bump_row(x, 0)
            return (x * w).sum()
        a = make(x)
        b = make(x)
        _bump_row(a, 0)
        # Both operands are needed for the gradient. CSE must still keep
        # the independently written result separate.
        return ((a + b) * w).sum()

    x = torch.arange(8.0, device=device).reshape(2, 4)
    w = torch.ones_like(x, requires_grad=True)
    expected = x.clone() if make is None else (x + 3) * 2
    expected[0] += 1
    after = expected if make is None else x.clone()
    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    loss = run(x, w)
    torch.testing.assert_close(loss, expected.sum())
    torch.testing.assert_close(x, after)
    loss.backward()
    torch.testing.assert_close(x, after)
    torch.testing.assert_close(w.grad, expected)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
@pytest.mark.parametrize(
    "make", [None, _make_rows, _custom_rows], ids=["input", "helion", "custom"]
)
def test_effectful_write_in_training(monkeypatch, make):
    from torch._functorch.partitioners import min_cut_rematerialization_partition

    backend = aot_autograd(
        fw_compiler=lambda gm, examples: make_boxed_func(gm.forward),
        partition_fn=min_cut_rematerialization_partition,
    )
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_effectful_write_in_training("cpu", backend, make)


def _check_effectful_recomputation(device, backend, case, *, regional=False):
    # CUDA Inductor requires a dynamic kernel for a dynamic caller.
    bump = _bump_row
    returning = _bump_row_and_return
    if regional:
        bump = helion.kernel(_bump_row.fn, static_shapes=False, autotune_effort="none")
        returning = helion.kernel(
            _bump_row_and_return.fn, static_shapes=False, autotune_effort="none"
        )

    @torch.compiler.nested_compile_region
    def region(x):
        return x + 3

    def step(x, w):
        if case == "region":
            # Dynamo can inline a single-use region.
            before = region(x) + region(x + 1)
            bump(x, 0)
            return (before * w).sum()
        if case == "cond":
            before = torch.cond(
                x.sum() > 0, lambda inp: inp + 3, lambda inp: inp - 3, (x,)
            )
            bump(x, 0)
            return (before * w).sum()
        if case == "floor":
            bump(x, 0)
            return torch.floor(x * w).sum()
        if case == "snapshot":
            before = x.clone()
            early = x + 1
            values = torch.sort(x)[0]
            bump(x, 0)
            return ((before + early + values) * w).sum()
        if case == "private":
            dst = _make_rows(x)
            _bump_row(dst, 0)
            return (dst * w).sum()
        y = returning(x, 0)
        return (y * w[0]).sum()

    # Every case closes over a different program and compiler. CPU
    # interpreter and native tests can share this code object in CI.
    # Keep both shapes of a regional case in the same compilation.
    remove_from_cache(step)
    if regional:

        def budgeted_step(x, w):
            # Dynamo needs a literal annotation under dynamic=True.
            with torch.autograd.graph.region_activation_memory_budget(
                0.5 if case == "positive" else 0.0
            ):
                # The kernel writes four columns. Keep rows dynamic.
                torch._dynamo.mark_static(x, 1)
                return step(x, w)

        # Leave the global budget at its default. Exercise the same
        # partitioned graph with two different input shapes.
        remove_from_cache(budgeted_step)
        counter = CompileCounterWithBackend(backend)
        run = torch.compile(
            budgeted_step, backend=counter, fullgraph=True, dynamic=True
        )
        for rows in (2, 5):
            _check_recomputation_result(device, run, case, rows)
        assert counter.frame_count == 1
        return

    options = {}
    if case != "floor":
        options = (
            {"aggressive_recomputation": True}
            if case == "aggressive"
            else {"activation_memory_budget": 0.0}
        )
    with functorch_config.patch(options):
        run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
        _check_recomputation_result(device, run, case, 2)


def _check_recomputation_result(device, run, case, rows):
    x = torch.arange(rows * 4.0, device=device).reshape(rows, 4)
    after = x.clone()
    after[0] += 1
    if case == "floor":
        # Inductor decomposes floor backward to a constant zero without
        # a tangent user. Broadcasting makes saving x cheaper than saving
        # the gradient, so the backward graph has every input to the HOP.
        w = torch.ones(4, rows, 4, device=device, requires_grad=True)
        expected_grad = torch.zeros_like(w)
    else:
        w = torch.ones_like(x, requires_grad=True)
        expected_grad = torch.zeros_like(x)
        if case == "snapshot":
            expected_grad = 3 * x + 1
        elif case == "region":
            expected_grad = 2 * x + 7
        elif case == "cond":
            expected_grad = x + 3
        elif case == "private":
            expected_grad = after + 3
            after = x.clone()
        else:
            expected_grad[0] = after[0]
    loss = run(x, w)
    if case != "floor":
        torch.testing.assert_close(loss, expected_grad.sum())
    torch.testing.assert_close(x, after)
    loss.backward()
    torch.testing.assert_close(x, after)
    torch.testing.assert_close(w.grad, expected_grad)


def _compile_recomputation(gm, examples):
    # Keep Inductor's decompositions, joint passes and partitioner. Run
    # both resulting graphs with the Triton interpreter on CPU.
    def execute(gm, examples, **kwargs):
        # Inductor lowers the forward token to None. Passing it as a saved
        # tensor to the backward graph would fail during output lowering.
        assert all(
            n.target is not torch.ops.prims._make_token.default
            for n in gm.graph.output_node().all_input_nodes
        )
        return make_boxed_func(gm.forward)

    return compile_fx(gm, examples, inner_compile=execute)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
@pytest.mark.parametrize(
    "case", ["floor", "budget", "aggressive", "snapshot", "private", "region", "cond"]
)
def test_effectful_recomputation(monkeypatch, case):
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_effectful_recomputation("cpu", _compile_recomputation, case)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call()
    or not hasattr(torch.autograd.graph, "region_activation_memory_budget"),
    reason="requires native Helion HOP lowering and regional activation budgets",
)
@pytest.mark.parametrize("case", ["snapshot", "budget", "cond", "positive"])
def test_effectful_region_budget(monkeypatch, case):
    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_effectful_recomputation(
            "cpu", _compile_recomputation, case, regional=True
        )


@pytest.mark.cuda
@skipUnlessBackends(["triton"])
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_native_effectful_write_in_training():
    for make in (None, _make_rows, _custom_rows):
        _check_effectful_write_in_training(DEVICE, "inductor", make)
    for case in ("floor", "budget", "snapshot"):
        _check_effectful_recomputation(DEVICE, "inductor", case)
    if hasattr(torch.autograd.graph, "region_activation_memory_budget"):
        for case in ("budget", "snapshot"):
            _check_effectful_recomputation(DEVICE, "inductor", case, regional=True)


def _check_private_read(device, backend):
    def select(x, out):
        return _runtime_read_only_result((out,), x.clone())

    source = torch.arange(5.0, device=device)[1:]
    out = torch.zeros_like(source)
    keep = torch.compile(select, backend=backend, fullgraph=True, dynamic=False)
    result = keep(source, out)
    torch.testing.assert_close(result, source)
    assert result.untyped_storage() != source.untyped_storage()
    torch.testing.assert_close(out, source + 1)


def _check_exposed_storage(device, backend):
    def step(w, out, through_return):
        y = w.clone()
        before = out.clone()
        selected = _runtime_read_only_result((out,), y)
        # Both a clone and an arithmetic identity are observable snapshots.
        old = selected + 0
        _layout_dependent_keyword_write(out, selected if through_return else y)
        return before * 2, old * 3, y * 2, selected + 1

    w = torch.arange(4.0, device=device)
    original = w.clone()
    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    for through_return in (False, True):
        out = torch.full_like(w, 9)
        result = run(w, out, through_return)
        torch.testing.assert_close(w, original)
        torch.testing.assert_close(out, original + 1)
        torch.testing.assert_close(
            result,
            (torch.full_like(w, 18), original * 3, (original + 2) * 2, original + 3),
        )


def _check_mixed_destinations(device, backend):
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(x, y, choose: bool):
        dst = x if choose else y
        for t in hl.tile(dst.numel(), block_size=4):
            hl.store(tensor=dst, index=[t], value=dst[t] + 5)

    def step(x, choose):
        y = x.clone()
        before = x + 1
        write(x, y, choose)
        return before * 2, (x + 1) * 3, y * 2

    run = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    original = torch.arange(4.0, device=device)
    for choose in (True, False):
        x = original.clone().requires_grad_()
        result = run(x, choose)
        after = original + 5 if choose else original
        private = original if choose else original + 5
        torch.testing.assert_close(x, after)
        torch.testing.assert_close(
            result, ((original + 1) * 2, (after + 1) * 3, private * 2)
        )


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_effectful_write_uses_empty_allocation_directly(monkeypatch):
    from torch._inductor.scheduler import NopKernelSchedulerNode

    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    def step(x):
        # The write itself has disjoint coordinates. A logical copy of the
        # allocation would try to copy into both overlapping rows.
        y = torch.empty_strided((2, 4), (0, 1), dtype=x.dtype, device=x.device)
        _existing_runtime_result((y[0],), x)
        return y * 2

    def check(graph):
        # Do not launch a copy or fill kernel before the write.
        first = next(
            node
            for node in graph.scheduler.nodes
            if not isinstance(node, NopKernelSchedulerNode)
        )
        assert isinstance(first.get_template_node(), HelionTemplateBuffer)

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        x = torch.arange(4.0)
        run = torch.compile(
            step, backend=_inspect_schedule(check, optimize=True), fullgraph=True
        )
        torch.testing.assert_close(run(x), ((x + 1) * 2).expand(2, 4))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_effectful_write_to_private_aliases(monkeypatch):
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    def check(graph):
        nodes = graph.scheduler.nodes
        ((index, launch),) = [
            (i, buf)
            for i, node in enumerate(nodes)
            if isinstance(buf := node.get_template_node(), HelionTemplateBuffer)
        ]
        dst = launch._named_inputs["items.0"]
        src = launch._named_inputs["src"]
        assert dst.get_name() == src.get_name()
        assert dst.get_name() not in graph.graph_inputs
        assert dst.get_layout().offset == 0
        assert src.get_layout().offset == 4
        (update,) = launch.mutation_outputs
        assert update.get_mutation_names() == [dst.get_name()]
        assert any(
            dep.name == update.get_name()
            for node in nodes[index + 1 :]
            for dep in node.read_writes.reads
        )

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        _check_private_aliases("cpu", _inspect_schedule(check, optimize=True))


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
@pytest.mark.parametrize(
    "check", [_check_private_read, _check_exposed_storage, _check_mixed_destinations]
)
def test_effectful_write_preserves_snapshots_and_selected_aliases(monkeypatch, check):
    from helion._compiler._inductor.template_buffer import HelionTemplateBuffer

    def inspect(graph):
        nodes = graph.scheduler.nodes
        launches = [
            (i, buf)
            for i, node in enumerate(nodes)
            if isinstance(buf := node.get_template_node(), HelionTemplateBuffer)
        ]

        def read_before(name, start, end):
            return any(
                dep.name == name
                for node in nodes[start:end]
                for dep in node.read_writes.reads
            )

        if check is _check_private_read:
            ((_, select),) = launches
            assert select._helion_kernel is _runtime_read_only_result
            assert select._named_inputs["src"].get_name() not in graph.graph_inputs
            return
        if check is _check_exposed_storage:
            (first, select), (second, update) = launches
            assert select._helion_kernel is _runtime_read_only_result
            assert update._helion_kernel is _layout_dependent_keyword_write
            assert read_before(select._named_inputs["items.0"].get_name(), 0, first)
            (selected,) = select._multi_output_children.values()
            assert read_before(selected.get_name(), first + 1, second)
            private = select._named_inputs["src"].get_name()
            expected = {private, selected.get_name()}
        else:
            ((index, update),) = launches
            x = update._named_inputs["x"].get_name()
            private = update._named_inputs["y"].get_name()
            assert read_before(x, 0, index)
            expected = {x, private}
        assert private not in graph.graph_inputs
        assert expected <= {
            mutation.get_mutation_names()[0] for mutation in update.mutation_outputs
        }

    use_triton_cpu_interpreter(monkeypatch)
    with cpu_render_target():
        check("cpu", _inspect_schedule(inspect, optimize=True))


@pytest.mark.cuda
@skipUnlessBackends(["triton"])
@skipIfTileIR("stock Inductor requires KernelMetadata.shared on the TileIR fork")
def test_native_effectful_write_to_private_aliases():
    _check_private_aliases(DEVICE, "inductor")
    _check_private_read(DEVICE, "inductor")
    _check_exposed_storage(DEVICE, "inductor")
    _check_mixed_destinations(DEVICE, "inductor")
