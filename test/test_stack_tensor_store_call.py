"""``hl.store`` through a stack tensor: what the call takes.

``hl.store(tensors, index, value, extra_mask=...)`` is the spelling of a
store through a stack tensor (``hl.stacktensor_like``) under an
``extra_mask``.  Of its value the call takes what ``tensors[index] = value``
takes, a tensor of the stack's rank or a number, and fails as the subscript
form does otherwise: it adds the mask and nothing else.  The rank is the one
the subscript form's rule counts (``StackTensorType.propagate_setitem``), so
the two spellings take the same value at every index.

A backend takes the call where its ``takes_stack_tensor_store_calls`` says
so, which is CuTe alone.  Under every other backend the call ends as it did
before any backend took it, in ``NotInsideKernel`` while the kernel's types
are propagated, and the subscript form is the spelling of a store without a
mask: the last test holds both under Triton.  A kernel that ``torch.compile``
captures is refused the call by name, in every spelling of its arguments,
where it ended in the same ``NotInsideKernel``.  Under every backend a kernel
whose only effects are stores through a stack tensor by the subscript is
captured, and runs wherever the captured graph runs as it is; it is refused
by name where a ``torch.compile`` backend makes that graph functional, the
step after which an AOT backend removes a call that declares no effect.  The
refusal of the call and the capture's record of such a kernel read the
kernel's own source: a function outside the kernel binds no store through a
stack tensor.

The stack-tensor capture cases bind on the CPU. The direct keyword
mutation checks also run the generated kernel in the Triton interpreter and
through native Inductor on CUDA, checking caller storage and returned identity.
Which kernel with a store under an ``extra_mask`` CuTe then compiles is the
question of its list of forms (``test/test_cute_second_reads.py``), and the
list is shorter than the rule.
"""

from __future__ import annotations

import ast
import sys
from types import ModuleType

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.backends.registry import lookup_backend
from torch._dynamo.eval_frame import remove_from_cache
from torch._dynamo.exc import BackendCompilerFailed
from torch._functorch.aot_autograd import make_boxed_func
from torch._inductor.utils import fresh_cache
from torch._inductor.utils import run_and_get_code
from torch.utils.checkpoint import checkpoint

import helion
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler._dynamo.config_digest import CONFIGS_AND_SETTINGS
from helion._compiler._dynamo.variables import _HOST_SEMANTIC_FINGERPRINT
from helion._compiler._dynamo.variables import _HOST_SEMANTIC_INPUT_NORMALIZATION
from helion._compiler._dynamo.variables import _REQUIRES_ISOLATED_LOWERING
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
    """The subscript form bound before the call took a stack tensor; where
    the device IR is traced, such an index looks like its tile."""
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
def test_a_call_under_a_mask_refuses_a_block_size_as_its_index() -> None:
    """The subscript form with such an index bound before, and its store is
    the tile's; a store under a mask has no such form to keep, and is not
    let into the two readings of one index."""
    with pytest.raises(exc.TypeInferenceError, match="no tile's block size as an"):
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
    """Only a tile's block size has the two readings: a store under a mask
    takes every other index the subscript form takes."""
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
    """``torch.compile`` captures a kernel by the values it returns and the
    params it writes in place.  A store through a stack tensor is neither, so
    the capture refuses the call by name, with a mask and without one, where
    it ended in ``NotInsideKernel`` before a backend took the call.  It reads
    the call's ``tensor`` argument as the callee receives it: out of a
    starred tuple and out of a ``**`` dict too, under a second name of the
    call and in a function of the kernel."""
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


# What main's capture records of a kernel that returns nothing; of one that
# returns a value it records "direct_aliases" too.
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
    direct logical-tensor case (KNOWN_GAPS.md, torch-compile-drops-keyword-stores).
    Its ordinary mutation record still contains no written parameter.  The mark is the one thing added to what main records."""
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
def test_refuse_resultless_unrecorded_container_store() -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def write(items, src):
        dst = items[0]
        off = src.storage_offset()
        for t in hl.tile(4, block_size=4):
            dst[t] = src[t] + off + 1

    def step(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        write((dst,), src)
        return dst.clone()

    args = (torch.zeros(4), torch.arange(4.0))
    with (
        cpu_render_target(),
        pytest.raises(
            BackendCompilerFailed, match="cannot preserve a write to a container"
        ),
    ):
        torch.compile(step, backend="aot_eager", fullgraph=True)(*args)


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
    """The capture's refusal of the call and its record of a kernel of
    subscript stores alone read the kernel's own source, in which a function
    of the kernel is typed with it.  A function outside the kernel takes no
    stack tensor and makes none, under every backend, so no store through one
    stands where the capture does not read.  Should such a function bind one
    day, this test fails, and the capture has to read it."""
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
        backing = torch.arange(5.0)
        actual = torch.compile(spread, backend="aot_eager", fullgraph=True)(
            backing[1:], torch.tensor([9.0])
        )
        torch.testing.assert_close(actual, torch.arange(1.0, 5.0))
        torch.testing.assert_close(backing[1:], torch.ones(4))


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
        assert spec["mutated_inputs"] == []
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


@helion.kernel(static_shapes=True, autotune_effort="none")
def _existing_runtime_result(items: tuple[torch.Tensor, ...], src: torch.Tensor):
    out = items[0]
    fresh = torch.empty_like(src)
    for t in hl.tile(out.numel(), block_size=4):
        hl.store(tensor=out, index=[t], value=src[t] + 1)
        fresh[t] = src[t] + 2
    return {"value": out if src.storage_offset() == 0 else fresh}


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires the functional Helion HOP"
)
def test_runtime_selected_output_keeps_the_existing_capture(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def read(out, src):
        return _existing_runtime_result((out,), src)["value"]

    call = torch.compile(read, backend="aot_eager", fullgraph=True)
    with cpu_render_target():
        base = torch.arange(5, dtype=torch.float32)
        for source, same in ((base[:4], True), (base[1:], False)):
            out = torch.zeros(4)
            got = call(out, source)
            assert (got is out) == same
            torch.testing.assert_close(got, source + (1 if same else 2))
            torch.testing.assert_close(out, source + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires HOP functionalization"
)
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="torch-compile-drops-keyword-stores"
)
def test_discarded_runtime_selected_output_can_lose_a_keyword_write(
    monkeypatch,
) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def drop(out, src):
        _existing_runtime_result((out,), src)
        return out

    with cpu_render_target():
        src = torch.arange(5, dtype=torch.float32)[1:]
        out = torch.zeros_like(src)
        got = torch.compile(drop, backend="aot_eager", fullgraph=True)(out, src)
        torch.testing.assert_close(got, src + 1)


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


@pytest.mark.cuda
@skipUnlessTritonBarriers
@pytest.mark.skipif(
    not _a_backend_is_handed_the_call(), reason="requires native Helion HOP lowering"
)
def test_native_keyword_writer_binds_its_shared_read_for_barriers() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def call(scratch, read, out):
        _keyword_cross_lane(scratch, read, out)
        return out

    source = torch.arange(64 * 128, device=DEVICE, dtype=torch.float32).reshape(64, 128)
    counts = []
    for aliased in (False, True):
        scratch = source.clone()
        read = scratch if aliased else source + 3
        expected = (source * 2 if aliased else read).roll(64, 1)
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
    assert counts[1] > counts[0]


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
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="torch-compile-drops-keyword-stores"
)
def test_unrecorded_resultless_keyword_layout_observer(monkeypatch) -> None:
    use_triton_cpu_interpreter(monkeypatch)

    def apply(src, out):
        _layout_dependent_keyword_write(src, out)
        return out

    with cpu_render_target():
        src = torch.arange(4, dtype=torch.float32)
        out = torch.zeros_like(src)
        torch.testing.assert_close(
            torch.compile(apply, backend="aot_eager", fullgraph=True)(src, out), src + 1
        )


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
