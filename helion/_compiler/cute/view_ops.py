"""CuTe-backend codegen for ops defined in ``helion.language.view_ops``.

Backend-specific codegen bodies live here (not in the backend-neutral language
module).  Importing this module runs the ``@_decorators.codegen(op, "cute")``
registrations; ``view_ops`` imports it at the bottom so registration keeps the
same eager timing as before.
"""

from __future__ import annotations

import ast
import inspect
import math
from typing import TYPE_CHECKING

import torch

from ... import exc
from ...language import _decorators
from ...language import memory_ops
from ...language._tracing_ops import _get_symnode
from ...language._tracing_ops import _host_tensor
from ...language._tracing_ops import _if
from ...language._tracing_ops import _new_var
from ...language.atomic_ops import ATOMIC_OPS
from ...language.inline_asm_ops import inline_asm_elementwise
from ...language.scan_ops import _associative_scan
from ...language.tile_ops import tile_begin
from ...language.tile_ops import tile_index
from ...language.view_ops import join
from ...language.view_ops import split
from ...language.view_ops import subscript
from ..ast_extension import expr_from_string
from ..ast_read_writes import HELION_LANE_ORDERED_ATTR
from ..compile_environment import CompileEnvironment
from .dtypes import CUTLASS_DTYPE_NAME
from .dtypes import CUTLASS_UNSIGNED_DTYPE_NAMES
from .handler_ops import promoted_stack_operands
from .handler_ops import unsigned_word_numeric_expr
from .state import cute_codegen_state
from .target_facts import static_smem_budget
from .tile_packing import refuse_packed_staging

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..aten_lowering import LoweringContext
    from ..device_function import Argument
    from ..device_function import DeviceFunction
    from ..generate_ast import GenerateAST
    from ..helper_function import CodegenInterface
    from ..inductor_lowering import CodegenState
    from .cute_reshape import LeafResolver

# Casts keep each thread's element in place; ``hl.split`` looks through them to
# re-read the loaded tile.
_CAST_TARGETS = frozenset(
    {
        torch.ops.aten._to_copy.default,
        torch.ops.prims.convert_element_type.default,
    }
)

# The exchange buffer is a static ``alloc_smem``: 48 KiB, the static limit on
# sm_8x and a conservative cap from sm_90 (``static_smem_budget``).
_SPLIT_SMEM_BUDGET_BYTES = static_smem_budget()


@_decorators.codegen(subscript, "cute")
def _(state: CodegenState) -> ast.AST:
    # CuTe kernels currently execute scalarized pointwise code, so shape-only
    # indexing used for broadcast setup is a no-op.
    return state.ast_arg(0)


def _may_write_loaded_tensor(
    node: torch.fx.Node,
    load_node: torch.fx.Node,
    runtime_proof: Callable[[torch.Tensor, torch.Tensor], bool] | None = None,
) -> bool:
    """Whether the operation ``node`` is a store or an atomic that can target the
    tensor of ``load_node``.

    Default-deny: a write counts unless every possible host-storage origin pair
    is proved disjoint (``tensors_have_proven_disjoint_storage``, with its
    ``runtime_proof``).  Fresh allocations and bound input-span guards are useful
    only while their provenance remains valid; disjoint syntactic roots alone are
    insufficient.  Any store through a stack tensor's pointer table counts, and
    so does any write when the loaded value is not a host tensor.
    """
    from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage

    if node.op != "call_function" or not node.args:
        return False
    if node.target is not memory_ops.store and node.target not in ATOMIC_OPS:
        return False
    tensors = (load_node.args[0], node.args[0])
    values = [
        tensor.meta.get("val")
        for tensor in tensors
        if isinstance(tensor, torch.fx.Node) and tensor.target is _host_tensor
    ]
    loaded, written = values if len(values) == 2 else (None, None)
    return not (
        isinstance(loaded, torch.Tensor)
        and isinstance(written, torch.Tensor)
        and tensors_have_proven_disjoint_storage(
            CompileEnvironment.current(), loaded, written, runtime_proof=runtime_proof
        )
    )


def nodes_run_by(
    cg: GenerateAST, nodes: Iterable[torch.fx.Node]
) -> Iterator[torch.fx.Node]:
    """Visit the loops and branches reached by this config, in program order."""
    from ..device_ir import control_flow_child_graph_ids

    for node in nodes:
        yield node
        children = control_flow_child_graph_ids(node)
        if node.target is _if:
            taken = cg.device_function.constexpr_taken_graph_id(node)
            if taken is not None:
                children = (taken,)
        for graph_id in children:
            yield from nodes_run_by(cg, cg.get_graph(graph_id).graph.nodes)


def _kernel_accesses(cg: GenerateAST) -> Iterator[torch.fx.Node]:
    for root in cg.host_function.device_ir.root_ids:
        yield from nodes_run_by(cg, cg.get_graph(root).graph.nodes)


def _tensor_written_anywhere(cg: GenerateAST, load_node: torch.fx.Node) -> bool:
    """True unless no store or atomic in the kernel can target the loaded tensor.

    The re-reads for ``hl.split`` and the serial-K matmul happen after the
    load, at elements other threads loaded, so any write to the same storage
    (in this graph or a nested loop graph, before or after the load, by any
    thread) could change what they observe; be conservative and refuse the
    re-read whenever the tensor may be written at all
    (``_may_write_loaded_tensor``).  A loaded value that is not a host tensor is
    treated as written.
    """
    tensor = load_node.args[0]
    if not (isinstance(tensor, torch.fx.Node) and tensor.target is _host_tensor):
        return True
    return any(
        _may_write_loaded_tensor(node, load_node) for node in _kernel_accesses(cg)
    )


def record_rereads(cg: CodegenInterface, *loads: torch.fx.Node) -> None:
    """Commit the alias checks only once a lowering emits these reads.

    Matching a shape chain can fail on its last leaf. Similarly a matmul
    can try several schedules before it chooses one. None of the other
    candidates may require a copy or reject an overlapping launch.
    """
    from ..generate_ast import GenerateAST

    if calls_are_checked(CompileEnvironment.current()):
        return
    assert isinstance(cg, GenerateAST)
    for node in _kernel_accesses(cg):
        if node.target is memory_ops.store or node.target in ATOMIC_OPS:
            for load in loads:
                if _may_write_loaded_tensor(node, load, no_call_is_asked):
                    record_reread_writer(cg, load, node)


def record_reread_writer(
    cg: GenerateAST, load: torch.fx.Node, write: torch.fx.Node
) -> None:
    source, target = load.args[0], write.args[0]
    assert isinstance(source, torch.fx.Node) and isinstance(target, torch.fx.Node)
    writers = cute_codegen_state(cg).reread_writers
    writers.setdefault(source.meta["val"], set()).add(target.meta["val"])


def _reads_before_writes(
    cg: GenerateAST, source: torch.Tensor, target: torch.Tensor
) -> bool:
    """Whether a private launch argument can supply every read of source.

    A snapshot is valid for a read-only argument loaded before the
    destination is touched. A load in a loop could observe the preceding
    iteration's writes. Keep the disjointness check for such a pair.
    """
    from ..loop_dependency_checker import implicit_index_reads

    def statements(nodes: Iterable[torch.fx.Node]) -> Iterator[torch.fx.Node]:
        # A folded branch executes its statements once in their original
        # order. A loop or a runtime choice stays a single conservative unit.
        for node in nodes:
            if node.target is _if:
                taken = cg.device_function.constexpr_taken_graph_id(node)
                if taken is not None:
                    yield from statements(cg.get_graph(taken).graph.nodes)
                    continue
            yield node

    # Only visit graphs that the selected config runs. Treat a loop as
    # one operation: an input used throughout a read-only loop can still
    # be copied ahead of a later write, but never across loop iterations.
    read = written = False
    for root in cg.host_function.device_ir.root_ids:
        for statement in statements(cg.get_graph(root).graph.nodes):
            reads_here = False
            for node in nodes_run_by(cg, (statement,)):
                if (
                    node.target is memory_ops.load
                    and _tensor_of(node.args[0]) is source
                ):
                    reads_here = True
                if any(
                    index is source
                    for index in implicit_index_reads(node, cg.host_function)
                ):
                    reads_here = True
                if node.target is memory_ops.store or node.target in ATOMIC_OPS:
                    dest = _tensor_of(node.args[0])
                    if (
                        dest is None
                        or dest.untyped_storage() is source.untyped_storage()
                    ):
                        return False
                    if dest is target:
                        written = True
            if reads_here:
                if written:
                    return False
                read = True
    return read and written


# This helper is emitted into the unversioned AOT module itself. It cannot
# import the binding's runtime guards. Check the byte spans of the views,
# including overlapping storages with different base pointers. Copy the
# span as a flat buffer to preserve non-dense and zero strides.
_REREAD_INPUT = """
{apart_source}

def {span}(tensor):
    size = 1
    dim = 0
    for extent in tensor.shape:
        if extent == 0:
            return 0
        size += (extent - 1) * tensor.stride(dim)
        dim += 1
    return size

def {helper}(source, writers):
    start = source.data_ptr()
    size = {span}(source)
    end = start + size * source.element_size()
    snapshot = False
    for dest, can_copy in writers:
        other = dest.data_ptr()
        if (source.device != dest.device or not size or not dest.numel()
                or end <= other or other + {span}(dest) * dest.element_size() <= start):
            continue
        if start != other and {apart}(source, dest):
            continue
        if not can_copy:
            from builtins import ValueError
            raise ValueError("Tensor aliasing invalidates a CuTe standalone reread")
        snapshot = True
    if snapshot:
        flat = source.detach().as_strided((size,), (1,))
        return flat.clone().as_strided(source.shape, source.stride())
    return source
"""


def standalone_reread_arg(fn: DeviceFunction, arg: Argument, host_str: str) -> str:
    """Check just the launch operands that the device rereads.

    Embed the binding's proof for views as well: interleaved columns of
    one buffer can have overlapping byte spans and no common element.
    """
    from ..device_function import TensorArg
    from ..runtime_tensor_guards import elements_lie_apart

    writers = cute_codegen_state(fn.codegen).reread_writers
    if not isinstance(arg, TensorArg) or arg.fake_value not in writers:
        return host_str
    source = arg.fake_value
    checks = [
        f"({other.host_str()}, {_reads_before_writes(fn.codegen, source, other.fake_value)})"
        for other in fn.arguments
        if isinstance(other, TensorArg) and other.fake_value in writers[source]
    ]
    if not checks:
        return host_str
    helper = fn.reserve_module_helper_name(
        "_cute_reread_input", "_helion_reread_input", standalone_reread_arg
    )
    span = fn.reserve_module_helper_name(
        "_cute_reread_span", "_helion_reread_span", standalone_reread_arg
    )
    apart = ast.parse(inspect.getsource(elements_lie_apart)).body[0]
    assert isinstance(apart, ast.FunctionDef)
    apart.name = fn.reserve_module_helper_name(
        "_cute_reread_apart", "_helion_reread_apart", standalone_reread_arg
    )
    # A host function in the exported module can shadow a builtin.
    imports = ast.parse("from builtins import divmod, max, reversed, sorted, sum, zip")
    apart.body[1:1] = imports.body
    fn.codegen.ensure_module_statements(
        _REREAD_INPUT.format(
            helper=helper, span=span, apart=apart.name, apart_source=ast.unparse(apart)
        ),
        generated_helpers=True,
    )
    return f"{helper}({host_str}, ({', '.join(checks)},))"


def _tensor_written_until(
    cg: GenerateAST,
    load_node: torch.fx.Node,
    store_node: torch.fx.Node,
    *,
    store_counts: bool = True,
) -> bool:
    """Whether anything between ``load_node`` and the store ``store_node`` of its graph
    can change elements that another thread or lane loaded: a store or an atomic, also
    one that a loop or a branch between the two runs, and with ``store_counts`` the
    store itself.  A store that puts the loaded value back in its place changes none.

    Code that asks no call which arguments share memory
    (``CompileEnvironment.storage_facts_enforced``) takes any two of them as one."""
    from ..device_ir import control_flow_child_graph_ids

    env = CompileEnvironment.current()
    proof = None if env.storage_facts_enforced else no_call_is_asked

    def writes(node: torch.fx.Node) -> bool:
        if node.target is memory_ops.store and node.args[:3] == (
            *load_node.args[:2],
            load_node,
        ):
            return False
        return _may_write_loaded_tensor(node, load_node, proof) or any(
            writes(inner)
            for graph_id in control_flow_child_graph_ids(node)
            for inner in cg.get_graph(graph_id).graph.nodes
        )

    node = load_node.next
    while node is not store_node:
        assert node.op != "root"
        if writes(node):
            return True
        node = node.next
    return store_counts and writes(store_node)


# What a kernel compiles that holds one of the two forms this backend takes
# only since this change.  A store through a stack tensor under an
# ``extra_mask`` has no other spelling than ``hl.store``, which takes a stack
# tensor only now, and a scan of unsigned elements across warps compiles only
# since the totals it reloads take their type: no kernel with either compiled
# before.  Such a kernel compiles in the forms below alone, each of them held
# by a test beside the store or the scan (``test_cute_second_reads.py``), and
# anything else in it is refused by name.  A kernel without the two is asked
# nothing here: it is lowered as it was.  That holds for ``hl.store`` through
# a stack tensor without an ``extra_mask`` too, a call that is taken only
# since this change as well: it is traced to the node of ``tensors[i] = v``
# and its kernel is that statement's, with whatever main compiles beside
# such a store.
#
# The forms are those of the kernels the two were added for, and no more.
# For the store: kernels that move the elements of a row through one device
# address, under masks of no dim; and a kernel that scatters the rows of a
# tile through a table of addresses that it loads over that tile, which
# brings the table, a mask with a tile's dim or, by a view, a dim of one
# element, and an operand of no dim beside one of a tile's.  For the scan: a
# kernel that loads, scans and stores.  The store into a tensor without a
# mask is main's ordinary store.
#
# The kernel of the masked store:
#
# - One device loop: one root graph, with no loop, branch, reduction or scan
#   in it.
# - ``hl.load`` of a tensor, under an ``extra_mask`` or without, and
#   ``hl.store`` into one.  Under an ``extra_mask``, ``hl.load`` through a
#   stack tensor of one device address, and ``hl.store`` through a stack
#   tensor of one device address or of a pointer table of one dim, a
#   tile's.  The members of a stack tensor have one dim.  Its address
#   depends on no load at a tensor of indices, by its value, by the mask it
#   is loaded under or by a condition that picks it: the bound of such a
#   load gives zero to a lane whose index lies behind the tensor, and the
#   zero would be taken for an address (``_depends_on_a_load_at_indices``).
#   A load under an ``extra_mask`` that the kernel computes from tiles gives
#   the zero the kernel asks for.  And it is loaded from tensors that are
#   proven disjoint from every tensor the kernel stores into: not from such
#   a tensor or a view of it that the kernel's host code takes, overlapping
#   or not, and from another argument only where the bind proves that the
#   call gives the two no memory in common; code for a module that asks no
#   call for that (``CompileEnvironment.storage_facts_enforced``: the
#   ahead-of-time cache's standalone module without a structural policy)
#   takes no address from another argument.  What the kernel has stored is not
#   read off the graphs
#   (``_loaded_from_a_tensor_the_kernel_may_store_into``).
# - A subscript with one position for each dim of its tensor, each known to
#   stay inside its dim by numbers of the bind: a tile whose loop begins at
#   zero or above and ends at most at the dim's length
#   (``cute_tile_begins_at_zero_or_above``, ``cute_tile_ends_within``); a
#   number that Python's indexing takes there; a scalar index as the trace
#   hands it over, the begin of such a tile (``_scalar_stays_inside``); or a
#   tile's index plus numbers that cannot take it below zero or out of the
#   index type (``cute_shifted_tile_index_stays_in_its_type``), of which the
#   access's own mask asks ``index < size``.  A tile is masked by the end of
#   its own loop and a scalar by nothing, so the dim's length is asked as a
#   Python int, which every size is under static shapes.  Under dynamic
#   shapes a size is a ``SymInt``, a symbol or, where the kernel has
#   specialized it, a number, and proves neither: a tile at a dim is off
#   the list there.  A store into a tensor takes no index of a tile plus
#   numbers, and an access through a stack tensor no number and no scalar
#   index.
# - Pointwise arithmetic, ``torch.where``, a number made a tensor (by
#   ``torch.full``, or as an operand of ``torch.where``), a value bound to a
#   second name, a tile's begin and index, inline assembly that the kernel
#   declares pure, and a view that only inserts dims of one element.  The
#   value bound to a second name is one that the kernel loads or computes:
#   a host tensor's second name is refused wherever the trace keeps it (a
#   mask or an operand computed from it, the size of a tile whose first use
#   it stands in front of).  Main asks the direct users of a host tensor
#   for a load, and here that is the second name: nothing loads the tensor,
#   and the render would name it.
# - Each dim of an operand is its result's tile's at that place, and each dim
#   of an ``extra_mask`` its access's tile's or the number 1 (``_fits``); an
#   operand and a mask may have fewer dims.  A stored value has the dims of
#   its destination, tile for tile.  A value and a mask are tensors that
#   the kernel loads or computes, not a host tensor as it is, and no two
#   dims of an access are one tile's.  A tile's dim is told by the symbol
#   of its block size (``_tile_of``): a dim as long as a tile's begin, end,
#   id or count is no tile's.
# - A load through a stack tensor returns no unsigned integers, nor the
#   bytes of a dtype that generated code holds as unsigned bytes.  What it
#   returns goes into a tensor as it is loaded only where the kernel has
#   computed the stack tensor's address: where the address is itself a
#   load, the store can use the pointer-table copy lowering. The masked
#   store classifier conservatively excludes this value form.
#
# The kernel of the scan: one device loop that loads tensors at tiles, scans
# one tensor once (``hl.associative_scan`` of a tensor, not of a tuple of
# them, with its combine function, pointwise arithmetic in a graph of its
# own) and stores into tensors at tiles, each tile known to stay inside its
# dim as above: no ``extra_mask``, no stack tensor, no inline assembly,
# nothing else.
#
# A form that is off the list at the masked store's own access (its stack
# tensor, its index, the dims of its value and of its mask, a loop or a
# branch around it) is refused at the store, and any other with the way out,
# a kernel of its own for the store.  That kernel takes the store's access
# along: a value or a mask reaches it in a tensor that the other kernel
# wrote, an index does not (a tensor of indices that the kernel loads is off
# the list).  The scan's own accesses, the loads it scans and the stores of
# what it returns, as they are or through a view, a second name or
# arithmetic between, and a tuple for its input are refused at the scan in
# the same way (``_the_scans_own_accesses``), where the device loop holds
# one scan: beside a second one, the way out is the first step.  They are at
# tiles: a tile's index plus numbers at one of them is refused there too.
#
# Who holds a list: what the kernel does, since when it compiles, the way
# out, what a refusal at the store's or the scan's own access names, and the
# list in a refusal's words.
_MASKED_STACK_STORE = (
    "stores through a stack tensor under an extra_mask",
    "hl.store takes a stack tensor",
    "Run the masked store in a kernel of its own",
    "the store through a stack tensor under its extra_mask: such a store",
    (
        "one device loop; hl.load and hl.store of tensors and, under an "
        "extra_mask, through a stack tensor of one device address or, at the "
        "store, of a pointer table over a tile, the address depending on no "
        "load at a tensor of indices and loaded from tensors that are proven "
        "disjoint from those the kernel stores into; one position for each "
        "dim, a tile, a scalar index, a number or, but at a store into a tensor, a "
        "tile's index plus numbers, each known to stay inside its dim by "
        "numbers of the bind; pointwise arithmetic, torch.where, a number "
        "made a tensor and inline assembly declared pure; views that insert dims of "
        "one element; operands and masks whose dims are their place's tile's, "
        "a mask's also of one element, and values with the dims of their "
        "destination, a value and a mask loaded or computed in the kernel"
    ),
)
_UNSIGNED_WARP_SCAN = (
    "scans unsigned elements across warps",
    "the totals of such a scan take their type",
    "Run the scan in a kernel of its own",
    "the scan of unsigned elements across warps: such a scan",
    (
        "one device loop that loads tensors at tiles, scans one tensor once "
        "and stores into tensors at tiles, each tile known to stay inside its "
        "dim by numbers of the bind"
    ),
)
_STORE_KERNEL_TARGETS = frozenset(
    {
        _get_symnode,
        _host_tensor,
        _new_var,
        tile_begin,
        tile_index,
        torch.ops.aten.full.default,
        torch.ops.aten.scalar_tensor.default,
        torch.ops.aten.where.self,
    }
)
# The device loop of the scan's kernel holds the scan between its loads and
# its stores; its arithmetic is the combine function's.
_SCAN_KERNEL_TARGETS = frozenset({_get_symnode, _host_tensor})
_UNLISTED_TRACING_OPS = {
    "_and": "`and`, `or` or `not` on a value of the device",
    "_constant_tensor": "torch.tensor",
    "_for_loop": "a loop inside the device loop",
    "_for_loop_step": "a loop inside the device loop",
    "_if": "a branch in device code",
    "_mask_select": "a value carried around a loop",
    "_mask_to": "a dot or a reduction",
    "_new_var": "a value bound to a second name",
    "_not": "`and`, `or` or `not` on a value of the device",
    "_or": "`and`, `or` or `not` on a value of the device",
    "_phi": "a branch in device code",
    "_while_loop": "a while loop in device code",
}
_UNLISTED_GRAPHS = {
    "ForLoopGraphInfo": "a loop inside the device loop",
    "HelperFunctionGraphInfo": "a function that device code calls",
    "IfGraphInfo": "a branch in device code",
    "ReductionLoopGraphInfo": "a reduction",
    "WhileLoopGraphInfo": "a while loop in device code",
}
_UNSIGNED_DTYPES = frozenset({torch.uint8, torch.uint16, torch.uint32, torch.uint64})
_STACK_ACCESS_BESIDE_THE_SCAN = "an access through a stack tensor"
_STACK_ACCESS_WITHOUT_A_MASK = "an access through a stack tensor without an extra_mask"
_OPERAND_OFF_ITS_RESULT = "an operand with a dim that is not its result's"
_NOT_ONE_POSITION_A_DIM = (
    "a subscript with a slice or None, or with fewer positions than its tensor has dims"
)
_INDEXED_STORE_INTO_A_TENSOR = (
    "a store at a tensor of indices that goes through no stack tensor"
)
_UNPROVEN_SHIFTED_INDEX = (
    "a tile's index with a shift that may take it below zero or out of the index type"
)
_TILE_FROM_BELOW_ZERO = "a tile that is not known to begin at zero or above"
_TILE_PAST_ITS_DIM = "a tile that is not known to end inside its dim"
_VIEW_BY_A_SUBSCRIPT = "a view by a subscript that holds more than full slices and None"
_SCALAR_OFF_ITS_DIM = (
    "a number or a scalar index that is not known to stay inside its dim"
)
_UNSIGNED_STACK_LOAD = (
    "a load through a stack tensor of elements that generated code holds as "
    "unsigned integers"
)
_ADDRESS_ON_A_LOAD_AT_INDICES = (
    "a stack tensor whose address depends on a load at a tensor of indices"
)
_ADDRESS_FROM_A_STORED_TENSOR = (
    "a stack tensor whose address is loaded from a tensor that is not proven "
    "disjoint from the tensors the kernel stores into"
)
_ADDRESS_FROM_ANOTHER_ARGUMENT_WITHOUT_STORAGE_FACTS = (
    "a stack tensor whose address is loaded from another argument than the "
    "tensors the kernel stores into, in code for a module that asks no call "
    "whether the two share memory (the ahead-of-time cache's standalone "
    "module without a structural policy; the bound kernel's own calls are "
    "asked, and so are those of a dependency-free export and of the cache's "
    "module under a structural policy)"
)
_HOST_TENSOR_AS_IT_IS = (
    "a host tensor given as it is, without a load, for a stored value or an extra_mask"
)
_HOST_TENSOR_BY_A_SECOND_NAME = (
    "a host tensor bound to a second name inside the device loop"
)
_AT_A_DIM_OF_ONE_ELEMENT = (
    "a tile, or a tile's index plus numbers, at a dim of one element"
)
_A_TUPLE_FOR_A_SCAN = "a tuple of tensors for a scan's input"
_STACK_ACCESS_AT_A_SCALAR = (
    "an access through a stack tensor at a number or a scalar index"
)
_OFF_THE_SCANS_ACCESSES = (
    "a load or a store under an extra_mask, or at another position than a tile"
)
_STORE_OF_A_LOADED_ADDRESS_LOAD = (
    "a store into a tensor of a load through a stack tensor whose address is "
    "itself a load, as it is loaded"
)


def _unlisted(
    form: str, holder: tuple[str, str, str, str, str], *, at_its_own: bool = False
) -> exc.BackendUnsupported:
    """The refusal of ``form`` in the kernel of ``holder``.  The way out it
    names is a kernel of its own for the store or the scan; a form of the
    masked store's or of the scan's own access (``at_its_own``) has none,
    since the store or the scan is what is refused."""
    holds, since, advice, own, forms = holder
    if at_its_own:
        return exc.BackendUnsupported(
            "cute",
            f"{form} at {own} compiles only since {since}, and only in the "
            f"forms listed for its kernel ({forms})",
        )
    return exc.BackendUnsupported(
        "cute",
        f"{form} in a kernel that {holds}: such a kernel compiles only since "
        f"{since}, and only in the forms listed for it ({forms}). {advice}",
    )


def _spelled(target: object) -> str:
    """What an operation off the list is called in its refusal."""
    name = getattr(target, "__name__", None)
    module = getattr(target, "__module__", None) or ""
    if isinstance(target, torch._ops.OpOverload):
        namespace, _, operation = target._schema.name.rpartition("::")
        return f"{'torch' if namespace == 'aten' else namespace}.{operation}"
    if name is None:
        return str(target)
    if module == _get_symnode.__module__:
        return _UNLISTED_TRACING_OPS.get(name, f"hl.{name}")
    if module.startswith("helion.language"):
        return f"hl.{name.lstrip('_')}"
    return f"{module.lstrip('_')}.{name}"


def _tile_of(env: CompileEnvironment, size: int | torch.SymInt) -> int | None:
    """The block of the tile whose dim ``size`` is; None for any other dim (a
    number, a size of a tensor).  A tile's dim is its block size: the
    tile's begin, end, id and count are scalars of the same block, and a
    dim of such a length (``torch.full((tile.begin,), ...)``) is no
    tile's."""
    from ..indexing_strategy import is_block_size_index

    if not is_block_size_index(size):
        return None
    block_id = env.get_block_id(size)
    if block_id is None or env.block_sizes[block_id].reduction:
        return None
    return block_id


def _same_tile(
    env: CompileEnvironment, have: int | torch.SymInt, want: int | torch.SymInt
) -> bool:
    """Whether ``have`` and ``want`` are the dim of one tile.

    A dim is told by its tile, not by its length, and a dim of no tile is the
    dim of nothing else: the list takes no equality of two sizes from the
    shape environment.  The trace asks it whether two block sizes are equal
    wherever values of two tiles meet (the broadcast of ``x[rows] +
    y[columns]``, the merge of a name assigned in two arms), the environment
    answers by their hints, which are equal, and from there on
    ``known_equal`` holds the two sizes equal: the backend then computes the
    value once in each lane of the one tile and stores it along the other.
    """
    tile = _tile_of(env, have)
    return tile is not None and tile == _tile_of(env, want)


def _fits(
    env: CompileEnvironment,
    shape: Sequence[int | torch.SymInt],
    dims: Sequence[int | torch.SymInt],
    *,
    or_one_element: bool = False,
) -> bool:
    """Whether each dim of ``shape``, aligned at the last, is the tile's dim
    of ``dims`` at its place; with ``or_one_element``, or the number 1."""
    return len(shape) <= len(dims) and all(
        (or_one_element and isinstance(have, int) and have == 1)
        or _same_tile(env, have, want)
        for have, want in zip(reversed(shape), reversed(dims), strict=False)
    )


def _operands_fit_their_result(env: CompileEnvironment, node: torch.fx.Node) -> bool:
    """Whether every tensor that ``node`` computes from fits its result."""
    from ..inductor_lowering import lowering_input_nodes

    result = node.meta["val"]
    if isinstance(result, (list, tuple)):
        result = next(
            (value for value in result if isinstance(value, torch.Tensor)), None
        )
    if not isinstance(result, torch.Tensor):
        return True
    return all(
        _fits(env, value.shape, result.shape)
        for source in lowering_input_nodes(node)
        if isinstance(value := source.meta.get("val"), torch.Tensor)
    )


def _held_as_unsigned(dtype: torch.dtype) -> bool:
    """Whether generated code holds an element of ``dtype`` as an unsigned
    integer: an unsigned dtype, or one it spells as its unsigned byte (the
    packed ``float4_e2m1fn_x2``).  A read through a device pointer types such
    an element as the signed integer of its width."""
    return (
        dtype in _UNSIGNED_DTYPES
        or CUTLASS_DTYPE_NAME.get(dtype) in CUTLASS_UNSIGNED_DTYPE_NAMES
    )


def _tensor_of(holder: object) -> torch.Tensor | None:
    """The tensor that the node ``holder`` computes; None for a number, a
    scalar of the device and no node."""
    if not isinstance(holder, torch.fx.Node):
        return None
    value = holder.meta["val"]
    return value if isinstance(value, torch.Tensor) else None


def _is_stack_load_of_a_loaded_address(holder: object) -> bool:
    """Whether ``holder`` is an ``hl.load`` through a stack tensor whose
    address is an ``hl.load``. This is the form the pointer-table copy
    lowering considers at the store."""
    if not (
        isinstance(holder, torch.fx.Node)
        and holder.op == "call_function"
        and holder.target is memory_ops.load
        and isinstance(holder.args[0], tuple)
    ):
        return False
    address = holder.args[0][1]
    return (
        isinstance(address, torch.fx.Node)
        and address.op == "call_function"
        and address.target is memory_ops.load
    )


def _host_tensor_node(holder: object) -> torch.fx.Node | None:
    """The node of the host tensor that ``holder`` is as the kernel names it,
    by that name or by a second one, with no load in front of it; None for
    anything else."""
    while isinstance(holder, torch.fx.Node) and holder.target is _new_var:
        holder = holder.args[0]
    if isinstance(holder, torch.fx.Node) and holder.target is _host_tensor:
        return holder
    return None


def _is_host_tensor(holder: object) -> bool:
    return _host_tensor_node(holder) is not None


def _depends_on_a_load_at_indices(node: torch.fx.Node) -> bool:
    """Whether ``node`` is, or is computed from, a load at a tensor of
    indices: by its value, by the ``extra_mask`` it is loaded under or by a
    condition that picks it.  The bound of such a load asks ``index < size``
    and gives zero to a lane whose index lies behind its tensor: taken for a
    device address, or for the mask an address is loaded under, the zero is
    stored through or loaded from.  (A load under an ``extra_mask`` that the
    kernel computes from tiles gives the zero that the kernel asks for.)"""
    behind, seen = [node], set()
    while behind:
        current = behind.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.op == "call_function" and current.target is memory_ops.load:
            positions = current.args[1]
            assert isinstance(positions, (list, tuple))
            if any(_tensor_of(position) is not None for position in positions):
                return True
        behind.extend(current.all_input_nodes)
    return False


def calls_are_checked(env: CompileEnvironment) -> bool:
    """Whether every call of the generated code is checked for arguments that share
    memory.  The standalone module of the ahead-of-time cache checks none, and a binding
    that the cache has taken runs only what that module can hold."""
    exported = env.per_call_facts_released and env.config_spec.unversioned_aot_code
    return env.storage_facts_enforced and not exported


def no_call_is_asked(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Whether two tensor arguments are proven disjoint in code that asks no
    call for its storage facts: never
    (``_loaded_from_a_tensor_the_kernel_may_store_into``)."""
    return False


def launch_storage_proof() -> Callable[[torch.Tensor, torch.Tensor], bool] | None:
    env = CompileEnvironment.current()
    if calls_are_checked(env) and not env.inputs_are_graph_buffers:
        return None
    return no_call_is_asked


def _loaded_from_a_tensor_the_kernel_may_store_into(
    cg: GenerateAST, node: torch.fx.Node, *, calls_asked: bool
) -> bool:
    """Whether a load that ``node`` is, or is computed from, reads a tensor
    that is not proven disjoint from every tensor a store of the kernel
    writes.  The stored tensor is not, nor a view of it that the kernel's
    host code takes, which is its storage in the trace whether or not the
    two overlap (no extent is read).  Two params are two storages in the
    trace whatever the call gives for them: they are disjoint where the bind
    proved it, by the storage facts that CuTe keys a kernel that stores into
    a param by (``register_tensor_alias_specializations``), so a call that
    gives the two one memory binds again and is refused.  A module that
    carries those facts as a check of its own asks each call as well: a
    dependency-free export validates them in its launcher, and the
    ahead-of-time cache's module under a structural policy exports their
    guard.  The cache's standalone module without a policy asks no call
    (``CompileEnvironment.storage_facts_enforced``: it selects by the call's
    key, in which two views of one memory are two tensors), so in its code
    two params are not proven disjoint, whatever the bind proved: that is
    the answer without ``calls_asked``.  What the kernel has stored is
    not read off the graphs: a zero that a load at a tensor of indices gave,
    stored and loaded back at a tile, would be taken for a device address."""
    from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage

    env = CompileEnvironment.current()
    runtime_proof = None if calls_asked else no_call_is_asked
    loaded: list[torch.Tensor] = []
    behind, seen = [node], set()
    while behind:
        current = behind.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.op == "call_function" and current.target is memory_ops.load:
            read = _tensor_of(_host_tensor_node(current.args[0]))
            if read is not None:
                loaded.append(read)
        behind.extend(current.all_input_nodes)
    for graph_info in cg.codegen_graphs:
        for stored in graph_info.graph.nodes:
            if stored.op == "call_function" and stored.target is memory_ops.store:
                written = _tensor_of(_host_tensor_node(stored.args[0]))
                if written is not None and not all(
                    tensors_have_proven_disjoint_storage(
                        env, read, written, runtime_proof=runtime_proof
                    )
                    for read in loaded
                ):
                    return True
    return False


def _scans_of_the_device_loop(graphs: Sequence[object]) -> list[torch.fx.Node]:
    from ..device_ir import RootGraphInfo

    return [
        node
        for graph_info in graphs
        if isinstance(graph_info, RootGraphInfo)
        for node in graph_info.graph.nodes
        if node.op == "call_function" and node.target is _associative_scan
    ]


def _the_scans_own_accesses(scan: torch.fx.Node) -> set[torch.fx.Node]:
    """The loads that the scan of the device loop scans and the stores of what
    it returns, as they are or through a view, a second name or arithmetic
    between: the accesses that a kernel of its own for the scan takes along."""
    own: set[torch.fx.Node] = set()
    behind, scanned = [scan], set()
    while behind:
        current = behind.pop()
        if current in scanned:
            continue
        scanned.add(current)
        if current.target is memory_ops.load:
            own.add(current)
        behind.extend(current.all_input_nodes)
    ahead, returned = [scan], set()
    while ahead:
        current = ahead.pop()
        if current in returned:
            continue
        returned.add(current)
        ahead.extend(current.users)
    own.update(
        node
        for node in returned
        if node.target is memory_ops.store and node.args[2] in returned
    )
    return own


def _scalar_stays_inside(cg: GenerateAST, value: object, size: object) -> bool:
    """Whether the number or the scalar index ``value`` is known to stay
    inside a dim of ``size`` elements, by the numbers of the bind: a number
    that Python's indexing takes there, or the begin of a tile (the index
    of a grid) whose loop begins at zero or above and ends at a number of at
    most ``size``.  Any other scalar is not known (a tile's end, a value of
    the device), and neither is any scalar at a dim whose ``size`` is no
    Python int: a ``SymInt`` of dynamic shapes."""
    from ..host_function import HostFunction
    from ..variable_origin import GridOrigin
    from ..variable_origin import TileBeginOrigin
    from .memory_ops import cute_tile_begins_at_zero_or_above
    from .memory_ops import cute_tile_ends_within

    if type(size) is not int:
        return False
    if type(value) is int:
        return -size <= value < size
    if not isinstance(value, torch.SymInt):
        return False
    origin_info = HostFunction.current().expr_to_origin.get(value.node.expr)
    origin = None if origin_info is None else origin_info.origin
    # The index of a grid or the begin of a tile, and no other scalar of the
    # block: a tile's end, id and count are origins of the same family.
    if not isinstance(origin, GridOrigin) or type(origin) not in (
        GridOrigin,
        TileBeginOrigin,
    ):
        return False
    return cute_tile_begins_at_zero_or_above(
        cg, origin.block_id
    ) and cute_tile_ends_within(cg, origin.block_id, size)


def _unlisted_access(
    cg: GenerateAST, node: torch.fx.Node, *, scans: bool
) -> str | None:
    """What keeps the ``hl.load`` or ``hl.store`` of ``node`` off the list:
    the stack tensor it goes through, a position of its subscript, its value
    or its mask; None for a listed access."""
    from ..indexing_strategy import is_block_size_index
    from .indexing import match_cute_shifted_tile_index
    from .memory_ops import cute_shifted_tile_index_stays_in_its_type
    from .memory_ops import cute_tile_begins_at_zero_or_above
    from .memory_ops import cute_tile_ends_within

    env = CompileEnvironment.current()
    store = node.target is memory_ops.store
    through, positions = node.args[0], node.args[1]
    mask = node.args[3 if store else 2]
    assert isinstance(positions, (list, tuple))
    # The dims of the access: the pointer table's, then one for each position
    # that is a tile or a tile's index.
    dims: list[int | torch.SymInt] = []
    if isinstance(through, tuple):
        if mask is None:
            return _STACK_ACCESS_WITHOUT_A_MASK
        like_node, pointers_node = through
        assert isinstance(like_node, torch.fx.Node)
        assert isinstance(pointers_node, torch.fx.Node)
        like, pointers = like_node.meta["val"], pointers_node.meta["val"]
        if not store and _held_as_unsigned(like.dtype):
            return _UNSIGNED_STACK_LOAD
        if like.ndim != 1:
            return "a stack tensor whose members do not have exactly one dim"
        if pointers.ndim > (1 if store else 0):
            return (
                "a store through a pointer table of more than one dim"
                if store
                else "a load through a pointer table"
            )
        # A thread takes its entry of a pointer table by its coordinate on the
        # tile's launch axis.
        if any(_tile_of(env, size) is None for size in pointers.shape):
            return "a pointer table with a dim that is no tile's"
        if _depends_on_a_load_at_indices(pointers_node):
            return _ADDRESS_ON_A_LOAD_AT_INDICES
        if _loaded_from_a_tensor_the_kernel_may_store_into(
            cg, pointers_node, calls_asked=True
        ):
            return _ADDRESS_FROM_A_STORED_TENSOR
        # What the bind proved of two arguments holds for the calls that are
        # asked which of their tensors share memory.
        if not env.storage_facts_enforced and (
            _loaded_from_a_tensor_the_kernel_may_store_into(
                cg, pointers_node, calls_asked=False
            )
        ):
            return _ADDRESS_FROM_ANOTHER_ARGUMENT_WITHOUT_STORAGE_FACTS
        dims.extend(pointers.shape)
    else:
        assert isinstance(through, torch.fx.Node)
        like = through.meta["val"]
        if scans and mask is not None:
            return _OFF_THE_SCANS_ACCESSES
    if len(positions) != like.ndim:
        return _NOT_ONE_POSITION_A_DIM
    for position, size in zip(positions, like.shape, strict=True):
        if position is None or isinstance(position, slice):
            return _NOT_ONE_POSITION_A_DIM
        value = (
            position.meta["val"] if isinstance(position, torch.fx.Node) else position
        )
        if isinstance(value, torch.Tensor):
            if scans:
                # The scan's kernel loads and stores at tiles.
                return _OFF_THE_SCANS_ACCESSES
            if value.ndim != 1 or match_cute_shifted_tile_index(position) is None:
                return "a tensor of indices that is no tile's index shifted by scalars"
            if store and not isinstance(through, tuple):
                return _INDEXED_STORE_INTO_A_TENSOR
            # An access asks ``index < size`` alone of a tensor of indices
            # (KNOWN_GAPS.md, index-tensor-out-of-bounds).
            if not cute_shifted_tile_index_stays_in_its_type(cg, position):
                return _UNPROVEN_SHIFTED_INDEX
            tile = value.shape[0]
        elif is_block_size_index(value):
            tile = value
        elif scans:
            return _OFF_THE_SCANS_ACCESSES
        elif isinstance(through, tuple):
            return _STACK_ACCESS_AT_A_SCALAR
        else:
            # A number or a scalar index takes its dim away and goes into
            # the address as it is: no mask asks a bound of it.
            if not _scalar_stays_inside(cg, value, size):
                return _SCALAR_OFF_ITS_DIM
            continue
        assert isinstance(tile, (int, torch.SymInt))
        dims.append(tile)
        block_id = env.get_block_id(tile)
        if not isinstance(value, torch.Tensor) and not (
            block_id is not None and cute_tile_begins_at_zero_or_above(cg, block_id)
        ):
            # No bound is asked of a tile, and ``[tile.index]`` alone is
            # traced to the tile: from below zero it reaches in front of the
            # tensor, or of the member that a device address points at.
            return _TILE_FROM_BELOW_ZERO
        if env.known_equal(size, 1):
            return _AT_A_DIM_OF_ONE_ELEMENT
        if not isinstance(value, torch.Tensor) and not (
            type(size) is int
            and block_id is not None
            and cute_tile_ends_within(cg, block_id, size)
        ):
            # A tile is masked by the end of its own loop: one that runs on
            # behind the dim reads or writes behind the tensor, or the
            # member.  A tile's index plus numbers is a tensor of indices,
            # of which the access's own mask asks ``index < size``.
            return _TILE_PAST_ITS_DIM
    if len({_tile_of(env, dim) for dim in dims}) != len(dims):
        # A thread has one place in a tile: two dims of one tile are reached
        # on their diagonal alone.
        return "an access two of whose dims are one tile's"
    if _is_host_tensor(node.args[2] if store else None) or _is_host_tensor(mask):
        # ``hl.store`` and ``hl.load`` do not ask of their value and their
        # mask what an operand is asked (``HostTensorDirectUsage``): the
        # render names a host tensor that the device kernel is not given.
        return _HOST_TENSOR_AS_IT_IS
    if store:
        stored = _tensor_of(node.args[2])
        if stored is None:
            return "a stored value that is no tensor"
        if not (
            len(stored.shape) == len(dims)
            and all(
                _same_tile(env, have, want)
                for have, want in zip(stored.shape, dims, strict=True)
            )
        ):
            return "a stored value whose dims are not its destination's"
        if not isinstance(through, tuple) and _is_stack_load_of_a_loaded_address(
            node.args[2]
        ):
            return _STORE_OF_A_LOADED_ADDRESS_LOAD
    if mask is not None:
        masking = _tensor_of(mask)
        if masking is None:
            return "an extra_mask that is no tensor"
        if not _fits(env, masking.shape, dims, or_one_element=True):
            return "an extra_mask with a dim that is not its access's"
    return None


def first_unlisted_form(cg: GenerateAST, *, scans: bool) -> str | None:
    """The first form of the kernel that ``cg`` generates that is not on its
    list above, by its name in a refusal; None for a kernel in listed forms
    alone.  ``scans`` is for the kernel of a scan of unsigned elements across
    warps, without it the list is the masked store's.

    The answer is read from the graphs as the trace left them and from the
    bounds of the device loop, so whether a kernel is on the list is the same
    under every config and whatever has been lowered; where a config rolls a
    reduction, which is off the list, the form named first can be another.
    The masked store's own access is asked before the kernel's other
    nodes.  It is asked inside the device loop, where the masked store or
    the scan is lowered."""
    found = _first_unlisted(cg, scans=scans)
    return None if found is None else found[0]


def _is_masked_stack_store(node: torch.fx.Node) -> bool:
    return (
        node.op == "call_function"
        and node.target is memory_ops.store
        and isinstance(node.args[0], tuple)
        and node.args[3] is not None
    )


def _first_unlisted(cg: GenerateAST, *, scans: bool) -> tuple[str, bool] | None:
    """``first_unlisted_form`` with whether the form is of the masked store's
    or of the scan's own access, which the refusal words otherwise
    (``_unlisted``)."""
    from ..device_ir import HelperFunctionGraphInfo
    from ..device_ir import RootGraphInfo
    from ..inductor_lowering import PointwiseLowering

    env = CompileEnvironment.current()
    graphs = cg.codegen_graphs
    if sum(isinstance(graph_info, RootGraphInfo) for graph_info in graphs) > 1:
        # First: the bounds of a tile are asked of the loop that is being
        # lowered, and a tile of another loop has none there.
        return "a second device loop", False
    if scans and any(
        node.op == "call_function"
        and (node.target is memory_ops.load or node.target is memory_ops.store)
        and isinstance(node.args[0], tuple)
        for graph_info in graphs
        for node in graph_info.graph.nodes
    ):
        # Before anything else of its kernel: the way out is another one.
        return _STACK_ACCESS_BESIDE_THE_SCAN, False
    if not scans:
        # The masked store's own access before the kernel's other nodes: a
        # form of it is refused at the store, without the way out of every
        # other form, a kernel of its own for the store, which takes the
        # store's access along.  A value or a mask reaches that kernel in a
        # tensor the other kernel wrote; an index does not.  It is on the
        # list as a tile or as a tile's index plus numbers alone, so a
        # tensor of indices that the kernel loads is refused here, and not
        # at its load.
        for graph_info in graphs:
            # A loop or a branch around the store is the store's too.
            around = (
                None
                if isinstance(graph_info, RootGraphInfo)
                else _UNLISTED_GRAPHS.get(type(graph_info).__name__, "a nested graph")
            )
            for node in graph_info.graph.nodes:
                if _is_masked_stack_store(node):
                    form = around or _unlisted_access(cg, node, scans=False)
                    if form is not None:
                        return form, True
    # The scan's own accesses, the loads it scans and the stores of what it
    # returns, go with the scan into a kernel of its own as well.  Whose an
    # access is is told where the device loop holds one scan; beside a second
    # one the way out is the first step.
    the_scans = _scans_of_the_device_loop(graphs) if scans else []
    alone = len(the_scans) == 1
    the_scans_own = _the_scans_own_accesses(the_scans[0]) if alone else set()
    for graph_info in graphs:
        # The scan's own accesses before the kernel's other nodes, as the
        # masked store's: a node that leads to one (a tile's index, a shift)
        # goes with it.
        for node in graph_info.graph.nodes:
            if node in the_scans_own:
                form = _unlisted_access(cg, node, scans=True)
                if form is not None:
                    return form, True
    scanned = False
    for graph_info in graphs:
        device_loop = isinstance(graph_info, RootGraphInfo)
        # The combine function of the scan is a graph of its own.
        combine = scans and isinstance(graph_info, HelperFunctionGraphInfo)
        if not (device_loop or combine):
            continue
        for node in graph_info.graph.nodes:
            if node.op != "call_function":
                continue
            target = node.target
            if target is _new_var and _is_host_tensor(node):
                # The trace keeps the name for what is computed from it (a
                # mask, an operand) or for the size of a tile, which it reads
                # off the first tensor that has it; an unused one is dropped.
                return _HOST_TENSOR_BY_A_SECOND_NAME, False
            pointwise = isinstance(node.meta.get("lowering"), PointwiseLowering)
            if scans:
                listed = pointwise if combine else target in _SCAN_KERNEL_TARGETS
            else:
                listed = (
                    pointwise
                    or target in _STORE_KERNEL_TARGETS
                    or (target is inline_asm_elementwise and node.args[4] is True)
                )
            if listed:
                # The combine function computes on one element of each stream.
                if not (combine or _operands_fit_their_result(env, node)):
                    return _OPERAND_OFF_ITS_RESULT, False
                continue
            if scans and device_loop and target is _associative_scan:
                if scanned:
                    return "a second scan", False
                if isinstance(node.args[1], (list, tuple)):
                    # Its results are subscripts of the scan's node, which
                    # are the scan's wherever it stands.
                    return _A_TUPLE_FOR_A_SCAN, alone
                scanned = True
                continue
            if target is subscript and not scans:
                index = node.args[1]
                assert isinstance(index, (list, tuple))
                if all(
                    position is None or position == slice(None) for position in index
                ):
                    continue
                return _VIEW_BY_A_SUBSCRIPT, False
            if device_loop and (
                target is memory_ops.load or target is memory_ops.store
            ):
                form = _unlisted_access(cg, node, scans=scans)
                if form is None:
                    continue
                return form, node in the_scans_own
            if target is inline_asm_elementwise:
                if scans:
                    # The scan's kernel holds no assembly, pure or not.
                    return "inline assembly", False
                # ``is_pure``, asked above: the kernel's word that the
                # assembly reads and writes its operands alone.
                return "inline assembly that the kernel does not declare pure", False
            # A node that a lowering adds for a part of its operation is
            # called by the operation.
            return _spelled(node.meta.get("orig_node", node).target), False
    for graph_info in graphs:
        if not isinstance(
            graph_info,
            (RootGraphInfo, HelperFunctionGraphInfo) if scans else RootGraphInfo,
        ):
            name = _UNLISTED_GRAPHS.get(type(graph_info).__name__, "a nested graph")
            return name, False
    return None


def refuse_unlisted_forms(cg: object, *, scans: bool = False) -> None:
    """Refuse the kernel that holds a form off its list
    (``first_unlisted_form``): the kernel of a store through a stack tensor
    under an ``extra_mask``, asked where such a store is lowered, and with
    ``scans`` the kernel of a scan of unsigned elements across warps, asked
    where the scan is lowered."""
    from ..generate_ast import GenerateAST

    if scans and not isinstance(cg, GenerateAST):
        # The codegen of a helper function, which lowers no kernel's scan.
        return
    assert isinstance(cg, GenerateAST)
    found = _first_unlisted(cg, scans=scans)
    if found is None:
        return
    form, at_its_own = found
    if not scans:
        raise _unlisted(form, _MASKED_STACK_STORE, at_its_own=at_its_own)
    raise _unlisted(form, _UNSIGNED_WARP_SCAN, at_its_own=at_its_own)


def shape_chain_rereader(
    loads: set[torch.fx.Node], *, split_pair: bool
) -> LeafResolver:
    """Collect the loads of one attempted split or moved reshape.

    The caller records them only if the whole chain resolves. A split
    keeps the thread's own mask and follows only compiler-inserted copies.
    A reshape stores the slot's element under that slot's own bounds.
    """
    from ..device_ir import copied_tensor
    from ..generate_ast import GenerateAST
    from .cute_reshape import _resolve_shape_chain_expr
    from .memory_ops import cute_reindexed_scalar_load_expr

    def leaf(
        ctx: LoweringContext, node: torch.fx.Node, flat_index: str
    ) -> ast.AST | None:
        value = node.meta.get("val")
        if node.op != "call_function" or not isinstance(value, torch.Tensor):
            return None
        source = node.args[0] if node.args else None
        if isinstance(source, torch.fx.Node):
            if node.target is torch.ops.aten.clone.default and (
                not split_pair or copied_tensor(node) is not None
            ):
                return _resolve_shape_chain_expr(ctx, source, flat_index, leaf)
            if node.target in _CAST_TARGETS:
                inner = (
                    leaf(ctx, source, flat_index)
                    if split_pair
                    else _resolve_shape_chain_expr(ctx, source, flat_index, leaf)
                )
                if inner is None:
                    return None
                return _cast_reread(ctx, inner, source, node)
        assert isinstance(ctx.cg, GenerateAST)
        if node.target is not memory_ops.load or _tensor_written_anywhere(ctx.cg, node):
            return None
        loads.add(node)
        return cute_reindexed_scalar_load_expr(
            ctx.cg, node, flat_index, keep_own_mask=split_pair
        )

    return leaf


def _cast_reread(
    ctx: LoweringContext, inner: ast.AST, source: torch.fx.Node, node: torch.fx.Node
) -> ast.AST:
    """``inner``, a re-read of ``source``, cast by ``node`` as the chain's
    cast does: an integer or a bool to a float through
    ``integer_to_float_expr``, and any other conversion by what the element
    is (``conversion_by_source_expr``: an int8 that holds -5 is 2**32 - 5 as
    a uint32, where the direct cast zero-extends it to 251; an fp8 element
    through its fp32 value; a float to uint8 as through int64; a float64 to an
    fp8 dtype as eager rounds it).  An integer that becomes a float is converted
    by the first and everything else by the second: no element takes both.
    The re-read of a ``float8_e4m3fn`` element is its byte, as the load's
    is."""
    from .handler_ops import conversion_by_source_expr
    from .handler_ops import integer_to_float_expr

    # Follow the users of the original cast, even when a split or store
    # replays it while lowering another node.
    dtype = node.meta["val"].dtype
    src = source.meta.get("val")
    src_dtype = src.dtype if isinstance(src, torch.Tensor) else None
    converted = integer_to_float_expr(
        inner, dtype, src_dtype, ctx.cg.device_function, node
    )
    if converted is None:
        converted = conversion_by_source_expr(inner, dtype, src_dtype, byte=True)
    if converted is not None:
        return converted
    return CompileEnvironment.current().backend.cast_ast(inner, dtype)


def _fold_split_halves(
    state: CodegenState,
    input_node: torch.fx.Node,
    input_shape: list[int],
    output_coords: list[str],
) -> list[ast.AST] | None:
    """Resolve both pair elements through the input's shape chain.

    Output coordinate ``c`` of ``hl.split`` is input coordinate ``(c, minor)``;
    folding the chain down to a load re-reads that element directly, matching
    ``tl.split`` semantics with no shared memory or barrier.
    """
    from .cute_reshape import _flat_index_from_coords
    from .cute_reshape import resolve_cute_shape_chain_value_at

    halves: list[ast.AST] = []
    loads: set[torch.fx.Node] = set()
    leaf = shape_chain_rereader(loads, split_pair=True)
    for minor in (0, 1):
        flat_index = _flat_index_from_coords(
            [*output_coords, f"cutlass.Int32({minor})"], input_shape
        )
        half = resolve_cute_shape_chain_value_at(
            state, input_node, flat_index, leaf_resolver=leaf
        )
        if half is None:
            return None
        halves.append(half)
    record_rereads(state.codegen, *loads)
    return halves


def _check_split_smem_exchange(
    cg: GenerateAST,
    nbytes: int,
    numel: int,
    write_index: str,
    read_indices: list[str],
) -> bool:
    """Reject shared-memory exchanges that cannot be lowered correctly.

    The write, the barrier and the reads all run inside the current lane
    iteration, so a pair element that another lane iteration produces is not
    in shared memory yet.  ``verify_split_smem_exchange`` proves per lane
    iteration that every slot read was written in that same iteration (the
    blocked ``tid * EPT + lane`` layout with halves pairs, the synthetic
    ``tid + lane * T`` layout with interleaved pairs, ...) and rejects the
    rest (e.g. halves pairs on a ``:`` dim, where the partner is the next
    synthetic lane iteration).  Returns whether that proof ran: it needs the
    grid's lane loops, so an exchange under another root state is left to
    the barrier pass alone.
    """
    from ..tile_strategy import DeviceGridState
    from .split_exchange import verify_split_smem_exchange

    if nbytes > _SPLIT_SMEM_BUDGET_BYTES:
        raise exc.BackendUnsupported(
            "cute",
            f"hl.split of a non-load tile needs {nbytes} bytes of shared memory "
            f"(limit {_SPLIT_SMEM_BUDGET_BYTES})",
        )
    grid_state = cg.current_grid_state
    if not isinstance(grid_state, DeviceGridState):
        return False
    verify_split_smem_exchange(cg, grid_state, numel, write_index, read_indices)
    return True


def _unbound_stack_operands(
    state: CodegenState, input_node: torch.fx.Node, names: tuple[str, str]
) -> list[ast.AST] | None:
    """``hl.split`` of ``torch.unbind(torch.stack((a, b), d), d)`` is ``(a, b)``.

    Each thread holds the split's outputs at the coordinates the stack's
    operands have (``annotate_view_subtiles`` carries them through the stack),
    so the operands' own values are the pair, with no data movement.
    """
    from .view_subtile import unbound_stack

    stack = unbound_stack(input_node)
    if stack is None:
        return None
    tensors = stack.args[0]
    assert isinstance(tensors, (list, tuple))
    values: list[ast.AST] = []
    dtypes: list[torch.dtype] = []
    for tensor in tensors:
        if not isinstance(tensor, torch.fx.Node):
            return None
        value = state.env[tensor]
        logical = tensor.meta.get("val")
        if not isinstance(value, ast.AST) or not isinstance(logical, torch.Tensor):
            return None
        values.append(value)
        dtypes.append(logical.dtype)
    result = stack.meta.get("val")
    if len(values) != 2 or not isinstance(result, torch.Tensor):
        return None
    # The shortcut needs the same operand promotion as storing the stack.
    # It never merges its two halves into a raw DSL selection.
    original = [state.codegen.type_witness(value) for value in values]
    promoted = promoted_stack_operands(
        values,
        dtypes,
        result.dtype,
        state.device_function,
        unbind=state.fx_node,
        has_type_witness=any(a is not b for a, b in zip(values, original, strict=True)),
    )
    if promoted is None:
        return values
    if result.dtype is torch.bfloat16:
        # As for the materialized stack, a later selection must use the
        # promoted types. Its original integer and bf16 cannot be joined.
        return promoted
    for name, source in zip(names, original, strict=True):
        state.codegen.record_type_witness(name, source)
    return promoted


def _pair_coord_info(cg: GenerateAST, node: torch.fx.Node) -> dict[object, object]:
    """The split-view coordinate of ``node``'s last (pair) dim; the whole
    block coordinate when the dim is a block's own."""
    from .cute_reshape import CUTE_DIM_LOCAL_COORD_META
    from .cute_reshape import _resolve_dim_block_id

    value = node.meta["val"]
    assert isinstance(value, torch.Tensor)
    meta = node.meta.get(CUTE_DIM_LOCAL_COORD_META)
    if (
        isinstance(meta, (list, tuple))
        and len(meta) == value.ndim
        and isinstance(meta[-1], dict)
    ):
        return meta[-1]
    return {"block_id": _resolve_dim_block_id(cg, value, value.ndim - 1)}


@_decorators.codegen(split, "cute")
def _(state: CodegenState) -> list[ast.AST]:
    from ..ast_extension import statement_from_string
    from ..generate_ast import GenerateAST
    from .cute_reshape import CUTE_DIM_LOCAL_COORD_META
    from .cute_reshape import _flat_index_from_coords
    from .cute_reshape import _get_node_dim_local_coord
    from .cute_reshape import _get_tile_shape
    from .cute_reshape import _subtile_coord_expr
    from .cute_reshape import _tile_smem_load
    from .cute_reshape import _tile_smem_masks
    from .cute_reshape import _tile_smem_storage
    from .cute_reshape import _tile_smem_store
    from .cute_reshape import _tile_smem_value
    from .cute_reshape import check_flattened_view_coord
    from .cute_reshape import resolve_cute_shape_chain_value_at
    from .indexing import CuteShapeChainView
    from .view_subtile import split_result_layout

    fx_node = state.fx_node
    assert fx_node is not None
    input_node = fx_node.args[0]
    assert isinstance(input_node, torch.fx.Node)
    input_val = input_node.meta["val"]
    assert isinstance(input_val, torch.Tensor)
    output_val = input_val.new_empty(input_val.shape[:-1])

    cg = state.codegen
    assert isinstance(cg, GenerateAST)
    df = cg.device_function
    env = CompileEnvironment.current()
    config = df.config

    input_shape = _get_tile_shape(input_val, env, config)
    output_shape = _get_tile_shape(output_val, env, config)
    output_coords = [
        _get_node_dim_local_coord(cg, input_node, output_val, i, strict=True)
        for i in range(len(output_shape))
    ]

    source_layout = input_node.meta.get(CUTE_DIM_LOCAL_COORD_META)
    if isinstance(source_layout, list):
        result_layout = split_result_layout(source_layout)
        if result_layout is not source_layout:
            for dim, (before, after) in enumerate(
                zip(source_layout[:-1], result_layout[:-1], strict=True)
            ):
                if before != after and isinstance(after, dict):
                    coord = _subtile_coord_expr(cg, after)
                    if coord is None:
                        raise exc.BackendUnsupported(
                            "cute", "split result dimension without a local coordinate"
                        )
                    output_coords[dim] = coord

    lo_var = df.new_var("split_lo")
    hi_var = df.new_var("split_hi")
    halves = _unbound_stack_operands(state, input_node, (lo_var, hi_var))
    if halves is None:
        # The re-read and the exchange both reach the pair element by moving
        # the pair dim's coordinate.
        check_flattened_view_coord(cg, _pair_coord_info(cg, input_node), "hl.split")
        halves = _fold_split_halves(state, input_node, input_shape, output_coords)
    if halves is not None:
        for var, half in zip((lo_var, hi_var), halves, strict=True):
            cg.add_statement(statement_from_string(f"{var} = {{half}}", half=half))
        return [expr_from_string(lo_var), expr_from_string(hi_var)]

    # Fallback for non-load tiles: stage the whole input in shared memory and
    # read this thread's pair back.
    input_numel = math.prod(input_shape)
    src_coords = [
        _get_node_dim_local_coord(cg, input_node, input_val, i, strict=True)
        for i in range(len(input_shape))
    ]
    src_flat = _flat_index_from_coords(src_coords, input_shape)
    if output_shape:
        out_flat_base = _flat_index_from_coords(output_coords, output_shape)
    else:
        out_flat_base = "cutlass.Int32(0)"
    lo_flat = f"({out_flat_base}) * cutlass.Int32(2)"
    hi_flat = f"({out_flat_base}) * cutlass.Int32(2) + cutlass.Int32(1)"
    verified = _check_split_smem_exchange(
        cg,
        input_numel * input_val.dtype.itemsize,
        input_numel,
        src_flat,
        [lo_flat, hi_flat],
    )
    dtype_str = _tile_smem_storage(input_val.dtype)
    refuse_packed_staging(df, "a split that exchanges elements between threads")
    smem_ptr = df.new_var("split_smem_ptr")
    smem = df.new_var("split_smem")

    cg.add_statement(
        statement_from_string(
            f"{smem_ptr} = cute.arch.alloc_smem({dtype_str}, {input_numel})"
        )
    )
    cg.add_statement(
        statement_from_string(
            f"{smem} = cute.make_tensor({smem_ptr}, ({input_numel},))"
        )
    )
    staged = state.env[input_node]
    if isinstance(staged, CuteShapeChainView):
        # A view chain kept virtual for the split: this thread's element.
        staged = resolve_cute_shape_chain_value_at(state, input_node, src_flat)
    if not isinstance(staged, ast.AST):
        raise exc.BackendUnsupported(
            "cute", f"hl.split of an unresolved view chain: {input_node.name}"
        )
    stage = statement_from_string(
        f"{smem}[{src_flat}] = {{_inp}}", _inp=_tile_smem_value(input_val.dtype, staged)
    )
    mask, read_mask = _tile_smem_masks(cg, src_flat, out_flat_base)
    (stage,) = _tile_smem_store(mask, [stage])
    reads = []
    for var, index in ((lo_var, lo_flat), (hi_var, hi_flat)):
        read = _tile_smem_load(
            read_mask,
            dtype_str,
            f"{smem}[{index}]",
            predicate=input_val.dtype is torch.bool,
        )
        reads.append(statement_from_string(f"{var} = {read}"))
    if verified:
        # The check proved, over every thread and lane iteration, that each
        # slot read was staged in the same iteration ahead of the barrier;
        # the barrier pass cannot derive that from the index terms and would
        # reject the exchange across the lanes, so it is told the ordering
        # is settled.
        for statement in (stage, *reads):
            setattr(statement, HELION_LANE_ORDERED_ATTR, frozenset({smem}))
    cg.add_statement(stage)
    cg.add_statement(statement_from_string("cute.arch.sync_threads()"))
    for statement in reads:
        cg.add_statement(statement)

    return [
        expr_from_string(lo_var),
        expr_from_string(hi_var),
    ]


@_decorators.codegen(join, "cute")
def _(state: CodegenState) -> ast.AST:
    from ..generate_ast import GenerateAST
    from .cute_reshape import _get_node_dim_local_coord
    from .cute_reshape import check_flattened_view_coord

    fx_node = state.fx_node
    assert fx_node is not None
    output_val = fx_node.meta["val"]
    assert isinstance(output_val, torch.Tensor)
    assert isinstance(state.codegen, GenerateAST)

    new_dim = output_val.ndim - 1
    check_flattened_view_coord(
        state.codegen, _pair_coord_info(state.codegen, fx_node), "hl.join"
    )
    # The selector picks data, so an unowned pair dim must fail loudly instead
    # of folding to a constant that silently keeps one operand.
    selector = _get_node_dim_local_coord(
        state.codegen, fx_node, output_val, new_dim, strict=True
    )

    def select(a: ast.AST, b: ast.AST) -> ast.AST:
        # Both arms have the same logical dtype. Materialize that width
        # even for a quotient in a promoted register beside a raw member.
        a = unsigned_word_numeric_expr(a, output_val.dtype, state.device_function)
        b = unsigned_word_numeric_expr(b, output_val.dtype, state.device_function)
        return expr_from_string(
            f"(({{a}}) if ({selector}) == cutlass.Int32(0) else ({{b}}))", a=a, b=b
        )

    a, b = state.ast_arg(0), state.ast_arg(1)
    raw_a, raw_b = state.codegen.type_witness(a), state.codegen.type_witness(b)
    if raw_a is a and raw_b is b:
        return select(a, b)
    backend = CompileEnvironment.current().backend
    dtype = output_val.dtype
    raw_join = select(raw_a, raw_b)
    result = expr_from_string(
        "_cute_join_cast({value}, {type_source})",
        value=select(backend.cast_ast(a, dtype), backend.cast_ast(b, dtype)),
        type_source=backend.cast_ast(raw_join, dtype),
    )
    state.codegen.record_type_witness(result, raw_join)
    return result
