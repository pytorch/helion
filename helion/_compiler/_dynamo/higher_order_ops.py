from __future__ import annotations

import operator
import sys
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import cast
import uuid

import torch
from torch._dynamo.symbolic_convert import InstructionTranslator
from torch._functorch import config as functorch_config
from torch._functorch import partitioners
from torch._higher_order_ops import effects as hop_effects
from torch._higher_order_ops.utils import register_fake
from torch._inductor.lowering import register_lowering
from torch._library.effects import EffectType
from torch._ops import HigherOrderOperator
from torch._prims_common import clone_preserve_strides
from torch._subclasses.functional_tensor import PythonFunctionalizeAPI
from torch.fx import traceback as fx_traceback
from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.proxy_tensor import get_proxy_slot
from torch.fx.experimental.proxy_tensor import track_tensor_tree
from torch.fx.immutable_collections import immutable_dict
from torch.fx.immutable_collections import immutable_list
from torch.fx.node import has_side_effect
import torch.utils._pytree as pytree
from torch.utils.checkpoint import CheckpointPolicy

from helion._compiler._dynamo.variables import _CONTAINER_WRITES
from helion._compiler._dynamo.variables import _DEVICE_HOST_ALIAS_MUTATION
from helion._compiler._dynamo.variables import _EFFECTFUL
from helion._compiler._dynamo.variables import _KEYWORD_SAME_INPUTS
from helion._compiler._dynamo.variables import _KEYWORD_WRITE_ERROR
from helion._compiler._dynamo.variables import _MUTATION_PEER
from helion._compiler._dynamo.variables import _PRESERVE_VIEW_LAYOUT
from helion._compiler._dynamo.variables import _STACK_TENSOR_STORES_ALONE
from helion._compiler._dynamo.variables import CHECKS_ON_THE_DEVICE

if TYPE_CHECKING:
    from torch._subclasses.functional_tensor import BaseFunctionalizeAPI

    from helion.runtime.kernel import Kernel


class HelionKernelSideTable:
    id_to_kernel: ClassVar[dict[int, Kernel]] = {}
    kernel_to_id: ClassVar[dict[Kernel, int]] = {}
    constant_specs: ClassVar[dict[str, pytree.TreeSpec]] = {}
    _spec_keys: ClassVar[dict[pytree.TreeSpec, str]] = {}
    lock: ClassVar[threading.Lock] = threading.Lock()

    # Returns index on the table
    def add_kernel(self, kernel: Kernel) -> int:
        with self.lock:
            if kernel in self.kernel_to_id:
                return self.kernel_to_id[kernel]

            idx = len(self.id_to_kernel)
            self.id_to_kernel[idx] = kernel
            self.kernel_to_id[kernel] = idx
            return idx

    # Returns the helion kernel at the given index
    def get_kernel(self, idx: int) -> Kernel:
        # No need to lock here as fetching from dict is atomic
        if idx not in self.id_to_kernel:
            raise AssertionError(f"Kernel index {idx} not found in id_to_kernel")
        return self.id_to_kernel[idx]

    def pack_record(self, value: object) -> tuple[list[object], str] | None:
        if not isinstance(value, (tuple, list, dict)) or not any(
            pytree.is_namedtuple(v)
            for v in pytree.tree_leaves(value, is_leaf=pytree.is_namedtuple)
        ):
            return None
        leaves, spec = pytree.tree_flatten(value)
        # A local class can have the same module, qualname and fields as
        # another class with different methods. The TreeSpec holds the real
        # classes, including nested ones. Use the same key in the FX graph
        # and wrapper source, and never reuse a key in a different process
        # or after a table reset.
        with self.lock:
            key = self._spec_keys.get(spec)
            if key is None:
                key = uuid.uuid4().hex
                self._spec_keys[spec] = key
                self.constant_specs[key] = spec
        return leaves, key

    def pack_constants(self, arguments: dict[str, object]) -> None:
        """Keep user named tuple constructors out of FX's call_function nodes.

        Like the kernel itself, the original class is needed for binding and
        eager execution. Only its tree lives here. All values stay in the
        graph, including lists nested inside a record.
        """
        # This runs during Dynamo capture for every kernel call, even
        # when the call returns nothing and has no constants to pack.
        if _NEEDS_BUDGET_FLOOR:
            _register_region_budget_fix()
        for name, value in list(arguments.items()):
            if (packed := self.pack_record(value)) is not None:
                arguments[name], arguments[f"{name}.record_spec"] = packed

    # Resets the table (only meant to be used in unit tests)
    # This is only safe assuming single threaded execution
    def reset_table(self) -> None:
        self.id_to_kernel.clear()
        self.kernel_to_id.clear()
        self.constant_specs.clear()
        self._spec_keys.clear()


helion_kernel_side_table = HelionKernelSideTable()


class HelionKernelWrapperMutation(HigherOrderOperator):
    def __init__(self, name: str = "helion_kernel_wrapper_mutation") -> None:
        super().__init__(name, cacheable=True)

    def __call__(
        self,
        *,
        kernel_idx: int,
        constant_args: dict[str, object],
        tensor_args: dict[str, object],
        output_spec: dict[str, object],
    ) -> tuple[object, ...]:
        return super().__call__(
            kernel_idx=kernel_idx,
            constant_args=constant_args,
            tensor_args=tensor_args,
            output_spec=output_spec,
        )


helion_kernel_wrapper_mutation = HelionKernelWrapperMutation()
hop_effects._register_effectful_op(helion_kernel_wrapper_mutation, EffectType.ORDERED)


_effect_schemas = getattr(hop_effects, "_EFFECTFUL_HOPS_WITH_SCHEMA", None)


class _HelionKernelWrapperEffectful(HigherOrderOperator):
    # with_effects unpacks tuples but leaves lists intact. Use one Tensor[]
    # result so Inductor keeps the same nesting for zero, one or many outputs.
    _effect_schema = torch._C.parse_schema(
        "helion_kernel_wrapper_effectful_(*, int kernel_idx, "
        "Dict(str, Any) constant_args, Dict(str, Tensor)(a!) tensor_args, "
        "Dict(str, Any) output_spec) -> Tensor(a)[]"
    )

    def gen_schema(self, *args: object, **kwargs: object) -> torch.FunctionSchema:
        return self._effect_schema

    def __call__(
        self, **kwargs: object
    ) -> list[torch.Tensor] | tuple[torch.Tensor, ...]:
        result = super().__call__(**kwargs)
        # Older Inductor builds without the schema registry unpack tuples.
        return list(result) if _effect_schemas is not None else result


# The trailing underscore makes this a mutation boundary for FX common
# subexpression elimination. The outer token orders the call through AOT,
# and _KernelEffect already orders it during Inductor lowering. Registering
# the inner op as ORDERED too can make the template depend on itself.
helion_kernel_wrapper_effectful_ = _HelionKernelWrapperEffectful(
    "helion_kernel_wrapper_effectful_", cacheable=True
)
if _effect_schemas is not None:
    _effect_schemas.add(helion_kernel_wrapper_effectful_)
has_side_effect(helion_kernel_wrapper_effectful_)


class _HelionStorageCopy(HigherOrderOperator):
    """An allocation whose identity is observable by an ordered kernel."""

    def __call__(
        self,
        x: torch.Tensor,
        *,
        memory_format: torch.memory_format | None = None,
        preserve_strides: bool = False,
    ) -> torch.Tensor:
        return super().__call__(
            x, memory_format=memory_format, preserve_strides=preserve_strides
        )


helion_storage_copy = _HelionStorageCopy("helion_storage_copy", cacheable=True)
# Two identical copies can be written independently. Keep them out of CSE.
has_side_effect(helion_storage_copy)


@register_fake(helion_storage_copy)
@helion_storage_copy.py_impl(torch._C.DispatchKey.CompositeExplicitAutograd)
def _storage_copy(
    x: torch.Tensor,
    *,
    memory_format: torch.memory_format | None = None,
    preserve_strides: bool = False,
) -> torch.Tensor:
    if preserve_strides:
        # This is the allocation itself. Copy the backing storage even for
        # a padded layout or an empty_strided with overlapping rows.
        return clone_preserve_strides(x)
    return x.clone(memory_format=memory_format)


class HelionKernelWrapperFunctional(HigherOrderOperator):
    """Functional HOP for mutation: clones inputs, returns (outputs, cloned_tensors)."""

    def __init__(self, name: str = "helion_kernel_wrapper_functional") -> None:
        super().__init__(name, cacheable=True)

    def __call__(
        self,
        *,
        kernel_idx: int,
        constant_args: dict[str, object],
        tensor_args: dict[str, object],
        output_spec: dict[str, object],
        tensors_to_clone: list[str],
    ) -> tuple[tuple[object, ...], dict[str, torch.Tensor]]:
        return super().__call__(
            kernel_idx=kernel_idx,
            constant_args=constant_args,
            tensor_args=tensor_args,
            output_spec=output_spec,
            tensors_to_clone=tensors_to_clone,
        )


helion_kernel_wrapper_functional = HelionKernelWrapperFunctional()
# The same for a kernel that checks a value on the device.  A graph keeps the call for the
# check, also where nothing reads what the kernel returns.
helion_kernel_wrapper_checking = HelionKernelWrapperFunctional(
    "helion_kernel_wrapper_checking"
)
has_side_effect(helion_kernel_wrapper_checking)


def get_helion_kernel(kernel_idx: int) -> Kernel:
    return helion_kernel_side_table.get_kernel(kernel_idx)


def _clone_tensors(
    tensor_args: dict[str, torch.Tensor],
    tensors_to_clone: list[str],
    same: dict[str, str],
    *,
    preserve_strides: bool = False,
) -> dict[str, torch.Tensor]:
    def copy_input(tensor: torch.Tensor) -> torch.Tensor:
        if preserve_strides:
            # clone() compacts a strided slice, changing both stride reads
            # and whether contiguous() returns its input or takes a snapshot.
            return torch.empty_strided(
                tensor.size(), tensor.stride(), dtype=tensor.dtype, device=tensor.device
            ).copy_(tensor)
        return tensor.clone()

    cloned = {
        name: copy_input(tensor_args[name])
        for name in tensors_to_clone
        if name in tensor_args and name not in same
    }
    for name in tensors_to_clone:
        if name in same:
            cloned[name] = cloned[same[name]]
    return cloned


def _plain_constant(value: object) -> object:
    """``value`` with the ``immutable_list`` and ``immutable_dict`` that an FX
    node holds for a list or dict given back as a ``list`` and a ``dict``,
    also inside plain tuples."""
    if isinstance(value, immutable_list):
        return [_plain_constant(item) for item in value]
    if isinstance(value, immutable_dict):
        return {key: _plain_constant(item) for key, item in value.items()}
    if type(value) is tuple:
        return tuple(_plain_constant(item) for item in value)
    return value


def plain_constant_args(constant_args: dict[str, object]) -> dict[str, object]:
    """The kernel's constant arguments as it was called with them.

    A graph node keeps a list or dict argument as an ``immutable_list`` or
    ``immutable_dict``, so the HOP's ``constant_args`` hold those where the
    graph runs its nodes (an ``autograd.Function``'s forward, Inductor's
    lowering), and the kernel's binding, which looks argument types up exactly
    (``Kernel._specialization_key``, type propagation), rejects them.

    Mixed containers are packed by leaf. Rebuilding their trees also
    works when another parameter is a constant list or dictionary.
    """
    args = {name: _plain_constant(value) for name, value in constant_args.items()}
    for key in constant_args:
        if key.endswith(".record_spec"):
            name = key.removesuffix(".record_spec")
            spec = helion_kernel_side_table.constant_specs[cast("str", args.pop(key))]
            args[name] = pytree.tree_unflatten(cast("list[object]", args[name]), spec)
    return args


def _rebuild_container_args(all_args: dict[str, object]) -> None:
    """Rebuild container params (tuple/list/dict) from flattened keys using pytree."""
    container_specs = all_args.pop("__container_specs", None)
    if not isinstance(container_specs, dict):
        return
    for name, spec_str in container_specs.items():
        # A local named tuple may not be registered for serialization.
        spec = helion_kernel_side_table.constant_specs.get(spec_str)
        if spec is None:
            spec = pytree.treespec_loads(spec_str)
        elements = [all_args.pop(f"{name}.{i}") for i in range(spec.num_leaves)]
        all_args[name] = pytree.tree_unflatten(elements, spec)


@helion_kernel_wrapper_effectful_.py_impl(
    torch._C.DispatchKey.CompositeExplicitAutograd
)
@helion_kernel_wrapper_mutation.py_impl(torch._C.DispatchKey.CompositeExplicitAutograd)
def helion_kernel_wrapper_mutation_dense(
    *,
    kernel_idx: int,
    constant_args: dict[str, object],
    tensor_args: dict[str, torch.Tensor],
    output_spec: dict[str, object],
) -> tuple[torch.Tensor | object, ...]:
    kernel = get_helion_kernel(kernel_idx)
    all_args = {**plain_constant_args(constant_args), **tensor_args}
    _rebuild_container_args(all_args)
    args = [
        all_args.get(n, p.default)
        for n, p in kernel.signature.parameters.items()
        if n in all_args or p.default is not p.empty
    ]
    result = kernel(*args)
    flat_leaves, _ = pytree.tree_flatten(result)
    return tuple(leaf for leaf in flat_leaves if isinstance(leaf, torch.Tensor))


@register_fake(helion_kernel_wrapper_effectful_)
@register_fake(helion_kernel_wrapper_mutation)
def helion_kernel_wrapper_mutation_fake(
    *,
    kernel_idx: int,
    constant_args: dict[str, object],
    tensor_args: dict[str, torch.Tensor],
    output_spec: dict[str, object],
) -> tuple[torch.Tensor, ...]:
    """Create fake output tensors from spec."""
    specs = cast("list[dict[str, object]]", output_spec["leaf_specs"])
    result = []
    repeated = cast("dict[int,int]", output_spec.get("repeated_outputs", {}))
    tensor_at: dict[int, torch.Tensor] = {}
    for i, spec in enumerate(specs):
        if spec["type"] == "tensor":
            if i in repeated:
                result.append(tensor_at[repeated[i]])
                continue
            assert all(key in spec for key in ("shape", "dtype", "device")), (
                f"output_spec missing required keys: {spec}"
            )
            shape = cast("list[int]", spec["shape"])
            dtype = cast("torch.dtype", spec["dtype"])
            device = cast("str", spec["device"])
            stride = cast("list[int] | None", spec.get("stride"))
            result.append(
                torch.empty_strided(shape, stride, dtype=dtype, device=device)
                if stride is not None
                else torch.empty(shape, dtype=dtype, device=device)
            )
            if repeated:
                tensor_at[i] = result[-1]
    return tuple(result)


def _can_drop_snapshot(node: torch.fx.Node) -> bool:
    """Can Inductor replace this fresh result with one of its arguments?"""
    from torch._inductor.fx_passes.post_grad import noop_registry

    if node.target in noop_registry:
        return True
    # joint_graph.remove_no_ops also folds arithmetic identities. A tensor
    # operand can turn into a uniform constant later in that pass.
    aten = torch.ops.aten
    if node.target in (aten.add.Tensor, aten.sub.Tensor):
        identity = 0
    elif node.target in (aten.mul.Tensor, aten.div.Tensor):
        identity = 1
    else:
        return False
    return all(isinstance(arg, torch.fx.Node) or arg == identity for arg in node.args)


def _storage(node: torch.fx.Node) -> torch.UntypedStorage | None:
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor) and value.layout == torch.strided:
        return value.untyped_storage()
    return None


def _operand_storages(node: torch.fx.Node) -> dict[str, torch.UntypedStorage]:
    args = cast("dict[str, object]", node.kwargs["tensor_args"])
    return {
        name: s
        for name, arg in args.items()
        if isinstance(arg, torch.fx.Node) and (s := _storage(arg)) is not None
    }


class _EffectfulStorage:
    """Index allocations and potential snapshots as the AOT trace grows.

    An ordered HOP survives DCE, but FX cannot see its writes when removing
    clones or propagating a factory's initial value. Protect the allocation
    where it was made, before views or earlier kernel results can alias it.
    A clone *from* a destination snapshots the old value.
    """

    def __init__(self, graph: torch.fx.Graph) -> None:
        self.cursor: torch.fx.Node = next(iter(graph.nodes))
        self.allocations: dict[torch.UntypedStorage, torch.fx.Node | None] = {}
        self.readers: dict[torch.UntypedStorage, list[torch.fx.Node]] = {}
        self.owners: dict[torch.UntypedStorage, set[torch.UntypedStorage]] = {}
        self._indexed_multi_outputs: set[torch.fx.Node] = set()

    def _record(self, node: torch.fx.Node) -> None:
        ordered = (
            node.target is hop_effects.with_effects
            and node.args[1] is helion_kernel_wrapper_effectful_
        )
        if ordered or node.target is helion_kernel_wrapper_effectful_:
            # A selected return can alias any operand. Index both reads and
            # writes by the possible owners, without making the operands of
            # one call aliases of one another (see _KernelEffect).
            owners = {
                owner
                for s in _operand_storages(node).values()
                for owner in self.owners.get(s, (s,))
            }
            if owners:
                # The first result of with_effects is the new token.
                values = node.meta["val"]
                for t in pytree.tree_leaves(values[1:] if ordered else values):
                    if isinstance(t, torch.Tensor):
                        self.owners[t.untyped_storage()] = owners
            return

        s = _storage(node)
        if s is None or s in self.allocations:
            return
        # Only the first tensor on this storage can be its allocation.
        self.allocations[s] = None
        # The first tensor node of a multi-output op can be several
        # projections away (e.g. a tuple of tensor lists). Check the
        # original op's alias contract, but protect only this result.
        source = node
        while source.target is operator.getitem:
            parent = source.args[0]
            if not isinstance(parent, torch.fx.Node) or not isinstance(
                parent.meta.get("val"), (tuple, list, dict)
            ):
                return
            source = parent
        op = source.target
        if op is helion_kernel_wrapper_functional:
            # Results and the dictionary of updated inputs can share storage.
            # Keep the whole call distinct so these aliases stay intact.
            self.allocations[s] = source
        elif isinstance(op, torch._ops.OpOverload) and not op.is_view:
            # The alias contract applies equally to ATen and custom operators.
            self.allocations[s] = node
        # A new storage can snapshot an input even when the producer has
        # no allocation contract we can rewrite (e.g. cond or invoke_subgraph).
        # Index a multi-output reader once, at the first projection. Its
        # tensor arguments belong to the call, not to the getitem.
        if source is not node:
            if source in self._indexed_multi_outputs:
                return
            self._indexed_multi_outputs.add(source)
        for arg in source.all_input_nodes:
            if (src := _storage(arg)) is not None:
                for owner in self.owners.get(src, (src,)):
                    self.readers.setdefault(owner, []).append(source)

    def preserve(self, hop: torch.fx.Node) -> None:
        # Proxy tracing appends nodes. The previous call has its result
        # metadata now, while the current call gets it in track_tensor_tree.
        while self.cursor is not hop:
            self._record(self.cursor)
            self.cursor = self.cursor.next

        spec = cast("dict[str, Any]", hop.kwargs["output_spec"])
        for name, s in _operand_storages(hop).items():
            if name not in spec["mutated_inputs"] and not name.startswith(
                _MUTATION_PEER
            ):
                # Even a read-only operand can be returned or have its
                # absolute storage offset observed.
                node = self.allocations.get(s)
                if node is not None and _can_drop_snapshot(node):
                    _protect_allocation(node)
                continue
            for owner in self.owners.get(s, (s,)):
                if (node := self.allocations.get(owner)) is not None:
                    _protect_allocation(node)
                    self.allocations[owner] = None
                # Later snapshots will be indexed before the next write.
                for reader in self.readers.pop(owner, ()):
                    if _can_drop_snapshot(reader):
                        _protect_allocation(reader)
                    else:
                        _save_for_backward(reader)


def _helion_write_target_(x: torch.Tensor) -> torch.Tensor:
    """Expose a mutation boundary to FX CSE. Inductor uses the same buffer."""
    return x


register_lowering(_helion_write_target_, type_promotion_kind=None)(
    _helion_write_target_
)


def _save_for_backward(node: torch.fx.Node) -> None:
    # Min-cut checks the producing op. The default partitioner saves
    # individual tensor results, and the zero-budget shortcut saves only
    # reads of mutated inputs, even with a MUST_SAVE checkpoint policy.
    node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
    if isinstance(node.meta.get("val"), torch.Tensor):
        node.meta["reads_fw_mutated_input"] = True
    else:
        for user in node.users:
            if user.target is operator.getitem and not (
                node.target is hop_effects.with_effects and user.args[1] == 0
            ):
                _save_for_backward(user)


def _protect_allocation(node: torch.fx.Node) -> None:
    if node.target is helion_kernel_wrapper_functional:
        # Distinguish otherwise identical calls in FX CSE. The node name
        # is unique within this graph, including when both calls are written.
        spec = cast("dict[str, Any]", node.kwargs["output_spec"])
        node.kwargs = {
            **node.kwargs,
            "output_spec": {**spec, "_storage_identity": node.name},
        }
        _save_for_backward(node)
        return
    if node.target is helion_storage_copy:
        return
    if node.target is torch.ops.aten.clone.default:
        node.target = helion_storage_copy
        _save_for_backward(node)
        return
    # Keep the node that the tracer's proxies point to, including for
    # future uses of this tensor. Its producer can still fuse into the
    # copy when Inductor realizes the allocation.
    with node.graph.inserting_before(node):
        producer = node.graph.node_copy(node)
    value = node.meta["val"]
    producer.meta["val"] = value.new_empty_strided(value.size(), value.stride())
    # The containers and their projections share storage before the copy.
    child = producer
    while child.target is operator.getitem:
        parent, index = child.args
        assert isinstance(parent, torch.fx.Node)
        values = parent.meta["val"]
        if isinstance(values, dict):
            parent.meta["val"] = {**values, index: child.meta["val"]}
        else:
            assert isinstance(index, int)
            updated = list(values)
            updated[index] = child.meta["val"]
            parent.meta["val"] = type(values)(updated)
        child = parent
    node.target = helion_storage_copy
    node.args = (producer,)
    node.kwargs = {"preserve_strides": True}
    _save_for_backward(node)


# Older min-cut partitioners save just the graph inputs at budget zero.
# That ignores MUST_SAVE and can pass the forward token to backward. Use
# the same tiny positive budget for global and regional zero budgets to
# keep mandatory saves in the regular min-cut path.
_NEEDS_BUDGET_FLOOR = not hasattr(partitioners, "force_save_fw_mutated_input_readers")


def _register_region_budget_fix() -> None:
    key = getattr(fx_traceback, "MEMORY_BUDGET_ANNOTATION_KEY", None)
    if key is None:
        return
    custom = fx_traceback.get_current_meta().get("custom")
    if isinstance(custom, dict) and custom.get(key) == 0:
        output = InstructionTranslator.current_tx().output
        if _preserve_region_saves not in output.register_finalizer_fns:
            output.add_graph_finalizer(_preserve_region_saves)


def _preserve_region_saves(gm: torch.fx.GraphModule) -> None:
    # A region overrides node.meta["memory_budget"] and needs a single
    # value across the graph, including nested bodies. Update the completed
    # Dynamo graph before AOT copies the annotations, leaving unannotated
    # nodes and conflicting budgets for PyTorch's coverage checks.
    annotated = []
    effectful = False
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            budget = fx_traceback._get_memory_budget_annotation(node)
            if budget is None:
                continue
            if budget != 0:
                return
            annotated.append(node)
            if node.target is helion_kernel_wrapper_mutation:
                spec = cast("dict[str, Any]", node.kwargs["output_spec"])
                effectful |= bool(spec.get(_EFFECTFUL))
    if effectful:
        for node in annotated:
            node.meta["custom"] = {
                **node.meta["custom"],
                fx_traceback.MEMORY_BUDGET_ANNOTATION_KEY: sys.float_info.min,
            }


def _preserve_storage(mode: ProxyTorchDispatchMode, node: torch.fx.Node) -> None:
    with disable_proxy_modes_tracing():
        tracer_vars = vars(mode.tracer)
        storage: _EffectfulStorage | None = tracer_vars.get("_helion_effectful_storage")
        if storage is None or storage.cursor.graph is not node.graph:
            storage = _EffectfulStorage(node.graph)
            tracer_vars["_helion_effectful_storage"] = storage
        storage.preserve(node)
        if node.target is hop_effects.with_effects:
            _save_for_backward(node)
            if _NEEDS_BUDGET_FLOOR and functorch_config.activation_memory_budget == 0:
                node.meta["memory_budget"] = sys.float_info.min
            # with_effects hides the trailing underscore of the inner HOP.
            # Keep a single mutation boundary on its way in so that CSE
            # cannot combine identical reads on either side of this write.
            args = cast("dict[str, torch.fx.Node]", node.kwargs["tensor_args"])
            spec = cast("dict[str, Any]", node.kwargs["output_spec"])
            for name in spec["mutated_inputs"]:
                if name in args:
                    dst = args[name]
                    with node.graph.inserting_before(node):
                        # Trace the marker under the same region annotations
                        # as the write. The partitioner checks every forward op.
                        marker = mode.tracer.create_node(
                            "call_function", _helion_write_target_, (dst,), {}
                        )
                    marker.meta["val"] = dst.meta["val"]
                    node.kwargs = {
                        **node.kwargs,
                        "tensor_args": {**args, name: marker},
                    }
                    break


def _trace_hop_proxy(
    hop: HigherOrderOperator,
    mode: ProxyTorchDispatchMode,
    kwargs: dict[str, object],
) -> object:
    """Shared proxy tracing logic for mutation and functional HOPs."""
    with disable_proxy_modes_tracing():
        out = hop(**kwargs)

    _py_sym_types = (torch.SymInt, torch.SymFloat, torch.SymBool)

    def _unwrap_syms(val: object) -> object:
        if isinstance(val, _py_sym_types):
            return get_proxy_slot(  # pyrefly: ignore[no-matching-overload]
                val, mode.tracer, transform=lambda e: e.force()
            )
        return val

    proxy_kwargs = {}
    for k, v in kwargs.items():
        if k == "tensor_args":
            proxy_kwargs[k] = pytree.tree_map(
                mode.tracer.unwrap_proxy,  # pyrefly: ignore[missing-attribute]
                v,
            )
        elif k == "output_spec":
            proxy_kwargs[k] = pytree.tree_map(_unwrap_syms, v)
        else:
            proxy_kwargs[k] = v
    out_proxy = mode.tracer.create_proxy(
        "call_function", hop, (), proxy_kwargs, name=hop._name
    )
    if hop is helion_kernel_wrapper_effectful_:
        _preserve_storage(mode, out_proxy.node)
    return track_tensor_tree(out, out_proxy, constant=None, tracer=mode.tracer)


@helion_kernel_wrapper_mutation.py_impl(ProxyTorchDispatchMode)
def helion_kernel_wrapper_mutation_proxy(
    mode: ProxyTorchDispatchMode,
    *,
    kernel_idx: int,
    constant_args: dict[str, object],
    tensor_args: dict[str, torch.Tensor],
    output_spec: dict[str, object],
) -> tuple[torch.Tensor | object, ...]:
    return _trace_hop_proxy(  # pyrefly: ignore[bad-return]
        helion_kernel_wrapper_mutation,
        mode,
        {
            "kernel_idx": kernel_idx,
            "constant_args": constant_args,
            "tensor_args": tensor_args,
            "output_spec": output_spec,
        },
    )


@helion_kernel_wrapper_effectful_.py_impl(ProxyTorchDispatchMode)
def _effectful_proxy(mode: ProxyTorchDispatchMode, **kwargs: object) -> object:
    return _trace_hop_proxy(helion_kernel_wrapper_effectful_, mode, kwargs)


def _with_effect_token(
    ctx: PythonFunctionalizeAPI, kwargs: dict[str, Any]
) -> tuple[torch.Tensor, ...]:
    """Keep an ordered call on AOT's forward or backward effect chain.

    An impure node by itself survives dead code elimination in both
    partitions when its operands are saved. A token is an output of just
    one partition. Follow PyTorch's handle_effects protocol directly here
    to attach storage and recomputation information to the tokenized call.
    """
    mode = get_proxy_mode()
    tokens = ctx.mode._tokens
    token = tokens.get(EffectType.ORDERED)
    if token is None:
        with disable_proxy_modes_tracing():
            token = hop_effects.new_token_tensor()
        if mode is not None:
            # Forward tokens are discovered during metadata collection.
            # A new token during tracing belongs to a real backward call.
            proxy = mode.tracer.create_proxy(
                "placeholder", "tangents_token", (), {}, name="tangents_token"
            )
            track_tensor_tree(token, proxy, constant=None, tracer=mode.tracer)
    with ctx.redispatch_to_next():
        next_token, *results = hop_effects.with_effects(
            ctx.unwrap_tensors(token), helion_kernel_wrapper_effectful_, **kwargs
        )
        if mode is not None:
            hop = get_proxy_slot(next_token, mode.tracer).proxy.node.args[0]
            assert isinstance(hop, torch.fx.Node)
            _preserve_storage(mode, hop)
    (tokens[EffectType.ORDERED],) = ctx.wrap_tensors((next_token,))
    return ctx.wrap_tensors(
        tuple(results[0] if _effect_schemas is not None else results)
    )


@helion_kernel_wrapper_effectful_.py_functionalize_impl
@helion_kernel_wrapper_mutation.py_functionalize_impl
def helion_kernel_wrapper_mutation_functionalize(
    ctx: BaseFunctionalizeAPI,
    kernel_idx: int,
    constant_args: dict[str, object],
    tensor_args: dict[str, torch.Tensor],
    output_spec: dict[str, object],
) -> tuple[torch.Tensor | object, ...]:
    reason = output_spec.get(_DEVICE_HOST_ALIAS_MUTATION)
    if keyword_error := output_spec.get(_KEYWORD_WRITE_ERROR):
        detail = (
            keyword_error
            if isinstance(keyword_error, str)
            else "the storage of the destination may overlap another tensor"
        )
        kind = "container" if _CONTAINER_WRITES in output_spec else "direct keyword"
        raise RuntimeError(f"Functionalizing a {kind} tensor write is unsafe: {detail}")
    if isinstance(reason, str):
        raise RuntimeError(
            f"Functionalizing a newly resolved Helion tensor alias cannot preserve its effects: {reason}"
        )
    if reason:
        raise RuntimeError(
            "Functionalizing a newly resolved Helion tensor alias cannot preserve the kernel's input mutation or output layout. Call the kernel outside torch.compile."
        )
    if output_spec.get(_STACK_TENSOR_STORES_ALONE):
        # An ordered call alone cannot publish a write through a device
        # address. A pending functional update can still overwrite the row.
        raise RuntimeError(
            "A kernel that stores through a stack tensor, returns no tensor "
            "and has no argument that the capture records as written in place "
            "is not supported with torch.compile where the backend makes the "
            "captured graph functional: the stores go through device "
            "addresses, a write that the functional call cannot declare. "
            "Call the kernel outside the compiled function."
        )
    unwrapped = ctx.unwrap_tensors(tensor_args)  # pyrefly: ignore[bad-argument-type]
    if output_spec.get(_EFFECTFUL):
        # Keep the entire alias group, including the storage preceding a
        # slice and operands already exposed by a runtime-selected return.
        call: dict[str, Any] = {
            "kernel_idx": kernel_idx,
            "constant_args": constant_args,
            "tensor_args": unwrapped,
            "output_spec": output_spec,
        }
        if isinstance(ctx, PythonFunctionalizeAPI) and (
            ctx.mode._allow_token_discovery or EffectType.ORDERED in ctx.mode._tokens
        ):
            return _with_effect_token(ctx, call)
        with ctx.redispatch_to_next():
            outputs = helion_kernel_wrapper_effectful_(**call)
        return ctx.wrap_tensors(tuple(outputs))
    mutated_inputs = cast("list[str]", output_spec.get("mutated_inputs", []))
    wrapper = (
        helion_kernel_wrapper_checking
        if output_spec.get(CHECKS_ON_THE_DEVICE)
        else helion_kernel_wrapper_functional
    )
    with ctx.redispatch_to_next():
        kernel_outputs, cloned_tensors = wrapper(
            kernel_idx=kernel_idx,
            constant_args=constant_args,
            tensor_args=unwrapped,
            output_spec=output_spec,
            tensors_to_clone=list(mutated_inputs),
        )
    for key, cloned in cloned_tensors.items():
        if isinstance(cloned, torch.Tensor) and isinstance(
            tensor_args.get(key), torch.Tensor
        ):
            ctx.replace(tensor_args[key], cloned)
            ctx.mark_mutation_hidden_from_autograd(tensor_args[key])
            ctx.commit_update(tensor_args[key])
            ctx.sync(tensor_args[key])
    return ctx.wrap_tensors(kernel_outputs)


@helion_kernel_wrapper_checking.py_impl(torch._C.DispatchKey.CompositeExplicitAutograd)
@helion_kernel_wrapper_functional.py_impl(
    torch._C.DispatchKey.CompositeExplicitAutograd
)
def helion_kernel_wrapper_functional_dense(
    *,
    kernel_idx: int,
    constant_args: dict[str, object],
    tensor_args: dict[str, torch.Tensor],
    output_spec: dict[str, object],
    tensors_to_clone: list[str],
) -> tuple[tuple[torch.Tensor | object, ...], dict[str, Any]]:
    same = cast("dict[str,str]", output_spec.get(_KEYWORD_SAME_INPUTS, {}))
    cloned = _clone_tensors(
        tensor_args,
        tensors_to_clone,
        same,
        preserve_strides=_CONTAINER_WRITES in output_spec
        or _PRESERVE_VIEW_LAYOUT in output_spec,
    )
    live = {k: cloned.get(same.get(k, k), v) for k, v in tensor_args.items()}
    kernel_outputs = helion_kernel_wrapper_mutation(
        kernel_idx=kernel_idx,
        constant_args=constant_args,
        tensor_args=live,  # pyrefly: ignore[bad-argument-type]
        output_spec=output_spec,
    )
    return (kernel_outputs, cloned)


@register_fake(helion_kernel_wrapper_checking)
@register_fake(helion_kernel_wrapper_functional)
def helion_kernel_wrapper_functional_fake(
    *,
    kernel_idx: int,
    constant_args: dict[str, object],
    tensor_args: dict[str, torch.Tensor],
    output_spec: dict[str, object],
    tensors_to_clone: list[str],
) -> tuple[tuple[torch.Tensor | object, ...], dict[str, Any]]:
    return (
        helion_kernel_wrapper_mutation_fake(
            kernel_idx=kernel_idx,
            constant_args=constant_args,
            tensor_args=tensor_args,
            output_spec=output_spec,
        ),
        _clone_tensors(
            tensor_args,
            tensors_to_clone,
            cast("dict[str,str]", output_spec.get(_KEYWORD_SAME_INPUTS, {})),
            preserve_strides=_CONTAINER_WRITES in output_spec
            or _PRESERVE_VIEW_LAYOUT in output_spec,
        ),
    )


@helion_kernel_wrapper_checking.py_impl(ProxyTorchDispatchMode)
@helion_kernel_wrapper_functional.py_impl(ProxyTorchDispatchMode)
def helion_kernel_wrapper_functional_proxy(
    mode: ProxyTorchDispatchMode,
    *,
    kernel_idx: int,
    constant_args: dict[str, object],
    tensor_args: dict[str, torch.Tensor],
    output_spec: dict[str, object],
    tensors_to_clone: list[str],
) -> tuple[tuple[torch.Tensor | object, ...], dict[str, Any]]:
    return _trace_hop_proxy(  # pyrefly: ignore[bad-return]
        helion_kernel_wrapper_checking
        if output_spec.get(CHECKS_ON_THE_DEVICE)
        else helion_kernel_wrapper_functional,
        mode,
        {
            "kernel_idx": kernel_idx,
            "constant_args": constant_args,
            "tensor_args": tensor_args,
            "output_spec": output_spec,
            "tensors_to_clone": tensors_to_clone,
        },
    )


_FALLTHROUGH_KEYS = [
    torch._C.DispatchKey.PythonDispatcher,
    torch._C.DispatchKey.PythonTLSSnapshot,
    torch._C.DispatchKey.ADInplaceOrView,
    torch._C.DispatchKey.BackendSelect,
    torch._C.DispatchKey.AutocastCPU,
    torch._C.DispatchKey.AutocastCUDA,
    torch._C.DispatchKey.AutogradCUDA,
    torch._C.DispatchKey.AutogradCPU,
]
for key in _FALLTHROUGH_KEYS:
    helion_storage_copy.fallthrough(key)
    helion_kernel_wrapper_mutation.fallthrough(key)
    helion_kernel_wrapper_effectful_.fallthrough(key)
    helion_kernel_wrapper_functional.fallthrough(key)
    helion_kernel_wrapper_checking.fallthrough(key)
