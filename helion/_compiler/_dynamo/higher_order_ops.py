from __future__ import annotations

import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import cast

import torch
from torch._higher_order_ops import effects as hop_effects
from torch._higher_order_ops.utils import register_fake
from torch._library.effects import EffectType
from torch._ops import HigherOrderOperator
from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing
from torch.fx.experimental.proxy_tensor import get_proxy_slot
from torch.fx.experimental.proxy_tensor import track_tensor_tree
from torch.fx.immutable_collections import immutable_dict
from torch.fx.immutable_collections import immutable_list
from torch.fx.node import has_side_effect
import torch.utils._pytree as pytree

from helion._compiler._dynamo.variables import _CONTAINER_WRITES
from helion._compiler._dynamo.variables import _DEVICE_HOST_ALIAS_MUTATION
from helion._compiler._dynamo.variables import _KEYWORD_SAME_INPUTS
from helion._compiler._dynamo.variables import _KEYWORD_WRITE_ERROR
from helion._compiler._dynamo.variables import _STACK_TENSOR_STORES_ALONE
from helion._compiler._dynamo.variables import _UNRECORDED_CONTAINER_WRITE
from helion._compiler._dynamo.variables import CHECKS_ON_THE_DEVICE

if TYPE_CHECKING:
    from torch._subclasses.functional_tensor import BaseFunctionalizeAPI

    from helion.runtime.kernel import Kernel


class HelionKernelSideTable:
    id_to_kernel: ClassVar[dict[int, Kernel]] = {}
    kernel_to_id: ClassVar[dict[Kernel, int]] = {}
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

    # Resets the table (only meant to be used in unit tests)
    # This is only safe assuming single threaded execution
    def reset_table(self) -> None:
        self.id_to_kernel.clear()
        self.kernel_to_id.clear()


helion_kernel_side_table = HelionKernelSideTable()


class HelionKernelWrapperMutation(HigherOrderOperator):
    def __init__(self) -> None:
        super().__init__("helion_kernel_wrapper_mutation", cacheable=True)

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
    return {name: _plain_constant(value) for name, value in constant_args.items()}


def _rebuild_container_args(all_args: dict[str, object]) -> None:
    """Rebuild container params (tuple/list/dict) from flattened keys using pytree."""
    container_specs = all_args.pop("__container_specs", None)
    if not isinstance(container_specs, dict):
        return
    for name, spec_str in container_specs.items():
        spec = pytree.treespec_loads(spec_str)
        elements = [all_args.pop(f"{name}.{i}") for i in range(spec.num_leaves)]
        all_args[name] = pytree.tree_unflatten(elements, spec)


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
            result.append(
                torch.empty(  # pyrefly: ignore[no-matching-overload]
                    spec["shape"],  # pyrefly: ignore[bad-argument-type]
                    dtype=spec["dtype"],  # type: ignore[arg-type]  # pyrefly: ignore[bad-argument-type]
                    device=spec["device"],  # type: ignore[arg-type]
                )
            )
            if repeated:
                tensor_at[i] = result[-1]
    return tuple(result)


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
    if output_spec.get(_UNRECORDED_CONTAINER_WRITE):
        raise RuntimeError(
            "Functionalization cannot preserve a write to a container tensor "
            "when the kernel has no tensor result or recorded mutation. "
            "Call the kernel outside the compiled function."
        )
    if output_spec.get(_STACK_TENSOR_STORES_ALONE):
        # The functional call below declares what the capture recorded: no
        # value and no written param.  A backend that removes calls without
        # a declared effect (aot_eager, Inductor) would remove it, and which
        # backend follows is not known here.
        raise RuntimeError(
            "A kernel that stores through a stack tensor, returns no tensor "
            "and has no argument that the capture records as written in place "
            "is not supported with torch.compile where the backend makes the "
            "captured graph functional: the stores go through device "
            "addresses, a write that the functional call cannot declare, and "
            "a backend that removes a call without declared effects "
            "(aot_eager, inductor) would then run without the kernel. Call "
            "the kernel outside the compiled function."
        )
    unwrapped = ctx.unwrap_tensors(tensor_args)  # pyrefly: ignore[bad-argument-type]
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
        preserve_strides=_CONTAINER_WRITES in output_spec,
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
            preserve_strides=_CONTAINER_WRITES in output_spec,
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
    helion_kernel_wrapper_mutation.fallthrough(key)
    helion_kernel_wrapper_functional.fallthrough(key)
    helion_kernel_wrapper_checking.fallthrough(key)
