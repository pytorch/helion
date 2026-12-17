from __future__ import annotations

import dataclasses
from itertools import starmap
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.fake_tensor import _SymIntOutputStub

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch._ops import OpOverload
    from torch._subclasses.fake_tensor import _CacheKeyState
    from torch._subclasses.fake_tensor import _DispatchCacheEntryOutputInfo
    from torch._subclasses.fake_tensor import _DispatchCacheKey
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

# The subtractions whose metadata PyTorch computes with ``torch._refs.sub``
# (or a C++ copy of it in newer builds), which scales by ``alpha`` unless
# ``alpha`` is 1.  ``torch.sub``, its method and ``torch.subtract`` arrive as
# ``sub.Tensor``, with a number for the other operand too, and ``sub.Scalar``
# is computed as ``sub.Tensor``; the in-place ``sub_`` has metadata of its
# own.
_SCALED_UNLESS_ALPHA_IS_ONE = frozenset(
    {
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.rsub.Tensor,
        torch.ops.aten.rsub.Scalar,
    }
)
_SYMBOLIC_NUMBERS = (torch.SymFloat, torch.SymInt)
# The powers with a scalar operand, and which argument it is.
_SCALAR_OPERAND_OF_A_POWER = {
    torch.ops.aten.pow.Tensor_Scalar: 1,
    torch.ops.aten.pow.Scalar: 0,
}


def _is_scalar_type(schema_type: object) -> bool:
    """Whether an operator's schema types an argument ``Scalar`` (or
    ``Scalar?``)."""
    if isinstance(schema_type, torch.OptionalType):
        schema_type = schema_type.getElementType()
    return isinstance(schema_type, torch.NumberType)


# The ops that lay a tensor out by strides they are given
# (``CompileEnvironment.lays_out_by_strides``).
_LAYOUT_BY_STRIDES = frozenset(
    (
        torch.ops.aten.as_strided,
        torch.ops.aten.as_strided_,
        torch.ops.aten._reshape_alias,
        torch.ops.aten.set_,
        torch.ops.prims.as_strided,
    )
)
# The namespaces of torch's own ops, whose fake implementations lay a view
# out by strides only as the view's own semantics do (an ``as_strided``
# replay of ``view``), which take no stride of a dimension of one element
# into another dimension.
_TORCH_NAMESPACES = frozenset(("aten", "prims"))


def create_fake_tensor_mode(shape_env: ShapeEnv) -> FakeTensorMode:
    """A fake tensor mode that keeps tile provenance when it rebuilds cached
    tensor metadata, and that computes the metadata of a subtraction scaled
    by a symbolic ``alpha``, of a power by a bool, and of an elementwise
    operation with a symbolic bool as a scalar operand."""
    mode = FakeTensorMode(shape_env=shape_env)
    # PyTorch's higher-order operators dispatch on the exact mode type, so
    # customize this instance instead of subclassing FakeTensorMode.
    # PyTorch 2.13 also passes the operator before the input arguments.
    rebuild = cast(
        "Callable[..., FakeTensor | None]", mode._get_output_tensor_from_cache_entry
    )
    # ``dataclasses.replace`` is type-checked against the installed torch's
    # ``_DispatchCacheEntryOutputInfo``; builds before pytorch/pytorch#192047
    # (PyTorch 2.13, the 2026-10-14 nightly) have no ``is_canonical_contiguous``
    # field, although the runtime path below is guarded by the ``getattr``.
    # Loosen the checker's view of the call, as for ``rebuild`` above.
    replace_entry = cast(
        "Callable[..., _DispatchCacheEntryOutputInfo]", dataclasses.replace
    )

    def get_output_tensor_from_cache_entry(
        state: _CacheKeyState,
        entry: _DispatchCacheEntryOutputInfo,
        key: _DispatchCacheKey,
        *args: object,
        **kwargs: object,
    ) -> FakeTensor | None:
        # pytorch/pytorch#192047 rebuilds contiguous outputs with torch.empty.
        # Unlike empty_strided, it unwraps constant-valued SymInts to integers,
        # losing the original expression that identifies a Helion tile axis.
        # Older torch versions have no contiguous-output cache fast path.
        if getattr(entry, "is_canonical_contiguous", False):
            assert entry.metadata is not None
            if any(isinstance(dim, _SymIntOutputStub) for dim in entry.metadata.shape):
                entry = replace_entry(entry, is_canonical_contiguous=False)
        return rebuild(state, entry, key, *args, **kwargs)

    mode._get_output_tensor_from_cache_entry = get_output_tensor_from_cache_entry

    dispatch = mode.dispatch

    def dispatch_with_a_number_for_alpha(
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        # PyTorch decides ``alpha != 1`` with a guard, which a symbolic
        # ``alpha`` (a scalar kernel argument) cannot answer: operands with a
        # symbolic size take a path that does not read ``alpha``, any others
        # (an ``hl.grid`` element, a reduced value, a tensor of static shape)
        # raise GuardOnDataDependentSymNode.  The metadata does not depend
        # on the value, so it is computed with a number in its place: one
        # other than 1, which keeps PyTorch's check of ``alpha``'s type,
        # that eager makes whatever the value.  The traced operation keeps
        # the symbolic ``alpha``; this mode answers its metadata only.
        kwargs = kwargs or {}
        if func not in _SCALED_UNLESS_ALPHA_IS_ONE:
            return dispatch(func, types, args, kwargs)
        # ``alpha`` is a keyword of the Tensor overloads and the third
        # positional argument of ``rsub.Scalar``.
        positional = "alpha" not in kwargs and len(args) > 2
        alpha = args[2] if positional else kwargs.get("alpha")
        if not isinstance(alpha, _SYMBOLIC_NUMBERS):
            return dispatch(func, types, args, kwargs)
        number = 2.0 if isinstance(alpha, torch.SymFloat) else 2
        if positional:
            args = (*args[:2], number, *args[3:])
        else:
            kwargs = {**kwargs, "alpha": number}
        result = dispatch(func, types, args, kwargs)
        if isinstance(result, FakeTensor):
            # Constant operands would have folded with that number.
            result.constant = None
        return result

    def dispatch_with_a_bool_for_a_power(
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        # A bool as the scalar of a power (``x ** flag``, ``flag ** x``).
        #
        # A bool tensor to a bool is a bool tensor in eager, the tensor for
        # True and ones for False (ATen's result type).  PyTorch's
        # reference, which answers here, promotes it to int64
        # (``BOOL_TO_LONG``), so an operation that read the power was traced
        # for another dtype than eager computes in: ``y + y`` of
        # ``y = x ** True`` is True in eager, and was 2, or 0 where the bool
        # sum wrapped.  Its metadata is the tensor's.
        #
        # A bool argument of the kernel under any other tensor: for an
        # integer result the reference converts the scalar with ``int()``,
        # a guard that a symbolic bool cannot answer.  The metadata is that
        # of either value, so it is computed with True in its place; the
        # traced operation keeps the symbolic operand.
        operand = _SCALAR_OPERAND_OF_A_POWER.get(func)
        if operand is None or len(args) <= operand:
            return dispatch_with_true_for_a_bool_operand(func, types, args, kwargs)
        scalar, base = args[operand], args[0]
        if (
            func is torch.ops.aten.pow.Tensor_Scalar
            and isinstance(scalar, (bool, torch.SymBool))
            and isinstance(base, torch.Tensor)
            and base.dtype == torch.bool
        ):
            result = dispatch(torch.ops.aten.clone.default, types, (base,), {})
        elif isinstance(scalar, torch.SymBool):
            args = (*args[:operand], True, *args[operand + 1 :])
            result = dispatch(func, types, args, kwargs or {})
        else:
            return dispatch_with_true_for_a_bool_operand(func, types, args, kwargs)
        if isinstance(result, FakeTensor):
            # Constant operands would have folded with that value.
            result.constant = None
        return result

    def dispatch_with_true_for_a_bool_operand(
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        # A symbolic bool as a scalar operand of an elementwise operation
        # (``mask & (row < rows)``, ``mask == flag``).
        #
        # PyTorch's reference converts the scalar to the operation's
        # computation dtype with a Python conversion (``bool()`` for a bool
        # tensor): a guard that a symbolic bool of a kernel argument cannot
        # answer, and that Helion refuses for a bool that compares a loop
        # symbol in a function the kernel calls, although the operation
        # itself is traced and keeps the symbol.  An elementwise
        # operation's metadata (the broadcast shape and the promoted dtype)
        # depends on the scalar's type and not on its value, so it is
        # computed with True in its place; the traced operation keeps the
        # symbolic operand.
        kwargs = kwargs or {}
        if torch.Tag.pointwise not in func.tags or not any(
            isinstance(value, torch.SymBool) for value in (*args, *kwargs.values())
        ):
            return dispatch_with_a_number_for_alpha(func, types, args, kwargs)
        scalars = {
            argument.name
            for argument in func._schema.arguments
            if _is_scalar_type(argument.type)
        }
        names = [argument.name for argument in func._schema.arguments]
        replaced = False

        def concrete(name: str, value: object) -> object:
            nonlocal replaced
            if name in scalars and isinstance(value, torch.SymBool):
                replaced = True
                return True
            return value

        args = tuple(starmap(concrete, zip(names, args, strict=False)))
        kwargs = {name: concrete(name, value) for name, value in kwargs.items()}
        result = dispatch_with_a_number_for_alpha(func, types, args, kwargs)
        if replaced and isinstance(result, FakeTensor):
            # Constant operands would have folded with that value.
            result.constant = None
        return result

    by_power = dispatch_with_a_bool_for_a_power
    # The namespaces of the ops whose dispatch is running: an op's fake
    # implementation dispatches the ops it decomposes into (a view replayed
    # as ``as_strided``) within it.
    enclosing: list[str] = []

    def dispatch_noting_a_layout_by_strides(
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        """Note an op that lays a tensor out by strides it gives
        (``CompileEnvironment.lays_out_by_strides``): one the traced code
        calls, however it reached it (an alias too), or one an operator other
        than torch's own dispatches in its implementation; not one that only
        torch's ops dispatch in theirs."""
        if func.overloadpacket in _LAYOUT_BY_STRIDES and not (
            enclosing and all(name in _TORCH_NAMESPACES for name in enclosing)
        ):
            from .compile_environment import CompileEnvironment

            if CompileEnvironment.has_current():
                CompileEnvironment.current().lays_out_by_strides = True
        enclosing.append(func.namespace)
        try:
            return by_power(func, types, args, kwargs)
        finally:
            enclosing.pop()

    mode.dispatch = dispatch_noting_a_layout_by_strides
    return mode
