"""Runtime tensor-storage proofs and their dispatch-cache guards."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Hashable
from contextlib import contextmanager
from contextlib import nullcontext
from contextvars import ContextVar
import dataclasses
from functools import cache
from functools import cached_property
from functools import partial
import itertools
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch._dynamo.source import GetItemSource
from torch._dynamo.source import LocalSource
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._inductor.codegen.wrapper import pexpr
from torch._subclasses import FakeTensor
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.fx.experimental.symbolic_shapes import guard_bool
from torch.fx.experimental.symbolic_shapes import guard_int
from torch.fx.experimental.symbolic_shapes import statically_known_true

from .._utils import exec_guard_source
from .compile_environment import RuntimeInputSpecialization
from .compile_environment import _is_supported_tensor_input_source
from .compile_environment import _replay_tensor_input_source
from .compile_environment import _symint_expr

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch._guards import Source

    from .compile_environment import CompileEnvironment
    from .compile_environment import PreparedGuardFactory
    from .device_ir import DeviceIR


def _prepared_guard_source(
    namespace: dict[str, object],
    name: str,
    extract: Callable[[Sequence[object]], Hashable],
) -> str:
    """The expression a generated prepared guard reads a source through:
    ``args[i]`` for a plain argument (the extractor carries its index), else
    a call of the extractor bound into ``namespace``."""
    index = getattr(extract, "_helion_arg_index", None)
    if type(index) is int:
        return f"args[{index}]"
    namespace[name] = extract
    return f"{name}(args)"


# A span that meets every nonempty MPS storage's: no proof it is apart.
_UNPROVEN_MPS_SPAN = (0, 1 << 64)


def mps_allocator_owns(storage: torch.UntypedStorage) -> bool:
    """Whether PyTorch's MPS allocator owns ``storage``'s buffer, which it
    then keeps apart from every other live buffer it owns.  Its host-alias
    API checks that; a buffer brought in from outside (DLPack) cannot be
    proven apart from another, nor can any buffer on a Torch without it."""
    # Looked up on each call: it is optional on older supported Torch
    # (e.g. 2.9), and a test stands in for such a Torch by removing it.
    host_alias = getattr(torch._C, "_mps_host_alias_storage", None)
    if host_alias is None:
        return False
    try:
        host_alias(storage)
    except RuntimeError:
        return False
    return True


def _mps_storage_span(storage: torch.UntypedStorage) -> tuple[int, int]:
    """The ``[start, end)`` an MPS storage covers as the disjointness key
    compares it.

    An MPS data pointer is the storage's ``id<MTLBuffer>``, not an address:
    two buffers' handles lie a few hundred bytes apart whatever their sizes,
    so byte ranges from them intersect at random and the matrix would change
    between calls with nothing but allocations.  An allocator-owned storage
    spans one unit instead: two meet exactly when they are one buffer (views
    of one tensor).  Any other storage meets every nonempty one, as no proof
    keeps it apart; an empty storage stays empty.
    """
    start = int(storage.data_ptr())
    if not storage.nbytes():
        return start, start
    if mps_allocator_owns(storage):
        return start, start + 1
    return _UNPROVEN_MPS_SPAN


# The entry of two tensors that share a storage and no element of it, as
# ``out[:, :32]`` and ``out[:, 32:]`` do.  Not True, which says the storages lie
# apart: another view of either storage may still meet the other tensor.
ELEMENTS_APART = "elements"


def elements_lie_apart(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Whether two strided tensors provably share no element: their address
    ranges do not meet, or they are boxes of one lattice whose coordinates
    differ along some dim.  ``out[:, :32]`` and ``out[:, 32:]`` of a ``[4, 64]``
    tensor interleave in memory, with strides ``(64, 1)`` and 32 elements
    between their first ones: that offset is 32 along the dim of stride 1,
    past the 32 indices of the left one there.  Views that lie apart with a
    negative offset along some dim may go unproven.  A standalone export holds
    a copy (``_standalone_elements_lie_apart``)."""
    itemsize = left.dtype.itemsize
    if not left.numel() or not right.numel():
        return True
    if itemsize != right.dtype.itemsize:
        return False
    offset = right.data_ptr() - left.data_ptr()
    if offset < 0:
        left, right, offset = right, left, -offset
    if offset % itemsize:
        return False
    offset //= itemsize
    if offset > sum(
        (size - 1) * stride
        for size, stride in zip(left.shape, left.stride(), strict=True)
    ):
        return True
    if left.ndim != right.ndim:
        return False
    # Per stride, the elements of each along it; stride 1 may be no dim's, as
    # in ``x[::2]`` beside ``x[1::2]``.
    extents: dict[int, tuple[int, int]] = {}
    for n, s, m, t in zip(
        left.shape, left.stride(), right.shape, right.stride(), strict=True
    ):
        if n == 1 and m == 1:
            continue
        stride = t if n == 1 else s
        if (n > 1 and m > 1 and s != t) or stride == 0 or stride in extents:
            return False
        extents[stride] = n, m
    extents.setdefault(1, (1, 1))
    apart = False
    steps = []
    for stride in sorted(extents, reverse=True):
        n, m = extents[stride]
        start, offset = divmod(offset, stride)
        apart = apart or start >= n
        steps.append((stride, max(n, start + m)))
    # The coordinates of both boxes name distinct addresses where each stride
    # steps past all the ones below it.
    reach = 0
    for stride, extent in reversed(steps):
        if stride <= reach:
            return False
        reach += stride * (extent - 1)
    return apart


def _tensor_storage_disjoint_matrix_signature(
    values: Sequence[object],
) -> Hashable:
    """Classify every pair while reading each tensor's storage only once."""
    spans: list[tuple[torch.device, int, int] | None] = []
    for value in values:
        if not isinstance(value, torch.Tensor) or isinstance(value, FakeTensor):
            spans.append(None)
            continue
        storage = value.untyped_storage()
        if value.is_mps:
            start, end = _mps_storage_span(storage)
        else:
            start = int(storage.data_ptr())
            end = start + storage.nbytes()
        spans.append((value.device, start, end))

    result: list[bool] = []
    for left, right in itertools.combinations(spans, 2):
        if left is None or right is None:
            result.append(False)
        elif left[1] == left[2] or right[1] == right[2] or left[0] != right[0]:
            result.append(True)
        else:
            result.append(left[2] <= right[1] or right[2] <= left[1])
    return tuple(result)


def _tensor_view_disjoint_matrix_signature(values: Sequence[object]) -> Hashable:
    """The storage matrix of a backend that tells views apart
    (``Backend.tells_views_apart``): ``ELEMENTS_APART`` for two tensors whose
    storages overlap and that share no element."""
    storages = cast(
        "tuple[bool, ...]", _tensor_storage_disjoint_matrix_signature(values)
    )
    return tuple(
        apart or (_views_lie_apart(left, right) and ELEMENTS_APART)
        for apart, (left, right) in zip(
            storages, itertools.combinations(values, 2), strict=True
        )
    )


def _views_lie_apart(left: object, right: object) -> bool:
    return (
        isinstance(left, torch.Tensor)
        and isinstance(right, torch.Tensor)
        and not isinstance(left, FakeTensor)
        and not isinstance(right, FakeTensor)
        and left.layout is torch.strided
        and right.layout is torch.strided
        and elements_lie_apart(left, right)
    )


def _views_lie_as_before(
    pairs: Sequence[tuple[int, int, bool]],
) -> Callable[[Sequence[torch.Tensor]], bool]:
    """The part of a prepared guard that asks, for each ``(left, right, apart)``
    of ``pairs``, whether these two tensors of a call lie apart
    (``_views_lie_apart``) as ``apart`` says.  Their dtypes, sizes and strides are
    pinned, so the answers depend on the offsets between them alone, and those
    are the same from call to call where a graph passes the parts of one buffer.
    So the offsets of the last call that passed are kept, one for each link of a
    tree over the tensors that some pair relates: with ``n`` views of a buffer
    ``n - 1`` numbers, not one for each pair."""
    links: list[tuple[int, int]] = []
    group: dict[int, set[int]] = {}
    for left, right, _apart in pairs:
        one, other = group.setdefault(left, {left}), group.setdefault(right, {right})
        if one is not other:
            links.append((left, right))
            one |= other
            group.update(dict.fromkeys(other, one))
    known: tuple[int, ...] | None = None

    def as_before(tensors: Sequence[torch.Tensor]) -> bool:
        nonlocal known
        offsets = tuple(
            tensors[right].data_ptr() - tensors[left].data_ptr()
            for left, right in links
        )
        if offsets == known:
            return True
        if any(
            _views_lie_apart(tensors[left], tensors[right]) is not apart
            for left, right, apart in pairs
        ):
            return False
        known = offsets
        return True

    return as_before


def _tensor_storage_disjoint_prepared_guard(
    source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
    expected: Hashable,
    *,
    views: bool = False,
) -> Callable[[Sequence[object]], bool]:
    """Prepared-call predicate for ``_tensor_storage_disjoint_matrix_signature``,
    or with ``views`` for ``_tensor_view_disjoint_matrix_signature``.

    Source types and devices are pinned by the prepared argument guard, so a
    pair's entry can only change through the storage spans themselves.  Each
    span is read once and every pair is re-evaluated against its pinned
    entry.  A pair the classifier proved disjoint through differing devices
    may be rejected here (the spans are compared regardless), which only
    costs a fallback to the full dispatch path.  A pair's spans are compared
    before either is asked whether it is empty: every call evaluates the
    predicate of every pair, and two storages that hold elements apart are
    the common answer.  A CPU or CUDA storage's span is read inline; only
    an MPS storage takes the call to ``_mps_storage_span``.  With ``views``
    the pairs whose storages overlapped are asked whether their elements do
    (``_views_lie_as_before``).
    """
    namespace: dict[str, object] = {"_mps_storage_span": _mps_storage_span}
    lines = ["def guard(args):"]
    for index, extract in enumerate(source_extractors):
        source = _prepared_guard_source(namespace, f"extract_{index}", extract)
        lines.extend(
            (
                f"    tensor_{index} = {source}",
                f"    storage_{index} = tensor_{index}.untyped_storage()",
                f"    if tensor_{index}.is_mps:",
                (
                    f"        start_{index}, end_{index} = "
                    f"_mps_storage_span(storage_{index})"
                ),
                "    else:",
                f"        start_{index} = storage_{index}.data_ptr()",
                f"        end_{index} = start_{index} + storage_{index}.nbytes()",
            )
        )
    conditions: list[str] = []
    overlapping: list[tuple[int, int, bool]] = []
    for (left, right), disjoint in zip(
        itertools.combinations(range(len(source_extractors)), 2),
        cast("tuple[bool | str, ...]", expected),
        strict=True,
    ):
        predicate = (
            f"(end_{left} <= start_{right} or end_{right} <= start_{left}"
            f" or start_{left} == end_{left} or start_{right} == end_{right})"
        )
        conditions.append(predicate if disjoint is True else f"not {predicate}")
        if views and disjoint is not True:
            overlapping.append((left, right, disjoint == ELEMENTS_APART))
    if overlapping:
        namespace["views_lie_as_before"] = _views_lie_as_before(overlapping)
        tensors = ", ".join(f"tensor_{i}" for i in range(len(source_extractors)))
        conditions.append(f"views_lie_as_before(({tensors}))")
    lines.append(f"    return {' and '.join(conditions) or 'True'}")
    return exec_guard_source("\n".join(lines), namespace, "guard")


def _tensor_alias_sources(env: CompileEnvironment) -> tuple[Source, ...]:
    sources: list[Source] = []
    # Enumerate direct host tensor arguments by their argument names rather
    # than only asking FakeTensor -> Source.  FakeTensorConverter deliberately
    # reuses one FakeTensor when the same real tensor is passed in two argument
    # slots.  That makes the reverse mapping ambiguous, but the two explicit
    # argument Sources remain distinct and must both participate in the
    # cache-specialized alias matrix.
    from .host_function import HostFunction

    for name, value in HostFunction.current().params.arguments.items():
        if isinstance(value, torch.Tensor):
            sources.append(LocalSource(name, is_input=True))
    for tensor in env.input_sources:
        source = env.tensor_input_source(tensor)
        if source is not None and source not in sources:
            sources.append(source)
    return tuple(sources)


_TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY = "tensor_storage_disjoint_matrix_v1"


def _canonical_contiguous_layout(values: Sequence[object]) -> bool:
    """Check canonical strides, including dimensions is_contiguous ignores."""
    if len(values) != 1 or not isinstance(values[0], torch.Tensor):
        return False
    tensor = values[0]
    if tensor.layout != torch.strided:
        return False
    expected: int | torch.SymInt = 1
    for size, stride in reversed(
        tuple(zip(tensor.size(), tensor.stride(), strict=True))
    ):
        if not statically_known_true(stride == expected):
            return False
        expected = expected * torch.sym_max(size, 1)
    return True


def _layout_extent_class(value: int | torch.SymInt) -> int | None:
    # Symbolic outer-tracer metadata proves its class where it can.  A backed
    # size that the outer ShapeEnv cannot class (a compound one, such as
    # s // 2 from another kernel's result) is guarded there: capture binds it
    # as a literal at 0 or 1 (``CompileEnvironment._maybe_recreate_symint``),
    # as that ShapeEnv binds its own sizes, so the guard recompiles only where
    # the size reaches 0 or 1.
    if statically_known_true(value == 0):
        return 0
    if statically_known_true(value == 1):
        return 1
    if statically_known_true(value > 1):
        return 2
    if isinstance(value, torch.SymInt) and not free_unbacked_symbols(value.node.expr):
        return 2 if guard_bool(value > 1) else guard_int(value)
    return None


def _layout_min(*values: int | torch.SymInt) -> int | torch.SymInt:
    if all(type(value) is int for value in values):
        return min(values)
    result = values[0]
    for value in values[1:]:
        result = torch.sym_min(result, value)
    return result


def _layout_max(*values: int | torch.SymInt) -> int | torch.SymInt:
    if all(type(value) is int for value in values):
        return max(values)
    result = values[0]
    for value in values[1:]:
        result = torch.sym_max(result, value)
    return result


@dataclasses.dataclass(frozen=True)
class _CanonicalLayoutClassifier:
    """Relocatable arithmetic with separately proved dispatch eligibility.

    The type identifies the supported evaluator. Fast/prepared reuse also
    requires covered source paths and a predicate for any unpinned layout.
    """

    require_canonical_input: bool
    expressions: tuple[str, ...]
    parameter_count: int
    _evaluate: Callable[..., tuple[int | torch.SymInt, ...]] = dataclasses.field(
        init=False, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        names = tuple(f"v{i}" for i in range(self.parameter_count))
        # pexpr also prints operators we deliberately do not replay as metadata.
        allowed = (
            ast.Expression,
            ast.BinOp,
            ast.UnaryOp,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.FloorDiv,
            ast.Mod,
            ast.USub,
            ast.UAdd,
            ast.Call,
            ast.Name,
            ast.Load,
            ast.Constant,
        )
        for expression in self.expressions:
            nodes = ast.walk(ast.parse(expression, mode="eval"))
            if any(
                not isinstance(node, allowed)
                or isinstance(node, ast.Name)
                and node.id not in (*names, "min", "max")
                or isinstance(node, ast.Call)
                and (
                    not isinstance(node.func, ast.Name)
                    or node.func.id not in ("min", "max")
                )
                or isinstance(node, ast.Constant)
                and type(node.value) is not int
                for node in nodes
            ):
                raise ValueError("Unsupported canonical layout metadata expression")
        result = f"({', '.join(self.expressions)},)" if self.expressions else "()"
        evaluate = cast(
            "Callable[..., tuple[int | torch.SymInt, ...]]",
            eval(
                f"lambda {', '.join(names)}: {result}",
                {"min": _layout_min, "max": _layout_max},
            ),
        )
        object.__setattr__(self, "_evaluate", evaluate)

    def __call__(self, values: Sequence[object]) -> tuple[bool, tuple[int, ...]] | None:
        offset = int(self.require_canonical_input)
        canonical = not offset or _canonical_contiguous_layout(values[:1])
        if not canonical:
            # This binding uses runtime strides, so extent classes cannot
            # enable any part of the unused canonical-layout proof.
            return False, ()
        try:
            classes = tuple(
                _layout_extent_class(size) for size in self._evaluate(*values[offset:])
            )
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        return None if None in classes else (True, cast("tuple[int, ...]", classes))


def _canonical_metadata_guard_factory(
    env: CompileEnvironment,
    sources: tuple[Source, ...],
    require_canonical_input: bool,
) -> PreparedGuardFactory | None:
    # Fast/prepared argument metadata covers exact ordinary containers and
    # Tensor/Parameter leaves. It does not cover arbitrary attributes or
    # custom __getitem__ behavior, even when those sources are replayable.
    for source in sources:
        base = source.base if isinstance(source, TensorPropertySource) else source
        indices: list[int | str] = []
        while isinstance(base, GetItemSource):
            if base.index_is_slice or type(base.index) not in (int, str):
                return None
            indices.append(cast("int | str", base.index))
            base = base.base
        if not isinstance(base, LocalSource):
            return None
        value = env.runtime_arg_values_by_name.get(base.local_name)
        for index in reversed(indices):
            if type(value) is dict:
                value = cast("dict[int | str, object]", value)[index]
            elif type(value) in (tuple, list) and isinstance(index, int):
                value = cast("Sequence[object]", value)[index]
            else:
                return None
        if type(value) not in (torch.Tensor, torch.nn.Parameter):
            return None

    def factory(
        extractors: Sequence[Callable[[Sequence[object]], Hashable]],
        _expected: Hashable,
    ) -> Callable[[Sequence[object]], bool]:
        if require_canonical_input:
            extract = extractors[0]

            def guard(args: Sequence[object]) -> bool:
                # Python's prepared metadata fallback does not pin layout.
                # Keep this residual check even when sizes/strides are equal.
                return cast("torch.Tensor", extract(args)).layout == torch.strided

            return guard
        return lambda _args: True

    return factory


def _guard_canonical_layout(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    *,
    require_input: bool,
    coalesce_degenerate: bool = False,
) -> tuple[int | None, ...] | None:
    """Key the exact derived extent classes and, optionally, input layout.

    Canonical formulas may have lost max(size, 1) under ShapeEnv's ranges.
    Guard the derived sizes themselves, not the input sizes: n-3 can cross
    one while n stays nondegenerate. Compile metadata-only arithmetic once;
    dispatch performs no symbolic substitution or tensor computation.
    A rank-one compaction proof can coalesce zero/one because both decline
    exact layout; the returned class is not used to rewrite those extents.
    """
    if not env.runtime_arg_values_by_name:
        return None
    source = None
    input_view = False
    if require_input:
        source = env.tensor_stride_input_source(tensor)
        if source is None:
            input_view = True
            owners = [
                value
                for value in env.input_sources
                if value.untyped_storage() == tensor.untyped_storage()
            ]
            if len(owners) != 1:
                return None
            source = env.tensor_stride_input_source(owners[0])
        if source is None:
            return None
    # Direct input canonical strides are checked on every call. The leading
    # size enters no stride product, so retain it symbolically without asking
    # an outer tracer to decide whether a compound size is zero/one/larger.
    preserve_leading = require_input and not input_view and tensor.ndim > 0
    expressions: list[sympy.Expr] = []
    for size in tensor.size()[int(preserve_leading) :]:
        expression = (
            _symint_expr(size)
            if isinstance(size, torch.SymInt)
            else sympy.Integer(size)
        )
        if expression is None:
            return None
        expressions.append(expression)
    # Prefer a size property of the whole expression before symbol leaves.
    whole_properties: dict[sympy.Expr, list[TensorPropertySource]] = {}
    for input_tensor, input_source in env.input_sources.items():
        if not _is_supported_tensor_input_source(input_source):
            continue
        # Inferred stride expressions can equal size products only for the
        # representative layout. They are not projections of that arithmetic
        # on a later padded or empty input.
        for dim, value in enumerate(input_tensor.size()):
            if isinstance(value, torch.SymInt):
                expression = _symint_expr(value)
                if expression is not None:
                    whole_properties.setdefault(expression, []).append(
                        TensorPropertySource(input_source, TensorProperty.SIZE, dim)
                    )
    properties: dict[sympy.Expr, TensorPropertySource] = {
        expr: min(whole_properties[expr], key=repr)
        for expr in expressions
        if expr in whole_properties
    }
    symbols = set().union(
        *(expr.free_symbols for expr in expressions if expr not in properties)
    )
    for symbol in symbols:
        if not isinstance(symbol, sympy.Symbol):
            return None
        candidates = [
            item
            for item in env.shape_env.var_to_sources.get(symbol, ())
            if isinstance(item, TensorPropertySource)
            and item.prop in (TensorProperty.SIZE, TensorProperty.STRIDE)
            and _is_supported_tensor_input_source(item.base)
        ]
        if not candidates:
            return None
        properties[symbol] = min(candidates, key=repr)
    leaves = tuple(sorted(set(properties.values()), key=repr))
    names = tuple(f"v{i}" for i in range(len(leaves)))
    replacements = {
        symbol: sympy.Symbol(names[leaves.index(prop)], integer=True)
        for symbol, prop in properties.items()
    }
    code = tuple(
        pexpr(expr.xreplace(replacements), simplify=False) for expr in expressions
    )
    if coalesce_degenerate:
        assert not require_input and tensor.ndim == 1
        # Wrap after source normalization so symbolic range assumptions cannot
        # simplify away the clamp before it is replayed on actual metadata.
        code = tuple(f"max(1, {expr})" for expr in code)
    try:
        classifier = _CanonicalLayoutClassifier(source is not None, code, len(leaves))
    except ValueError:
        return None
    sources = ((source,) if source is not None else ()) + leaves

    identity = ("canonical_layout_v2", tuple(map(repr, sources)), code)
    env.register_runtime_input_specialization(
        repr(identity),
        RuntimeInputSpecialization(
            sources=sources,
            classifier_identity=identity,
            classifier=classifier,
            prepared_guard_factory=_canonical_metadata_guard_factory(
                env, sources, source is not None
            ),
        ),
    )
    values: list[object] = []
    for item in sources:
        if isinstance(item, TensorPropertySource):
            value = _replay_tensor_input_source(
                item.base, env.runtime_arg_values_by_name
            )
            if not isinstance(value, torch.Tensor):
                return None
            assert item.idx is not None
            values.append(
                value.size(item.idx)
                if item.prop == TensorProperty.SIZE
                else value.stride(item.idx)
            )
        else:
            values.append(
                _replay_tensor_input_source(item, env.runtime_arg_values_by_name)
            )
    result = classifier(values)
    env.bound_metadata_specialization_results.setdefault(repr(identity), result)
    if result is None or not result[0]:
        return None
    classes = result[1]
    # A view can preserve noncanonical singleton/empty strides even when its
    # owner is canonical. Its representative formula is not a proof there.
    if input_view and any(value != 2 for value in classes):
        return None
    return (None, *classes) if preserve_leading else classes


def register_tensor_alias_specializations(env: CompileEnvironment) -> None:
    """Cache-key runtime alias facts used by memory-reordering passes.

    Different kernel argument names are not a non-aliasing proof: callers may
    pass the same tensor or overlapping views.  Recording the storage-overlap
    predicate in the bound-kernel key lets codegen use a positive runtime fact
    without reusing that code for a later aliasing launch.
    """
    sources = _tensor_alias_sources(env)
    if len(sources) < 2:
        return
    env.register_runtime_input_specialization(
        _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
        _disjoint_matrix_specialization(sources, env.backend.tells_views_apart),
    )


def _disjoint_matrix_specialization(
    sources: tuple[Source, ...], views: bool
) -> RuntimeInputSpecialization:
    names = tuple(map(repr, sources))
    if not views:
        return RuntimeInputSpecialization(
            sources=sources,
            classifier_identity=("storage_span_disjoint_matrix_v1", names),
            classifier=_tensor_storage_disjoint_matrix_signature,
            reusable_tensor_properties=frozenset(("storage_span",)),
            prepared_guard_factory=_tensor_storage_disjoint_prepared_guard,
        )
    return RuntimeInputSpecialization(
        sources=sources,
        classifier_identity=("view_disjoint_matrix_v1", names),
        classifier=_tensor_view_disjoint_matrix_signature,
        # Beside the pointers, the shapes and strides that a prepared call pins;
        # the full dispatch runs the classifier on every call.
        reusable_tensor_properties=frozenset(("data_ptr", "storage_span")),
        prepared_guard_factory=partial(
            _tensor_storage_disjoint_prepared_guard, views=True
        ),
    )


def _single_storage_origin(env: CompileEnvironment, tensor: torch.Tensor) -> bool:
    # A wrapper can trace a choice as a direct input or a view of one.
    # Its entry span does not cover the other possible owners.
    return len(env.tensor_storage_provenance(tensor) or ()) == 1


def runtime_tensors_have_disjoint_storage(
    env: CompileEnvironment,
    left: torch.Tensor,
    right: torch.Tensor,
    recordable: Sequence[Source],
) -> bool:
    """Inspect live storage without registering a cache guard.

    Reuse ``recordable`` only within one read-only candidate proof.
    A transform using this provisional fact must register the alias
    specialization before committing its rewrite.
    """
    sources: list[Source] = []
    for tensor in (left, right):
        if not _single_storage_origin(env, tensor):
            return False
        source = env.tensor_storage_input_source(tensor)
        if source is None or source not in recordable or source in sources:
            return False
        sources.append(source)
    values = tuple(
        _replay_tensor_input_source(source, env.runtime_arg_values_by_name)
        for source in sources
    )
    return _tensor_storage_disjoint_matrix_signature(values) == (True,)


def runtime_tensors_are_proven_disjoint(
    env: CompileEnvironment,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    allow_unbound: bool = False,
) -> bool:
    """Return a cache-specialized positive runtime storage-disjointness fact."""
    if not _single_storage_origin(env, left) or not _single_storage_origin(env, right):
        return False
    left_source = env.tensor_input_source(left)
    right_source = env.tensor_input_source(right)
    if left_source is None:
        left_source = env.tensor_storage_input_source(left)
    if right_source is None:
        right_source = env.tensor_storage_input_source(right)
    if left_source is None or right_source is None:
        return False
    return runtime_tensor_sources_are_proven_disjoint(
        env, left_source, right_source, allow_unbound=allow_unbound
    )


def runtime_tensor_sources_are_proven_disjoint(
    env: CompileEnvironment,
    left_source: Source,
    right_source: Source,
    *,
    allow_unbound: bool = False,
) -> bool:
    """Return a cache-specialized storage fact for explicit input Sources.

    Search registration runs during binding, before its immutable facts are
    recorded. It may opt into live facts from the registered classifier.
    Codegen must retain the default requirement for a bound fact.
    """
    return _storage_fact(env, left_source, right_source, allow_unbound) is True


def _storage_fact(
    env: CompileEnvironment, left_source: Source, right_source: Source, unbound: bool
) -> bool | str:
    """The entry of the storage matrix for two inputs, False without one."""
    if left_source == right_source:
        return False
    query = _storage_query(env, unbound)
    if not query.valid_source(left_source) or not query.valid_source(right_source):
        return False
    if query.matrix is None:
        return False
    indices, facts = query.matrix
    if left_source not in indices or right_source not in indices:
        return False
    i, j = sorted((indices[left_source], indices[right_source]))
    # itertools.combinations emits rows of length n-1, n-2, ... .
    offset = i * (2 * len(indices) - i - 1) // 2
    return facts[offset + j - i - 1]


def runtime_arguments_overlap(
    env: CompileEnvironment, left: torch.Tensor, right: torch.Tensor
) -> bool:
    """Whether the storages of the arguments behind two tensors shared bytes at
    the call, those of two views without a common element, too.

    False also where ``register_tensor_alias_specializations`` recorded
    nothing. Unlike the proofs above this holds for the arguments alone, not
    for what the host code did with them since.
    """
    matrix = _storage_query(env, allow_unbound=True).matrix
    first = env.tensor_storage_input_source(left)
    second = env.tensor_storage_input_source(right)
    if matrix is None or first is None or second is None or first == second:
        return False
    indices, facts = matrix
    pairs = dict(zip(itertools.combinations(indices, 2), facts, strict=True))
    fact = pairs.get((first, second), pairs.get((second, first)))
    return fact is False or fact == ELEMENTS_APART


@dataclasses.dataclass
class _StorageQuery:
    env: CompileEnvironment
    allow_unbound: bool
    _valid: dict[Source, bool] = dataclasses.field(default_factory=dict, init=False)

    @cached_property
    def input_storages(self) -> dict[torch.UntypedStorage, torch.Tensor]:
        return {t.untyped_storage(): t for t in self.env.input_sources}

    @cached_property
    def matrix(self) -> tuple[dict[Source, int], tuple[bool | str, ...]] | None:
        return _validated_storage_matrix(self.env, self.allow_unbound)

    def valid_source(self, source: Source) -> bool:
        if source in self._valid:
            return self._valid[source]
        from .host_function import HostFunction

        # Input-span guards describe arguments at entry, not their storage
        # after a host mutation. Check registered aliases too.
        tensor = _replay_tensor_input_source(
            source, HostFunction.current().params.arguments
        )
        env = self.env
        valid = not (
            isinstance(tensor, torch.Tensor) and not _single_storage_origin(env, tensor)
        ) and not any(
            registered == source and not _single_storage_origin(env, value)
            for value, registered in env.input_sources.items()
        )
        self._valid[source] = valid
        return valid


_QUERY: ContextVar[_StorageQuery | None] = ContextVar("storage_query", default=None)


@contextmanager
def storage_query(env: CompileEnvironment, *, allow_unbound: bool) -> Iterator[None]:
    """Share checks through backend callbacks for one read-only scan.

    For out[i] = a[i] + b[i] + c[i] + ..., rebuilding the whole input
    matrix for each pair is quartic. Revalidate on the next scan, even on
    the same bound kernel, since its arguments may now alias.
    """
    token = _QUERY.set(_StorageQuery(env, allow_unbound))
    try:
        yield
    finally:
        _QUERY.reset(token)


def _storage_query(env: CompileEnvironment, allow_unbound: bool) -> _StorageQuery:
    query = _QUERY.get()
    if query is not None and query.env is env and query.allow_unbound == allow_unbound:
        return query
    return _StorageQuery(env, allow_unbound)


def _validated_storage_matrix(
    env: CompileEnvironment, allow_unbound: bool
) -> tuple[dict[Source, int], tuple[bool | str, ...]] | None:
    specialization = env.runtime_input_specializations.get(
        _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
    )
    sources = _tensor_alias_sources(env)
    if specialization != _disjoint_matrix_specialization(
        sources, env.backend.tells_views_apart
    ):
        return None
    assert specialization is not None
    # This immutable matrix was recorded from the bound kernel's dispatch key.
    # Recompilation may outlive its construction tensors, which are held only
    # weakly. Missing live arguments do not invalidate a cache-specialized fact.
    facts = env.bound_runtime_input_specialization_results.get(
        _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
    )
    runtime_values = tuple(
        _replay_tensor_input_source(source, env.runtime_arg_values_by_name)
        for source in sources
    )
    live_facts = specialization.classifier(runtime_values)
    assert isinstance(live_facts, tuple)
    if (
        allow_unbound
        and _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
        not in env.bound_runtime_input_specialization_results
    ):
        facts = live_facts
    if (
        not isinstance(facts, tuple)
        or len(facts) != len(sources) * (len(sources) - 1) // 2
        or any(type(fact) is not bool and fact != ELEMENTS_APART for fact in facts)
    ):
        return None
    live = tuple(
        isinstance(value, torch.Tensor) and not isinstance(value, FakeTensor)
        for value in runtime_values
    )
    # Keep rejecting contradictory live arguments, including a partial weak
    # fallback where only some construction tensors are still alive.
    if any(
        left_live and right_live and live_fact != fact
        for (left_live, right_live), live_fact, fact in zip(
            itertools.combinations(live, 2), live_facts, facts, strict=True
        )
    ):
        return None
    return {source: i for i, source in enumerate(sources)}, facts


def tensors_have_proven_disjoint_storage(
    env: CompileEnvironment,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    allow_unbound: bool = False,
    runtime_proof: Callable[[torch.Tensor, torch.Tensor], bool] | None = None,
) -> bool:
    """Prove every possible origin pair, without trusting synthetic storage.

    A factory can prove disjointness from another allocation or known input.
    External pairs require the caller's input-span policy. The default uses
    registered runtime facts; read-only candidate proofs and backend-owned
    codegen proofs may supply a narrower callback. No callback may restore
    missing or invalidated provenance.
    """
    left_origins = env.tensor_storage_provenance(left)
    right_origins = env.tensor_storage_provenance(right)
    if not left_origins or not right_origins:
        # This allocation proof is independent of input span facts discarded
        # by an earlier opaque effect. It cannot bless joined or old outputs.
        return env.fresh_allocation_is_disjoint_from_input(
            left, right
        ) or env.fresh_allocation_is_disjoint_from_input(right, left)
    input_storages = _storage_query(env, allow_unbound).input_storages
    for (left_storage, left_fresh), (right_storage, right_fresh) in itertools.product(
        left_origins, right_origins
    ):
        if left_storage == right_storage:
            return False
        left_input = input_storages.get(left_storage)
        right_input = input_storages.get(right_storage)
        if (left_fresh and (right_fresh or right_input is not None)) or (
            right_fresh and left_input is not None
        ):
            continue
        if left_input is None or right_input is None:
            return False
        if runtime_proof is not None:
            disjoint = runtime_proof(left_input, right_input)
        else:
            disjoint = runtime_tensors_are_proven_disjoint(
                env, left_input, right_input, allow_unbound=allow_unbound
            )
        if not disjoint:
            return False
    return True


def _writes_lie_apart(
    env: CompileEnvironment,
    ir: DeviceIR,
    apart: Callable[[torch.Tensor, torch.Tensor], bool],
) -> bool:
    """Whether each tensor that the device code may write is ``apart`` from every
    other tensor of the wrapper, and the code reaches no other memory.

    Where one is not, the order of its accesses is not kept in general
    (KNOWN_GAPS.md, ``cute-lane-loop-runs-accesses-lane-by-lane`` and
    ``rolled-sweep-interleaves-overlapping-views``), and a proof about the other
    tensors can make that show.  With ``a = buf[:, :48]``, ``b = buf[:, 47:95]``
    and ``c`` behind them::

        b[row, :24] = d[row, 24:]
        a[row, :] = c[row, :]

    all threads store ``a[row, 47]``, which is ``b[row, 0]``, by the element.  With
    ``a`` and ``c`` proven apart, ``a`` goes in packets instead, and now and then a
    launch leaves the older value there.  So every pair keeps the order that it has
    without the proof.  It is the same where ``b`` is no argument: a view
    ``x.as_strided(...)`` that reaches past ``x``, a tensor of the kernel's module,
    or what a device pointer leads to.
    """
    from ..language.memory_ops import is_tile_index_load
    from .host_function import HostFunction
    from .loop_dependency_checker import _storage_id
    from .loop_dependency_checker import graph_accesses
    from .loop_dependency_checker import reaches_past_arguments
    from .loop_dependency_checker import written_storage_ids

    # The heuristics that plant seeds ask with no environment current.
    with nullcontext() if env.has_current() else env:
        tensors = {
            tensor: _storage_id(tensor)
            for tensor in HostFunction.current().tensor_to_origin
        }
        reached = {
            access.storage
            for root_id in ir.root_ids
            for access in graph_accesses(ir.graphs, root_id).accesses
            if not is_tile_index_load(access.node)
        }
        if reaches_past_arguments(ir) or not reached <= set(tensors.values()):
            return False
        written = written_storage_ids(ir)
    return all(
        apart(left, right)
        for left, right in itertools.combinations(tensors, 2)
        if {tensors[left], tensors[right]} & written
    )


_TensorKey = TypeVar("_TensorKey", bound=Hashable)


def tensor_pairs_with_proven_disjoint_storage(
    env: CompileEnvironment,
    tensors: Mapping[_TensorKey, torch.Tensor],
    *,
    allow_unbound: bool = False,
    views_of: DeviceIR | None = None,
) -> set[frozenset[_TensorKey]]:
    """Use one storage/origin rule at bind and during device code generation.

    Positively identified factory storage is disjoint from inputs and other
    fresh allocations. Host joins require every possible origin pair to pass;
    their synthetic fake storage is not an allocation. External pairs need the
    backend's immutable bound proof, or the same registered runtime classifier's
    live facts when discovery explicitly allows them.

    With ``views_of``, the kernel's device code, two arguments also count that
    are views of one storage and share no element of it (``ELEMENTS_APART``),
    where every launch keeps them so (``Backend.launches_keep_views_apart``) and
    no other tensor of the wrapper has the storage of either. The lane loops take
    the tensors of one storage for one (``tile_strategy._rename_groups``), and
    ``x.as_strided(...)`` reaches past ``x``. Nor may the code write a tensor that
    is not proven apart from all others (``_writes_lie_apart``).
    An AOT cache that takes the binding later ends this proof, so what a
    binding decides once must not rest on it. Code generation asks for it, and
    the seeds, which are ranked again then
    (``ConfigSpec.seeds_rest_on_addresses``).
    """
    from .host_function import HostFunction

    host = HostFunction.current()

    def disjoint_inputs(left: torch.Tensor, right: torch.Tensor) -> bool:
        return env.backend.tensors_proven_disjoint(
            env, left, right, allow_unbound=allow_unbound
        )

    def disjoint_storages(left: torch.Tensor, right: torch.Tensor) -> bool:
        return tensors_have_proven_disjoint_storage(
            env,
            left,
            right,
            allow_unbound=allow_unbound,
            runtime_proof=disjoint_inputs,
        )

    @cache
    def held_once() -> set[torch.UntypedStorage]:
        """The storages that one tensor of the wrapper has, if launches keep
        views apart."""
        if not env.backend.launches_keep_views_apart(env):
            return set()
        held = Counter(tensor.untyped_storage() for tensor in host.tensor_to_origin)
        return {storage for storage, tensors in held.items() if tensors == 1}

    def disjoint_views(left: torch.Tensor, right: torch.Tensor) -> bool:
        one, other = env.tensor_input_source(left), env.tensor_input_source(right)
        return (
            one is not None
            and other is not None
            and _storage_fact(env, one, other, allow_unbound) == ELEMENTS_APART
            and {left.untyped_storage(), right.untyped_storage()} <= held_once()
        )

    @cache
    def writes_lie_apart() -> bool:
        assert views_of is not None
        return _writes_lie_apart(
            env,
            views_of,
            lambda left, right: (
                disjoint_storages(left, right) or disjoint_views(left, right)
            ),
        )

    def proven_disjoint_views(left: torch.Tensor, right: torch.Tensor) -> bool:
        if (
            views_of is None
            or not disjoint_views(left, right)
            or not writes_lie_apart()
        ):
            return False
        if allow_unbound:
            # A seed rests on this answer now.
            env.config_spec.seeds_rest_on_addresses = True
        return True

    roots = {}
    for key, tensor in tensors.items():
        origin = host.tensor_to_origin.get(tensor)
        root = origin.root_rw_name() if origin is not None else None
        if root is not None:
            roots[key] = root
    with storage_query(env, allow_unbound=allow_unbound):
        return {
            frozenset((left, right))
            for (left, left_root), (right, right_root) in itertools.combinations(
                roots.items(), 2
            )
            if left_root != right_root
            and (
                disjoint_storages(tensors[left], tensors[right])
                or proven_disjoint_views(tensors[left], tensors[right])
            )
        }
