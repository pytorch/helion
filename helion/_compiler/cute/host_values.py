"""The values of a kernel's host code that the key of its bind holds.

A bound kernel serves every call of its key (``Kernel._specialization_key``),
and its trace is the host code run once, on the values of the bind. A proof
that reads a concrete size or stride of the trace holds for those calls only
where the host code computes what it lays its tensors out by from what the
key holds. ``unheld_host_value`` asks that of the typed host code by a
closed list: the constructs of the list are what the host code of a proven
bind is written in, each held by the fact of the key that the list names
beside it, and any other construct leaves the bind without the proof. What
the caller of the bind's call brings that the trace does not show, a tensor
of a subclass among the arguments and a torch mode, is asked of that call
where the bind is made, and an argument of any other kind is held only
where the trace is shown to have of it what a launch reads
(``key_the_caller``). No key holds the first two of a later call: a bind
that is held asks them again of every call before it launches
(``refuse_unheld_launches``).
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import functools
from functools import partial
import struct
from typing import TYPE_CHECKING
from typing import cast
import weakref

import sympy
import torch
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensor

from ... import exc
from ...language._decorators import is_api_func
from ...language.constexpr import ConstExpr
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..compile_environment import _symint_expr
from ..host_function import HostFunction
from ..output_header import library_import_value
from ..tensor_utils import call_modes_held
from ..tensor_utils import exact_tensor
from ..tensor_utils import launch_modes_held
from ..type_info import CallableType
from ..type_info import LiteralType
from ..type_info import PythonModuleType
from ..type_info import SequenceType
from ..type_info import TensorAttributeType
from ..type_info import TensorType
from ..variable_origin import GlobalOrigin
from ..variable_origin import WrappedOrigin
from .state import cute_env_state
from .tcgen05_constants import TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing import Any

    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ..type_info import TypeInfo
    from ..variable_origin import Origin

# The attributes of a tensor that the trace evaluates: its sizes, its element
# type and its device.
_TENSOR_ATTRIBUTES = frozenset({"device", "dtype", "shape"})
# The functions of torch that allocate a tensor of the element type that the
# call writes (``dtype=``).
_FACTORIES = (torch.empty, torch.zeros)
# The keywords of an allocation.
_ALLOCATION_KEYWORDS = frozenset({"device", "dtype"})
# The kinds of a concrete value that a bind's key holds by the value.
_PLAIN = (bool, int, float, complex, str, torch.dtype, type(None))
# What ``CuteEnvState.unheld_host_value`` says of a bind whose host code is
# of the list and which is not asked about its caller
# (``ir_passes.key_host_values_pass``).
CALLER_NOT_KEYED = "the caller, of whom this bind is not asked"
# What it says, before the argument's name, of a bind one of whose arguments
# the trace is not shown to have as a launch reads it (``key_the_caller``).
ARGUMENT_NOT_AS_CALLED = "an argument that a launch may read otherwise than the trace"
# What a bind is not held by where a parameter of its kernel has a default that
# can change.
DEFAULT_NOT_HELD = "a default of the kernel, which no key holds"
# What a bind is not held by where its kernel is declared with a key function
# (``key=``).
KEY_FUNCTION = "a key function of the kernel, which is code of the caller's"
# What a call of a held bind is refused for (``refuse_unheld_launches``).
MODE_AT_A_LAUNCH = (
    "a call under a torch mode that can run Python of its own inside a torch "
    "call, of a bind whose tensor layouts were proven for calls under none. "
    "Call the kernel outside the mode (a plain `with torch.device(...)` is "
    "none)"
)
SUBCLASS_AT_A_LAUNCH = (
    "a call with an instance of a subclass of torch.Tensor, of a bind whose "
    "tensor layouts were proven for plain tensors. Pass a torch.Tensor "
    "(`x.as_subclass(torch.Tensor)`)"
)
LAYOUT_AT_A_LAUNCH = (
    "a call with a tensor of another element type, sizes or strides than "
    "the key of the bind holds, of a bind whose tensor layouts were proven "
    "for those. Pass tensors of the element type, sizes and strides of the "
    "call that the kernel was first bound for, or bind the kernel anew"
)


def _info(node: ast.AST | None) -> TypeInfo | None:
    return node._type_info if isinstance(node, ExtendedAST) else None


def _root(origin: Origin) -> Origin:
    """The origin that an attribute, an item or a size is taken of."""
    while isinstance(origin, WrappedOrigin):
        origin = origin.value
    return origin


def _leaves(info: TypeInfo | None) -> list[TypeInfo | None]:
    """The types of the values that a value holds: its own, or those of the
    items of a container."""
    if info is None:
        return [None]
    leaves: list[TypeInfo | None] = []
    info.tree_map(leaves.append)
    return leaves


def _exactly(kind: type, kinds: Iterable[type]) -> bool:
    """Whether a class is one of ``kinds`` itself. By identity: the ``==``
    and the hash of a class are its metaclass's to answer, so a membership
    test takes a subclass that says it is the builtin."""
    return any(kind is one for one in kinds)


def _literal(info: TypeInfo | None, kinds: type | tuple[type, ...]) -> bool:
    """Whether a value of the trace is a concrete one of exactly one of
    ``kinds``. Not of a subclass, which can answer an operator, a builtin or
    a test otherwise than the kind does."""
    return type(info) is LiteralType and _exactly(
        type(cast("LiteralType", info).value),
        kinds if isinstance(kinds, tuple) else (kinds,),
    )


def _element_type(info: TypeInfo | None) -> bool:
    return _literal(info, torch.dtype)


def _constant(value: object) -> bool:
    """Whether a value that the trace takes as it is (an ``hl.constexpr``
    among the arguments, which the generated code holds as a literal; a
    string, an element type, a device, None) is of the kinds that the key of
    a bind holds by the value's own equality and that every construct of
    the list reads as Python does: a number, a string, an element type, a
    device or None, of exactly the builtin type, or a tuple of those (one
    level: a tuple that holds a tuple is not one, so nothing here recurses). A
    value of any other class answers ``==``, on which the key rests, by
    what the class defines. (A list or a dict is no ``hl.constexpr``: the
    key takes a value that it can hash.)"""
    kind = type(value)
    if kind is tuple:
        return all(
            type(item) is not tuple and _constant(item)
            for item in cast("tuple[object, ...]", value)
        )
    return _exactly(kind, (*_PLAIN, torch.device))


def _held_constant_key(value: object) -> object:
    """Only encode the exact builtin classes admitted by the binding proof."""
    if not _constant(value):
        return None
    if type(value) is tuple:
        return ("tuple", tuple(_held_constant_key(item) for item in value))
    if type(value) is float:
        return ("float", struct.pack("!d", value))
    if type(value) is complex:
        return ("complex", struct.pack("!dd", value.real, value.imag))
    if type(value) is torch.device:
        return ("device", value.type, value.index)
    if type(value) is torch.dtype:
        return ("dtype", str(value))
    return (type(value).__name__, value)


def _as_called(traced: object, called: object) -> bool:
    """Whether the trace has of a value among the arguments, ``traced``, what
    a launch reads of the caller's, ``called``, shown kind by kind and never
    assumed. The trace is made of copies (``CompileEnvironment.to_fake``): a
    fake tensor for a tensor, a symbol for a number. A launch reads the
    caller's own.

    - A value that the trace takes as it is (an ``hl.constexpr``, a string,
      an element type, a device, None): of the kinds that the key of a bind
      holds by the value's own equality (``_constant``).
    - A tensor: of exactly the class ``torch.Tensor`` or ``Parameter``,
      and the fake of this very tensor, which the call passes under the
      parameter's name; with no attribute of its own, whatever its name (its
      ``__dict__`` is exactly a ``dict`` and empty). A launch looks a method
      up on the instance first, and the key and the trace read marks of an
      instance under names of their own (``_dynamo_static_indices``,
      ``_helion_static_dims``), iterating what they find there.

    The caller separately checks a directly keyed, specialized Python int,
    whose trace has a symbol. Anything else is not shown: a number with no
    such key, a list, a tuple or a
    dict, which the trace makes anew; a function; and a record (a named
    tuple, a dataclass), an instance of any other class, an object that can
    be called. The key, the trace's copy and a launch come by one of those
    through code of its class (``_asdict``, ``__new__``, a descriptor, an
    attribute lookup, ``__del__`` where a copy dies, what torch's pytree runs
    for the class), which runs while the bind is made and inside every
    reading of the key. So the kinds that are held are those that are read
    without code of the caller's.

    The questions themselves run none either. The class of the caller's
    value is taken first (``type``) and compared by identity, and every
    other question follows one of those answers: an attribute is read only
    of an object that is exactly a builtin one, the trace's side included
    (its tensor is exactly a ``FakeTensor`` before it is looked up), and
    what the fake's path leads to is compared with the caller's tensor by
    identity."""
    if traced is called:
        return _constant(called)
    if not exact_tensor(called) or type(traced) is not FakeTensor:
        return False
    env = CompileEnvironment.current()
    source = env.input_sources.get(cast("torch.Tensor", traced))
    own = vars(called)
    return (
        type(source) is LocalSource
        and env.runtime_arg_values_by_name.get(cast("LocalSource", source).local_name)
        is called
        and type(own) is dict
        and len(own) == 0
    )


def _keyed_as_traced(keyed: object, traced: FakeTensor) -> bool:
    """Whether the key under which a bind is stored holds of a tensor
    argument what the trace has of it: its element type, its sizes and its
    strides, as the key of a kernel with static shapes writes them
    (``kernel._concrete_tensor_key``), each a concrete integer of the trace.

    The key of a call is taken before its bind is made, and taking it runs
    code that a caller can supply: it iterates the ``_dynamo_static_indices``
    of every tensor argument. Such code can restride an argument that the
    key has read already and take its own mark off again, and the bind then
    traces the tensor as it has become and is stored under what it was. A
    later call is matched against the stored key, so the trace is compared
    with that key, and a bind whose trace has another tensor than its key
    is not held, whatever else the dispatch asks of a later call.

    Each size and stride of the key is exactly an ``int`` as well: the key
    takes them from the argument, where a ``size`` or ``stride`` that the
    caller put on the instance can return items of a subclass whose ``==``
    answers the comparison itself. The sizes are compared with the sizes
    and the strides with the strides: one comparison of the two in a row
    would take a key of another rank whose items read the same in a row."""
    if type(keyed) is not tuple or len(keyed) != 4:
        return False
    element_type, sizes, strides, _marks = keyed
    traced_sizes = tuple(traced.size())
    traced_strides = tuple(traced.stride())
    return (
        element_type is traced.dtype
        and all(type(extent) is int for extent in (*traced_sizes, *traced_strides))
        and type(sizes) is torch.Size
        and type(strides) is tuple
        and all(type(extent) is int for extent in (*sizes, *strides))
        and tuple(sizes) == traced_sizes
        and strides == traced_strides
    )


def _keyed_plain_int(
    bound: BoundKernel[Any] | None, position: int, name: str, traced: object
) -> int | None:
    """The value keyed by the extra extractor for this very integer formal."""
    if (
        bound is None
        or not bound.env.settings.static_shapes
        or type(traced) is not torch.SymInt
    ):
        return None
    env = bound.env
    symbol = _symint_expr(traced)
    if not isinstance(symbol, sympy.Symbol) or symbol not in env.specialized_vars:
        return None
    # Match BoundKernel._specialize_extra: it uses the first source's
    # extractor for each specialized symbol. A size hint is not a key.
    sources = env.shape_env.var_to_sources.get(symbol)
    if (
        not sources
        or type(source := sources[0]) is not LocalSource
        or source.local_name != name
        or bound._keyed_argument(position) is not int
    ):
        return None
    value = env.shape_env.replace(symbol)
    return int(value) if isinstance(value, sympy.Integer) else None


def _argument_not_as_called() -> str | None:
    """The name of the first argument of the bind of which the trace is not
    shown to have what a launch reads (``_as_called``), or None. The
    arguments of the call are the bind's example inputs: a bind without them
    (over the fake inputs of an outer trace, or a template that a lowering
    compiles in an environment of its own) shows nothing. An argument that
    is an ``hl.constexpr`` is in the trace the caller's value itself, and
    the generated code holds it as a literal (``_constant``). The wrapper is
    exactly ``ConstExpr``: an instance of a subclass can answer ``.value``
    by a property, which would run here and inside every reading of the
    key, and is not held.

    A tensor is held, besides, only where the key under which the bind is
    stored holds the element type, sizes and strides that the trace has of
    it (``_keyed_as_traced``): the bound kernel knows its key
    (``remember_the_bind``), and an environment that no bind of a call made
    has none to compare with. For an exact plain int, the extra specialization
    extractor must key this same formal and value. This conditional proof is
    available only to a masked grouped offset row pair with its own call check."""
    env = CompileEnvironment.current()
    called = env.runtime_arg_values_by_name
    arguments = HostFunction.current().params.arguments
    made_for = cute_env_state(env).bound_kernel
    bound = None if made_for is None else made_for()
    specialized_ints = []
    constants = []
    for position, (name, traced) in enumerate(arguments.items()):
        if name not in called:
            return name
        value = called[name]
        if (
            type(value) is int
            and (keyed := _keyed_plain_int(bound, position, name, traced)) is not None
        ):
            if value != keyed:
                return name
            specialized_ints.append((position, name, keyed))
            continue
        was_wrapped = type(value) is ConstExpr
        if was_wrapped:
            value = cast("ConstExpr", value).value
        if not _as_called(traced, value):
            return name
        if type(traced) is not FakeTensor:
            constants.append(
                (
                    position,
                    _held_constant_key(value),
                    was_wrapped
                    or bound is not None
                    and bound.kernel._annotations[position] is ConstExpr,
                )
            )
        if type(traced) is FakeTensor and not (
            bound is not None
            and env.settings.static_shapes
            and _keyed_as_traced(bound._keyed_argument(position), traced)
        ):
            return name
    cute_env_state(env).keyed_plain_ints = tuple(specialized_ints)
    cute_env_state(env).scalar_worklist_constants = (
        tuple(constants) if specialized_ints else ()
    )
    return next((name for name in called if name not in arguments), None)


def remember_the_bind(bound: BoundKernel[Any]) -> None:
    """Keep, where a bind begins and before its host code is traced
    (``CuteBackend.on_bind``), what the proof asks of the bind later
    (``key_the_caller``): the bound kernel that the environment is made for,
    weakly, and whether the torch modes of its caller run no Python of
    their own inside a torch call and none is a fake tensor mode
    (``tensor_utils.call_modes_held``).

    The modes are read here and nowhere later. The compiler traces and
    lowers the kernel inside a device context of its own
    (``KernelCompiler._compilation_context``). ``with torch.device(...)``,
    as the compiler enters it, leaves the caller's device contexts on
    the stack; a ``DeviceContext`` entered by its Python protocol would
    take every one of them off until it exits, an instance of a subclass
    of ``DeviceContext`` among them, and from inside it the caller's
    stack would show that stock context in their place. The answer does
    not rest on which of the two the compiler uses."""
    state = cute_env_state(bound.env)
    state.bound_kernel = weakref.ref(bound)
    state.caller_modes_held = call_modes_held()


def refuse_unheld_launches(
    bound: BoundKernel[Any], run: Callable[..., object]
) -> Callable[..., object]:
    """Guard the compiled launcher of a bind with a held caller proof.

    ``CuteBackend.guard_launches`` wraps ``run`` if ``unheld_host_value`` is
    None or ``prologue_view_held`` is True. Otherwise it returns the original
    callable. A grouped bind can
    keep the proof even when its search is disabled. When a weight row
    view was its only potential consumer, a declined view releases it.

    No key holds the class of a tensor argument beyond its metadata, nor
    the torch modes of a call, so a later call with an instance of a tensor
    subclass, or under a torch mode, reaches the bind that was made for a
    plain call; and the kernel keeps a bind under more keys than its own (a
    call that leaves out a default that keys the same in every call is
    looked up by a shorter key, read before the bind's own: KNOWN_GAPS.md,
    bind-kept-under-a-shorter-key-that-disagrees-with-its-own). Such a call
    of a held bind is refused here (``exc.BackendUnsupported``) before
    anything of it runs. Every call is asked

    - its torch modes (``tensor_utils.launch_modes_held``);
    - of every tensor argument of the trace, its class
      (``tensor_utils.exact_tensor``), then its element type, sizes and
      strides, which are to be the ones that the bind's own key holds and
      that ``_keyed_as_traced`` compared with the trace. A held bind takes
      no container and no tensor default, so its tensors are arguments
      themselves, all of them passed. An attribute of a tensor's own is
      not asked of a later call (``nn.Buffer`` and Dynamo's marks leave
      some on plain tensors), which leaves one case out: a method that
      the caller has assigned to the instance (``key_the_caller``).

    So whichever key a call came by, a held bind launches only tensors of
    the class and layout that its proof is of. The questions ask builtin
    objects alone (the class first, then a plain tensor's own metadata)
    and read nothing of the generated code, which is the same with and
    without them. A replay of a CUDA graph runs no host code and asks
    nothing: the call that was captured was asked."""
    check = _call_check(bound)
    if check is None:
        return run

    def launch(*args: object) -> object:
        check(args)
        return run(*args)

    return launch


def refuse_an_unheld_search(bound: BoundKernel[Any], args: Sequence[object]) -> None:
    """Ask the arguments of a search what a held bind asks of every call
    (``refuse_unheld_launches``), before the search launches them
    (``CuteBackend.autotune``): the search times the compiled callables
    themselves, on the arguments of the call that it runs for, which can be
    a later call than the one that the bind was made for. Each case of a
    search over several bindings is asked of its own bind."""
    from ...autotuner.benchmark_provider import _MultiShapeAutotuneArgs

    cases = (
        args.cases
        if isinstance(args, _MultiShapeAutotuneArgs)
        else ((bound, tuple(args)),)
    )
    for made_for, call in cases:
        check = _call_check(made_for)
        if check is not None:
            check(call)


_STATIC_AOT_ENV: contextvars.ContextVar[CompileEnvironment | None] = (
    contextvars.ContextVar("helion_cute_checked_static_aot_environment", default=None)
)
_STATIC_AOT_GUARD = "_helion_check_static_worklist_call"
STATIC_AOT_GUARD_IMPORT = (
    "from helion._compiler.cute.host_values import validate_static_worklist_call as "
    + _STATIC_AOT_GUARD
)


def has_static_worklist_call_guard(env: CompileEnvironment) -> bool:
    return _STATIC_AOT_ENV.get() is env


@functools.lru_cache(128)
def _aot_device_capability(device: torch.device) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def validate_static_worklist_call(
    name: str,
    args: tuple[object, ...],
    expected: tuple[tuple[str, tuple[int, ...], tuple[int, ...], str], ...],
    capability: tuple[int, int],
) -> None:
    """Validate a guarded single-device AOT call before any host operation."""
    if not launch_modes_held():
        raise exc.BackendUnsupported("cute", f"{name}: {MODE_AT_A_LAUNCH}")
    if any(not isinstance(arg, torch.Tensor) or not exact_tensor(arg) for arg in args):
        raise exc.BackendUnsupported("cute", f"{name}: {SUBCLASS_AT_A_LAUNCH}")
    device = None
    for position, (arg, (dtype, shape, strides, kind)) in enumerate(
        zip(args, expected, strict=True)
    ):
        tensor = cast("torch.Tensor", arg)
        # Even an exact Tensor can shadow methods the generated host uses.
        # Unrelated user attributes leave the program and its proof alone.
        own = vars(tensor)
        if type(own) is not dict or any(
            type(key) is not str
            or any(key in base.__dict__ for base in type(tensor).__mro__)
            for key in own
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"{name}: a tensor overrides a method of its class (argument {position})",
            )
        if (
            str(tensor.dtype) != dtype
            or tuple(tensor.shape) != shape
            or torch.Tensor.stride(tensor) != strides
            or tensor.device.type != kind
        ):
            raise exc.BackendUnsupported(
                "cute", f"{name}: {LAYOUT_AT_A_LAUNCH} (argument {position})"
            )
        if device is None:
            device = tensor.device
        elif tensor.device != device:
            raise exc.BackendUnsupported(
                "cute", f"{name}: exported tensor devices differ"
            )
    if (
        device is not None
        and device.type == "cuda"
        and _aot_device_capability(device) != capability
    ):
        raise exc.BackendUnsupported(
            "cute", f"{name}: exported device capability differs"
        )


def render_checked_static_worklist(
    bound: BoundKernel[Any],
    config: Config,
    render: Callable[[Config], ast.Module],
) -> ast.Module | None:
    """Recover a refused worklist config only where its host entry can enforce
    every call assumption of the static tensor bind. The first render of every
    config retains the cache's ordinary, unguarded export contract.
    """
    env = bound.env
    target = env.config_spec.target_device_capability
    stages = config.get("tcgen05_ab_stages")
    held_option = (
        (
            config.get("tcgen05_grouped_worklist_orientation") in (None, "nm")
            and isinstance(stages, int)
            and stages > TCGEN05_GROUPED_WORKLIST_NM_BESIDE_MAX_AB_STAGES
        )
        or config.get("tcgen05_grouped_balanced_workers") == "retire_idle"
        or config.get("tcgen05_grouped_full_allocation_a") is True
    )
    if (
        not held_option
        or config.get("tcgen05_grouped_mode") != "worklist_nm"
        or cute_env_state(env).unheld_host_value is not None
        or target is None
        or not bound.fake_args
        or any(type(arg) is not FakeTensor for arg in bound.fake_args)
    ):
        return None
    names = tuple(bound.kernel.signature.parameters)
    if len(names) != len(bound.fake_args) or _STATIC_AOT_GUARD in names:
        return None
    metadata = []
    devices = {cast("torch.Tensor", arg).device for arg in bound.fake_args}
    if len(devices) != 1:
        return None
    for position, arg in enumerate(bound.fake_args):
        tensor = cast("torch.Tensor", arg)
        if not _keyed_as_traced(
            bound._keyed_argument(position), cast("FakeTensor", arg)
        ):
            return None
        metadata.append(
            (
                str(tensor.dtype),
                tuple(tensor.shape),
                tensor.stride(),
                tensor.device.type,
            )
        )
    token = _STATIC_AOT_ENV.set(env)
    try:
        # A legacy cache's exact dispatcher does not key storage overlap.
        # Its measure_fn compiles the same live alias checks as its export.
        with (
            env.without_storage_facts()
            if bound.config_spec.unversioned_aot_code
            else contextlib.nullcontext()
        ):
            module = render(config)
    except (exc.BackendUnsupported, exc.InvalidConfig):
        return None
    finally:
        _STATIC_AOT_ENV.reset(token)
    host = next(
        (
            stmt
            for stmt in module.body
            if isinstance(stmt, ast.FunctionDef) and stmt.name == bound.kernel.name
        ),
        None,
    )
    if host is None:
        return None
    # Adding a global must not shadow a source parameter, a local function,
    # or an import, including a binding that the original code never read.
    if any(
        getattr(node, field, None) == _STATIC_AOT_GUARD
        for node in ast.walk(module)
        for field in ("id", "arg", "name", "asname")
    ):
        return None
    host_args = {
        arg.arg
        for arg in (*host.args.posonlyargs, *host.args.args, *host.args.kwonlyargs)
    }
    if not all(name in host_args for name in names):
        return None
    # Names come from the original signature. The check precedes host
    # allocations, side effects and the launcher's fast-relaunch cache.
    arguments = ", ".join(names)
    guard = ast.parse(
        f"{_STATIC_AOT_GUARD}({bound.kernel.name!r}, ({arguments},), "
        f"{tuple(metadata)!r}, {target!r})"
    ).body
    host.body[:0] = guard
    # Future imports must remain first.
    first = next(
        i
        for i, stmt in enumerate(module.body)
        if not (isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__")
    )
    module.body[first:first] = ast.parse(STATIC_AOT_GUARD_IMPORT).body
    return ast.fix_missing_locations(module)


def _call_check(
    bound: BoundKernel[Any],
) -> Callable[[tuple[object, ...]], None] | None:
    """What a held bind asks of the arguments of a call
    (``refuse_unheld_launches``), raising where the call is not what the
    proof is of; None for a bind that is not held."""
    state = cute_env_state(bound.env)
    if state.unheld_host_value is not None and not state.prologue_view_held:
        return None
    return partial(
        check_held_grouped_call, bound.kernel.name, _held_tensor_layouts(bound), ()
    )


def _held_tensor_layouts(
    bound: BoundKernel[Any],
) -> tuple[tuple[int, torch.dtype, tuple[int, ...], tuple[int, ...]], ...]:
    tensors = []
    for position, traced in enumerate(bound.fake_args):
        if type(traced) is FakeTensor:
            dtype, sizes, strides, _marks = cast(
                "tuple[Any, ...]", bound._keyed_argument(position)
            )
            tensors.append((position, dtype, sizes, strides))
    return tuple(tensors)


def _refused_grouped_call(
    name: str, what: str, position: int
) -> exc.BackendUnsupported:
    return exc.BackendUnsupported("cute", f"{name}: {what} (argument {position})")


def check_held_grouped_call(
    name: str,
    tensors: tuple[tuple[int, torch.dtype, tuple[int, ...], tuple[int, ...]], ...],
    integers: tuple[tuple[int, int], ...],
    args: tuple[object, ...],
    constants: tuple[tuple[int, object, bool], ...] = (),
) -> None:
    """Validate the exact inputs for which the grouped layout was proven."""
    if not launch_modes_held():
        raise exc.BackendUnsupported("cute", f"{name}: {MODE_AT_A_LAUNCH}")
    for position, expected in integers:
        actual = args[position]
        if type(actual) is not int or actual != expected:
            raise _refused_grouped_call(
                name,
                "specialized integer differs from the value held by the bind",
                position,
            )
    for position, expected_constant, allows_wrapper in constants:
        actual = args[position]
        if allows_wrapper and type(actual) is ConstExpr:
            actual = actual.value
        if _held_constant_key(actual) != expected_constant:
            raise _refused_grouped_call(
                name, "constant differs from the value held by the bind", position
            )
    for position, element_type, sizes, strides in tensors:
        arg = args[position]
        if not (isinstance(arg, torch.Tensor) and exact_tensor(arg)):
            raise _refused_grouped_call(name, SUBCLASS_AT_A_LAUNCH, position)
        if integers:
            own = vars(arg)
            if type(own) is not dict or any(
                callable(attribute) for attribute in own.values()
            ):
                raise _refused_grouped_call(
                    name,
                    "tensor has a callable instance attribute or custom attribute dictionary",
                    position,
                )
        if (
            arg.dtype is not element_type
            or arg.shape != sizes
            or arg.stride() != strides
        ):
            raise _refused_grouped_call(name, LAYOUT_AT_A_LAUNCH, position)


def specialized_grouped_call_guard(
    env: CompileEnvironment, config: Mapping[str, object]
) -> ast.stmt | None:
    """Guard a scalar-dependent search result before any generated host operation."""
    from .tcgen05_config.knobs import GROUPED_SPECIALIZED_INT

    if config.get(GROUPED_SPECIALIZED_INT) is not True:
        return None
    facts = cute_env_state(env)
    owner = facts.bound_kernel
    bound = None if owner is None else owner()
    if (
        bound is None
        or not facts.scalar_worklist_eligible
        or not env.per_call_facts_enforced
    ):
        raise exc.InvalidConfig(
            "a scalar-keyed CuTe worklist requires a checked bound kernel"
        )
    integers = tuple((i, value) for i, _name, value in facts.keyed_plain_ints)
    return statement_from_string(
        "_cute_check_held_grouped_call({name}, {tensors}, {integers}, {args}, {constants})",
        name=ast.Constant(value=bound.kernel.name),
        tensors=ast.parse(repr(_held_tensor_layouts(bound)), mode="eval").body,
        integers=ast.parse(repr(integers), mode="eval").body,
        args=ast.Tuple(
            elts=[
                ast.Name(id=n, ctx=ast.Load())
                for n in bound.kernel.signature.parameters
            ],
            ctx=ast.Load(),
        ),
        constants=ast.parse(repr(facts.scalar_worklist_constants), mode="eval").body,
    )


def _key_not_held() -> str | None:
    """What the key under which the bind is stored does not hold of the
    calls that get the bind, or None.

    A kernel may be declared with a key function of its own (``key=``),
    which is code of the caller's and part of every key: it runs where the
    key of a call is taken, before the bind is made, with the arguments in
    its hands. No bind of such a kernel is held.

    A call that leaves out a default that keys the same in every call
    (``kernel._default_key_is_fixed``) is keyed by the arguments that it
    passes: ``Kernel._bind`` makes the bind of the call with the defaults
    applied and stores it under the shorter key as well. So the shorter
    key holds nothing of such a default, and every call that leaves it out
    gets that bind, whichever call made the bind (a function among them,
    while it has the code object that the bind was traced over:
    ``Kernel._default_codes``). (A call that leaves another default out,
    as a list that grows in place, is keyed as the call that passes it.)
    A default is held where it can become nothing else: a value of the
    kinds that the trace takes as they are (``_constant``); a kernel with
    any other default has no held bind. The
    shorter key is read before the arguments are completed and the bind's
    own key after, and only the bind's own key is compared with the trace
    (``_keyed_as_traced``): where code of the caller's changes an argument
    between the two readings, the bind is kept under a shorter key that
    disagrees with its own (KNOWN_GAPS.md,
    bind-kept-under-a-shorter-key-that-disagrees-with-its-own), and a held
    bind refuses a call whose tensors are not as its own key has them
    (``refuse_unheld_launches``).

    An environment that no bind of a call made shows nothing."""
    made_for = cute_env_state(CompileEnvironment.current()).bound_kernel
    bound = None if made_for is None else made_for()
    if bound is None:
        return CALLER_NOT_KEYED
    kernel = bound.kernel
    if kernel._key_fn is not None:
        return KEY_FUNCTION
    for name, parameter in kernel.signature.parameters.items():
        if parameter.default is not parameter.empty and not _constant(
            parameter.default
        ):
            return f"{DEFAULT_NOT_HELD}: {name}"
    return None


def _ordered(info: TypeInfo | None) -> bool:
    """Whether the items of a value have places that a bind's key holds: a
    sequence. Not a tensor, whose items are its elements."""
    return type(info) is SequenceType


def _passed(argument: ast.AST) -> ast.AST:
    """The value that a call passes as an argument."""
    return (
        argument.value if isinstance(argument, (ast.Starred, ast.keyword)) else argument
    )


class _HostCode:
    """One reading of a bind's host code against the list of
    ``unheld_host_value``. A method returns None for code that is written
    in the list's constructs, and else the source of the first construct that
    is not."""

    def __init__(
        self,
        *,
        allowed_prologue_view_tensors: frozenset[torch.Tensor] = frozenset(),
    ) -> None:
        self.env = CompileEnvironment.current()
        self.imports = self.env.backend.library_imports
        self.parameters = HostFunction.current().params.arguments
        self.allowed_prologue_view_tensors = allowed_prologue_view_tensors

    @staticmethod
    def refuse(node: ast.AST) -> str:
        return " ".join(ast.unparse(node).split())

    def first(self, nodes: Iterable[ast.AST]) -> str | None:
        for node in nodes:
            reason = self.value(node)
            if reason is not None:
                return reason
        return None

    # --- statements: row 10 ---------------------------------------------

    def statements(self, nodes: Iterable[ast.stmt]) -> str | None:
        for node in nodes:
            reason = self.statement(node)
            if reason is not None:
                return reason
        return None

    def statement(self, node: ast.stmt) -> str | None:
        if isinstance(node, ast.Expr):
            return self.value(node.value)
        if isinstance(node, ast.Assert):
            return self.assertion(node)
        if isinstance(node, ast.Assign):
            if not all(self.target(target) for target in node.targets):
                return self.refuse(node)
            reason = self.value(node.value)
            if reason is None and not (
                all(isinstance(target, ast.Name) for target in node.targets)
                or _ordered(_info(node.value))
            ):
                # Names take the items of a sequence by their places.
                reason = self.refuse(node)
            return reason
        if isinstance(node, ast.Return):
            return None if node.value is None else self.value(node.value)
        if (
            isinstance(node, ast.For)
            and isinstance(node, ExtendedAST)
            and node._loop_type in (LoopType.GRID, LoopType.DEVICE)
        ):
            # What a device loop iterates over is the host's. The values of
            # its body lay out no tensor of the host.
            return self.value(node.iter)
        return self.refuse(node)

    def assertion(self, node: ast.Assert) -> str | None:
        """Row 12: an ``assert`` that compares concrete integers of the
        list, with no message or one that is a literal of the source. Such
        a test binds nothing and runs no code but the comparison of two
        ``int``; a message that is computed would run where the test
        fails."""
        test = node.test
        if not isinstance(test, ast.Compare):
            return self.refuse(node)
        operands = [test.left, *test.comparators]
        reason = self.first(operands)
        if reason is not None:
            return reason
        held = (
            all(
                isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                for op in test.ops
            )
            and all(_literal(_info(operand), int) for operand in operands)
            and (node.msg is None or isinstance(node.msg, ast.Constant))
        )
        return None if held else self.refuse(node)

    def target(self, node: ast.expr) -> bool:
        """A name, or the names that the items of a sequence are assigned
        to, none of them a parameter of the kernel: a parameter is the
        caller's value wherever the host code names it."""
        names = node.elts if isinstance(node, (ast.Tuple, ast.List)) else [node]
        return all(
            isinstance(name, ast.Name) and name.id not in self.parameters
            for name in names
        )

    # --- values -----------------------------------------------------------

    def value(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant):
            # Row 1.
            return None
        if isinstance(node, ast.keyword):
            return self.value(node.value)
        info = _info(node)
        if info is None:
            # What the trace did not evaluate.
            return self.refuse(node)
        if isinstance(node, ast.Name):
            return self.name(node, info)
        if isinstance(node, ast.Attribute):
            return self.attribute(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.BinOp):
            return self.operator(node)
        if isinstance(node, (ast.Tuple, ast.List)):
            # Row 7.
            return self.first(node.elts)
        return self.refuse(node)

    def name(self, node: ast.Name, info: TypeInfo) -> str | None:
        """Rows 2 and 5, and the names that the host code assigns."""
        if isinstance(info, (CallableType, PythonModuleType)):
            # A function and a module are no values: a function is named
            # where it is called, a library where a function is taken of it.
            return self.refuse(node)
        root = _root(info.origin)
        if isinstance(root, GlobalOrigin) and (
            root is info.origin or root.name not in self.imports
        ):
            # A name of the module's scope: the generated code reads it from
            # the module again at each launch, and no key holds it. (What is
            # left is a value taken of a library, which ``call`` and
            # ``attribute`` asked where the host code took it.)
            return self.refuse(node)
        return None

    def library(self, node: ast.expr) -> bool:
        """Whether ``node`` names a library as the generated code does, or a
        module of one: the trace knows the module by a name under which the
        generated code imports that very module (``library_imports``), so a
        launch takes the name of the library and not of the kernel's
        module."""
        info = _info(node)
        if not isinstance(info, PythonModuleType):
            return False
        if isinstance(node, ast.Attribute):
            return self.library(node.value)
        origin = info.origin
        return (
            isinstance(node, ast.Name)
            and type(origin) is GlobalOrigin
            and origin.name in self.imports
            and info.value is library_import_value(origin.name, self.imports)
        )

    def attribute(self, node: ast.Attribute) -> str | None:
        """Rows 3, 4 and 11: of a tensor, its sizes, its element type and
        its device; of a library, an element type. No attribute of anything
        else."""
        if self.library(node.value):
            # Row 11. A function of a library is named where it is called.
            return None if _element_type(_info(node)) else self.refuse(node)
        reason = self.value(node.value)
        if reason is not None:
            return reason
        held = (
            isinstance(_info(node.value), TensorType)
            and node.attr in _TENSOR_ATTRIBUTES
        )
        return None if held else self.refuse(node)

    def operator(self, node: ast.BinOp) -> str | None:
        """Row 6: ``+``, ``-``, ``*`` and ``//`` of two concrete integers of
        the list."""
        reason = self.value(node.left) or self.value(node.right)
        if reason is not None:
            return reason
        held = (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv))
            and _literal(_info(node.left), int)
            and _literal(_info(node.right), int)
        )
        return None if held else self.refuse(node)

    def call(self, node: ast.Call) -> str | None:
        callee = _info(node.func)
        arguments = [*node.args, *node.keywords]
        if isinstance(callee, TensorAttributeType):
            if not isinstance(node.func, ast.Attribute):
                # A method under a name (``size = t.size``), which the
                # assignment refused.
                return self.refuse(node)
            return self.method(node, node.func, callee)
        if not (
            isinstance(callee, CallableType)
            and isinstance(node.func, ast.Attribute)
            and self.library(node.func.value)
        ):
            # A function that is not called through a library: one of the
            # module's scope, of the host code or among the arguments, a
            # builtin, a method of anything but a tensor, and a callable
            # that the host code comes by through another expression.
            return self.refuse(node)
        function = callee.value
        reason = self.first(arguments)
        if reason is not None:
            return reason
        if is_api_func(function):
            # Row 8: a function of the language answers for what it
            # returns.
            return None
        if any(function is listed for listed in _FACTORIES):
            # Row 9.
            return None if self.allocation(node) else self.refuse(node)
        if function is torch.promote_types:
            # Row 13, by position. Its arguments are of the list, and torch
            # takes element types alone: any other value raises while the
            # kernel is traced.
            return self.refuse(node) if node.keywords else None
        return self.refuse(node)

    @staticmethod
    def allocation(node: ast.Call) -> bool:
        """Row 9: whether a call of a factory allocates a tensor of concrete
        sizes and of an element type that it writes, with no keyword but
        that and the device."""
        types_written = [
            keyword.value for keyword in node.keywords if keyword.arg == "dtype"
        ]
        return (
            all(keyword.arg in _ALLOCATION_KEYWORDS for keyword in node.keywords)
            and len(types_written) == 1
            and _element_type(_info(types_written[0]))
            and all(
                _literal(leaf, int)
                for size in node.args
                for leaf in _leaves(_info(size))
            )
        )

    def method(
        self, node: ast.Call, func: ast.Attribute, callee: TensorAttributeType
    ) -> str | None:
        """Row 3: the sizes of a tensor, all of them or the one at a
        concrete place, counted from the first: a place below zero is
        refused by its value, however the host code comes by it
        (``t.size(0 - 1)``, an ``hl.constexpr`` of -1)."""
        arguments = [*node.args, *node.keywords]
        reason = self.value(func.value) or self.first(arguments)
        if reason is not None:
            return reason
        held = callee.attr() == "size" and all(
            _literal(place := _info(_passed(argument)), int)
            and cast("int", cast("LiteralType", place).value) >= 0
            for argument in arguments
        )
        if not held and self.allowed_prologue_view_tensors:
            result_info = _info(node)
            held = (
                callee.attr() == "view"
                and not node.keywords
                and bool(node.args)
                and isinstance(func.value, ast.Name)
                and func.value.id in self.parameters
                and isinstance(result_info, TensorType)
                and result_info.fake_value in self.allowed_prologue_view_tensors
                and all(
                    _literal(dim := _info(argument), int)
                    and cast("int", cast("LiteralType", dim).value) > 0
                    for argument in node.args
                )
            )
        return None if held else self.refuse(node)


def unheld_host_value() -> str | None:
    """The source of the first construct of the kernel's host code that is
    not on the list below, or None where the host code is written in the
    list's constructs alone. The host code is every statement outside the
    device loops and what a device loop iterates over.

    A bound kernel serves every call of its key, and its trace is the host
    code run once: a concrete size or stride there is that of every launch
    only where the host code computes it from what the key holds. The list
    says what such host code is written in, and beside each construct the
    fact of the key (``helion/runtime/kernel.py``) that holds what it gives:

    === ========================================== ========================
    row construct                                  held by
    === ========================================== ========================
    1   a literal of the source                    the kernel's function: a
                                                   bind is of one kernel
    2   a tensor among the arguments, under the    its element type, sizes
        parameter's name, which the host code      and strides, under static
        assigns nowhere                            shapes
                                                   (``_concrete_tensor_key``),
                                                   and that it is no
                                                   instance of a subclass
                                                   (``key_the_caller``)
    3   the sizes of a tensor: ``t.shape``,        row 2; of a tensor that
        ``t.size()``, ``t.size(0)``                the host code made, the
                                                   row that made it
    4   ``t.dtype`` and ``t.device``, passed on    row 2 and the device's
        to an allocation or to row 13              type and capability
                                                   (``_device_specialization_key``)
    5   an ``hl.constexpr``, a string, an element  the argument's value,
        type, a device or a None among the         of exactly the builtin
        arguments                                  type (an ``hl.constexpr``
                                                   may be a tuple of such
                                                   values)
    6   ``+``, ``-``, ``*`` and ``//`` of two      its operands
        concrete integers of the list
    7   a tuple or a list of values of the list    their items, by their
                                                   places
    8   a function of the language called through  its arguments, which are
        the library (``hl.register_block_size``,   of the list; the language
        ``hl.tile``, ``hl.barrier``)               answers for the function
    9   an allocation: ``torch.empty`` and         sizes of the list, which
        ``torch.zeros`` of concrete sizes with     are concrete integers;
        ``dtype=`` written                         the element type is
                                                   written; that no torch
                                                   mode of the caller's
                                                   answers the call
                                                   (``key_the_caller``)
    10  the statements: an assignment to a name,   their values, which are
        or of the items of a sequence to as many   of the list
        names, none a parameter of the kernel; a
        ``return``; an expression; and what a
        device loop iterates over
    11  an element type of a library               the library, which a
        (``torch.float32``)                        launch names as the trace
                                                   does
    12  an ``assert`` that compares concrete       its operands, which are
        integers of the list (``==``, ``!=``,      of the list; it binds
        ``<``, ``<=``, ``>``, ``>=``), with no     nothing and changes no
        message or a literal one                   value
    13  ``torch.promote_types`` of two element     its arguments, which are
        types of the list, by position             of the list; that no
                                                   torch mode of the
                                                   caller's answers the
                                                   call (``key_the_caller``)
    === ========================================== ========================

    A callable of rows 8, 9 and 13 and an element type of row 11 are taken
    of a module that the trace knows by a name under which the generated code
    imports that very module (``torch``, ``helion``, ``hl``: a launch takes
    the name of the library, not of the kernel's module). The trace knows
    the language as ``hl`` whatever the kernel's module calls it
    (``_language = hl``), so a function of the language is of the list under
    any such name; any other library under another name (``th = torch``) is
    a name of the module's scope. Nothing else is taken of a library: a
    function of one is named where it is called, and a number
    (``torch.pi``) or a module of one (``torch.nn``) not at all.

    An argument is held where the trace is shown to have of it what a launch
    reads, kind by kind, and not where nothing says otherwise
    (``_as_called``). A value of the trace is a concrete one of exactly a
    builtin type (``_literal``): a subclass of ``int`` answers an operator
    by what it defines.

    The trace is the host code run once over plain fake tensors, under no
    torch mode of the caller's. What a caller can bring that the trace does
    not show, an instance of a subclass among the tensors and a torch mode
    that runs Python of its own inside a torch call, is no construct of the
    host code: each is asked of the call that the bind is made for
    (``key_the_caller``), where it is also asked that the trace has of
    every other argument what the caller made. No key holds either of a
    later call.

    The list holds no symbol at its value. A block size is a symbol of the
    trace: it is of the list as the name that a registration of the language
    is assigned to and as an argument of a function of the language, and
    nowhere else (not as an operand of row 6, a size of an allocation or
    the place of a size). A number among the arguments that is no
    ``hl.constexpr`` is a symbol too. A masked offset CTA pair alone can
    use an exact int whose formal the extra specialization key checks
    (``_keyed_plain_int``); the ordinary bind remains unheld.

    An ``assert`` of row 12 leaves every value as it is: the trace reads
    its test and goes on whatever the test says, and a launch of the key
    compares the same integers, so it stops there or runs on the values
    that the key holds. Any other test may run code of the caller's (a
    comparison of objects, a call) or bind a name, and is not of the list.

    Whatever else the host code is written in is not held, whether a key
    could hold it or not: a conditional, a comparison outside an ``assert``,
    any other operator, a subscript, a dict, a starred value, any other
    ``assert``, a ``pass``; the size of a tensor at a place below zero,
    which is refused by the place's value; a tensor that an operator or
    another function of torch computes, a view, a copy, any other
    allocation and an allocation without an element type; any other
    function of torch (``torch.result_type``, which is asked of tensors)
    and ``torch.promote_types`` by keyword; a builtin, a function of
    ``math``, a method of anything but ``size`` of a tensor, a fragment of
    the autotuner and a call of any other function of the module, of the
    host code or among the arguments. Among it, what a bind's key does not
    hold:

    - A name of the module's scope, whatever it is bound to: a number, a
      container, a tensor, a function, an element type, a library other than
      the language under another name. The generated code reads it from the
      module again at each launch (``_source_module.x``), where a later
      binding of the name is another value under the same key.
    - A tensor that an operator or another function of torch computes
      (``p @ p``, ``x * 2``, ``x.float()``, ``x.to(...)``). A launch can
      compute one in another element type than the trace: the generated host
      code runs under the caller's autocast and the trace without one
      (``p @ p``), and an integer tensor times a float has the process's
      default element type.
    - An allocation without an element type (``torch.zeros(n)``): the
      process's default.
    - Of a tensor, what is not its sizes or its element type: an element
      (``t[0]``, ``.item()``), the offset of its storage, the index of its
      device (so not whether two devices are one), whether it requires a
      gradient, whether two tensors are one.

    The values of a device loop's body lay out no tensor and are not asked:
    the host code reads no variable that a device loop defines, and a device
    loop assigns to no variable of the host
    (``CannotReadDeviceVariableOnHost``,
    ``CannotModifyHostVariableOnDevice``). A tensor of the module's scope
    that a device loop reads is asked of the tensors
    (``cute_mma._proven_span``)."""
    return _HostCode().statements(HostFunction.current().body)


def _sourced_tensors_are_exact() -> bool:
    """Whether every tensor that the trace took in with a source is a plain
    ``torch.Tensor`` or ``nn.Parameter``, as its example input shows
    (``tensor_utils.exact_tensor``). A tensor without a source or without an example
    shows nothing."""
    env = CompileEnvironment.current()
    for tensor in env.input_sources:
        source = env.tensor_input_source(tensor)
        example = None if source is None else env.live_example_input(source)
        if example is None or not exact_tensor(example):
            return False
    return True


def key_the_caller() -> str | None:
    """Ask the caller of this bind what the bind's key does not say: what
    it brings that the proof may not rest on, or None. The trace is the
    host code run once over plain fake tensors and
    over copies of the other arguments, under no torch mode of the caller's;
    the caller of the call that the bind is made for is asked here what the
    trace does not show of it. No key of the bind changes by the answer.

    - An instance of a subclass among the tensor arguments has the element
      type, sizes and strides of a plain tensor, which is what the key holds
      of a tensor, and runs the subclass's own methods at a launch (its
      ``__torch_function__`` answers ``torch.empty``). This bind is held
      where its own arguments are plain, as its example inputs show
      (``_as_called``, which says which argument is not: a bind without the
      examples, over the fake inputs of an outer trace, is not held), and
      where every other tensor that the trace took in with a source has
      such an example (``_sourced_tensors_are_exact``, asked once the
      arguments are held: its walk to an example then reads exact objects
      alone).
    - A torch mode that runs Python of its own inside a torch call can
      answer a call of the host code otherwise than the trace did (a view
      of another tensor for ``torch.empty``). This bind is held where it is
      made under no such mode and under no fake tensor mode
      (``tensor_utils.call_modes_held``: the hook of a ``FakeTensorMode``
      hands a call to a method that a caller can replace on the instance,
      so no fake mode of the caller's is trusted for this, a stock one
      neither), as its caller's modes stood where the bind began
      (``remember_the_bind``: read there, so that no context the compiler
      enters afterwards can hide one of the caller's).
    - An argument of any other kind is held where the trace takes it as it
      is (``_as_called``): an ``hl.constexpr``, a string, an element type, a
      device or None of exactly the builtin type. A separately keyed plain
      int (``_keyed_plain_int``) is eligible only for a guarded grouped offset
      row pair. Other symbolic numbers remain unheld, as do containers,
      functions, records and other instances.

    A kernel of which no call is held, whatever the call brings
    (``_key_not_held``: a key function of its own, a default that can
    change), is asked first.

    A later call comes to the bind by the key, and the key of a bind is
    that of every other bind: it does not hold the class of a tensor
    argument beyond what its metadata shows, nor the torch modes of a call
    of a kernel without a host ``torch.ops`` call. So a later call with an
    instance of a tensor subclass of the same metadata, or under a torch
    mode, reaches the bind that was made for a plain call. A bind that is
    held asks every call the questions of this function again before it
    launches, and refuses a call that is not a plain one
    (``refuse_unheld_launches``): the proof is of every call that the bind
    launches. What is not modelled is a method that the caller has assigned
    to the instance of a plain tensor (``x.new_empty = ...``): the
    generated host code looks the method up on the instance. The call that
    a bind is made for is not held with a tensor that holds any attribute
    of its own; a later call is not asked that, since plain tensors of
    torch's own carry attributes (an ``nn.Buffer``, a tensor that Dynamo
    marked), and for such a method, as for one patched on ``torch.Tensor``
    itself, the caller answers (KNOWN_GAPS.md,
    cute-held-bind-launches-a-tensor-with-a-method-of-its-own). The key
    asks the caller's objects by their
    own ``==`` and hash (the class of an argument, by which its part of the
    key is chosen; the key of a dict): an object that is built to answer
    that otherwise than a launch reads it gets the bind of what it
    imitates, here as for every other specialization that a key holds.

    The key of a call is taken before its bind is made, and both run code
    that a caller can supply. On its way to the trace the bind runs code of
    the classes of what it is given (it makes a record anew and drops the
    copy, it asks an argument for an attribute, it tests what an argument
    is an instance of), and the key iterates a mark of a tensor's own
    (``_dynamo_static_indices``). Code that changes another argument there
    would leave a bind that is stored under the key of the arguments as
    they were and holds the trace of what they became. Of the kinds that
    are held a tensor alone can bring such code, and a tensor is held only
    where the bind's own key holds the element type, sizes and strides that
    the trace has of it (``_keyed_as_traced``); a kernel with a key
    function of its own, which is such code, has no held bind
    (``_key_not_held``, which asks the defaults of the kernel too). The
    kernel keeps a bind under a shorter key as well, which is read before
    the bind's own and is not compared with it, so a call can come to a
    bind by a key that holds other sizes or strides than the bind's own; a
    held bind compares the element type, sizes and strides of every tensor
    of a call with its own key before it launches
    (``refuse_unheld_launches``). What is not modelled is code of the
    caller's that changes an argument after that comparison and before the
    launch reads it: nothing of the bind sees that."""
    env = CompileEnvironment.current()
    reason = _key_not_held()
    if reason is not None:
        return reason
    # The arguments, kind by kind and by identity: where they are held,
    # every question after this one reads objects that are exactly builtin
    # ones.
    name = _argument_not_as_called()
    if name is not None:
        return f"{ARGUMENT_NOT_AS_CALLED}: {name}"
    if not _sourced_tensors_are_exact():
        return "a tensor argument that is no plain tensor"
    if not cute_env_state(env).caller_modes_held:
        return "a torch mode of the caller"
    return None


def prologue_arg_views_only_held(
    allowed_view_tensors: frozenset[torch.Tensor],
) -> bool:
    """Whether a bind whose host code is outside the closed list fails it
    solely on positive-int ``arg.view(...)`` calls producing tensors in
    ``allowed_view_tensors`` (e.g. packed 3-D SwiGLU prologue views), while
    the caller itself was held by ``key_the_caller`` during binding."""
    env = CompileEnvironment.current()
    if (
        not allowed_view_tensors
        or not cute_env_state(env).caller_held_without_host_code
    ):
        return False
    return (
        _HostCode(allowed_prologue_view_tensors=allowed_view_tensors).statements(
            HostFunction.current().body
        )
        is None
    )
