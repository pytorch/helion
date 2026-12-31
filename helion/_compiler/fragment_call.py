"""Conservative fragment-input guards for opaque Python calls."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import sys
import types
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from ..autotuner.config_fragment import ConfigSpecFragment
from ..language.constexpr import ConstExpr
from .compile_environment import CompileEnvironment
from .compile_environment import RuntimeInputSpecialization
from .host_function import HostFunction
from .variable_origin import ArgumentOrigin
from .variable_origin import AttributeOrigin
from .variable_origin import ClosureOrigin
from .variable_origin import GetItemOrigin

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .variable_origin import Origin


@dataclass(frozen=True, eq=False, repr=False)
class _FragmentCallIdentity:
    value: object

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FragmentCallIdentity) and self.value is other.value

    def __repr__(self) -> str:
        # Identity affects only in-memory binding reuse. The existing input
        # domain and config-spec keys retain their persistent representation.
        return "_FragmentCallIdentity()"


def _is_record(value: object) -> bool:
    """Whether ``value`` is a dataclass instance or a namedtuple."""
    return (dataclasses.is_dataclass(value) and not isinstance(value, type)) or (
        isinstance(value, tuple) and hasattr(type(value), "__match_args__")
    )


def _has_fragment_call_children(value: object) -> bool:
    return (
        type(value) in (tuple, list, dict, frozenset)
        or isinstance(value, (types.FunctionType, types.MethodType))
        or _is_record(value)
    )


# A walk for fragments enters this many holders as it always did. Past them
# the walk notes which holders it enters, and once it has entered holders
# again this many times it keeps a memo (``_WalkMemo``). An ordinary argument
# has a few holders and reaches neither count, so that its walk neither
# notes nor keeps anything; holders that are all shared repay the memo from
# about eleven entered, so a walk that reaches both counts has lost little
# by then.
_PLAIN_WALK_HOLDERS = 64

# In a walk's stack, the ancestors of an entry that is no value to walk but
# a ``_WalkedHolder``. No set of ancestors is this object.
_WALKED: frozenset[int] = frozenset((-1,))

# The depth of no holder: a walk that has come back to none.
_NO_RETURN = sys.maxsize


class _WalkedHolder(NamedTuple):
    """Below a holder's children in the stack of a walk with a memo: the
    holder, its depth, and how many fragments the walk had found, and the
    memo's ``floor``, when it reached the holder."""

    holder: object
    depth: int
    found: int
    floor: int


class _WalkMemo:
    """Which holders a walk for fragments need not walk again
    (``_fragment_call_inputs`` here, ``_input_fragment_aliases`` in the
    runtime).

    Every path to a fragment is an occurrence of it, so a holder that holds
    one is walked by each path that reaches it. The walk of a holder is cut
    where it comes back to a holder it is in. Coming back to the holder
    itself, or to one below it, is the same cut by every path. Coming back
    to a holder above it is not: another path may reach the holder without
    that one, and find more. So a holder whose walk found no fragment and
    came back to no holder above it holds none by any path. Met again it is
    not walked again, and the walk of holders that share their items is
    linear in the holders, not in the paths to them.
    """

    def __init__(self) -> None:
        # By id, and kept alive so that no other object takes the id.
        self.without: dict[int, object] = {}
        # The holders being walked that the walk entered with the memo.
        self.depths: dict[int, int] = {}
        # The least depth that the walk of the innermost of them came back to.
        self.floor = _NO_RETURN

    def enter(
        self, holder: object, depth: int, found: int
    ) -> tuple[object, frozenset[int]]:
        """The stack entry to put below ``holder``'s children."""
        self.depths[id(holder)] = depth
        walked = _WalkedHolder(holder, depth, found, self.floor)
        self.floor = _NO_RETURN
        return walked, _WALKED

    def came_back(self, identity: int) -> None:
        """The walk met a holder it is in. One that it entered before it
        kept the memo is above every holder it entered with it."""
        self.floor = min(self.floor, self.depths.get(identity, -1))

    def leave(self, entry: object, found: int) -> None:
        """The children of the holder of this stack entry are walked."""
        walked = cast("_WalkedHolder", entry)
        del self.depths[id(walked.holder)]
        floor, self.floor = self.floor, walked.floor
        if floor >= walked.depth:
            if found == walked.found:
                self.without[id(walked.holder)] = walked.holder
        elif floor < self.floor:
            # The holder above came back as far, through this one.
            self.floor = floor


def _fragment_call_inputs(
    values: Sequence[object],
) -> tuple[tuple[_FragmentCallIdentity, ...], bool]:
    result = []
    has_constexpr = False
    plain = shared = _PLAIN_WALK_HOLDERS
    entered: set[int] = set()
    memo: _WalkMemo | None = None
    pending: list[tuple[object, frozenset[int]]] = [
        (value, frozenset()) for value in reversed(values)
    ]
    while pending:
        value, ancestors = pending.pop()
        if memo is not None and ancestors is _WALKED:
            memo.leave(value, len(result))
            continue
        if isinstance(value, ConstExpr):
            has_constexpr = True
        elif isinstance(value, ConfigSpecFragment):
            result.append(_FragmentCallIdentity(value))
            continue
        elif not _has_fragment_call_children(value):
            continue
        identity = id(value)
        if identity in ancestors:
            if memo is not None:
                memo.came_back(identity)
            continue
        if memo is not None and identity in memo.without:
            continue
        ancestors = ancestors | {identity}
        if isinstance(value, ConstExpr):
            children = (value.value,)
        elif isinstance(value, types.MethodType):
            children = (value.__self__, value.__func__)
        elif isinstance(value, types.FunctionType):
            cells = []
            for cell in value.__closure__ or ():
                try:
                    cells.append(cell.cell_contents)
                except ValueError:
                    # A legal function can have an empty, unused cell.
                    continue
            children = (
                *(value.__defaults__ or ()),
                *(value.__kwdefaults__ or {}).values(),
                *cells,
            )
        elif dataclasses.is_dataclass(value):
            # Match the fields admitted by TypeInfo.from_example.
            children = tuple(
                getattr(value, field.name) for field in dataclasses.fields(value)
            )
        elif isinstance(value, dict):
            children = tuple(value.values())
        elif type(value) is frozenset:
            children = tuple(value)
        else:
            children = cast("Sequence[object]", value)
        if not children:
            continue
        if memo is None:
            if plain:
                plain -= 1
            elif identity not in entered:
                entered.add(identity)
            elif shared:
                shared -= 1
            else:
                memo = _WalkMemo()
        if memo is not None:
            pending.append(memo.enter(value, len(ancestors), len(result)))
        pending.extend((child, ancestors) for child in reversed(children))
    return tuple(result), has_constexpr


def _fragment_call_input(values: Sequence[object]) -> tuple[_FragmentCallIdentity, ...]:
    return _fragment_call_inputs(values)[0]


def guard_fragment_call_input(origin: Origin) -> None:
    """Rebind fresh declarations without executing the opaque helper again.

    The call may inspect fragment identity regardless of its result type.
    Read original inputs, including callable defaults/closures and receivers;
    a lifted tracing wrapper does not retain all of that implicit state.
    """
    while isinstance(origin, (GetItemOrigin, AttributeOrigin, ClosureOrigin)):
        origin = origin.value
    if not isinstance(origin, ArgumentOrigin):
        return
    env = CompileEnvironment.current()
    value = env.runtime_arg_values_by_name[origin.name]
    fragments, has_constexpr = _fragment_call_inputs((value,))
    if not fragments and not has_constexpr:
        constexpr = origin.name in HostFunction.current().constexpr_args
        if not constexpr and (
            type(value) in (types.FunctionType, tuple, list, dict) or _is_record(value)
        ):
            # The ordinary recursive key re-reads supported container entries,
            # the fields of a namedtuple or dataclass, callable defaults and
            # cells. A later fragment changes that key; opaque defaults, a
            # record field the key cannot read and empty cells still need a
            # guard.
            # Import locally: runtime.kernel imports TypeInfo during startup.
            from ..runtime.kernel import _nested_fast_dispatch_key

            if _nested_fast_dispatch_key(value) is not None:
                if _nested_fast_dispatch_key(value, records=False) is None:
                    env.call_input_records_keyed = True
                return
        elif type(value) is types.FunctionType:
            if constexpr:
                # A constexpr function keys by identity, not its implicit inputs.
                # Stateless functions are safe; defaults and cells can acquire
                # fragments without changing that function identity.
                if not (
                    value.__defaults__ or value.__kwdefaults__ or value.__closure__
                ):
                    return
        elif not _has_fragment_call_children(value):
            # Builtin callables and tensor metadata have no implicit fragment
            # inputs in this traversal. Structured receivers can acquire them.
            return
    # Even a ConstExpr(None) can later compare equal to a custom fragment.
    # Guard the whole argument so static iterations share one input schema.
    retains_input_identity = bool(fragments)
    env.has_opaque_fragment_inputs |= retains_input_identity
    env.register_runtime_input_specialization(
        f"fragment_call_input:{origin.name}",
        RuntimeInputSpecialization(
            sources=(origin.to_source(),),
            classifier_identity=("fragment_call_input", origin.name),
            classifier=_fragment_call_input,
            retains_input_identity=retains_input_identity,
        ),
    )
