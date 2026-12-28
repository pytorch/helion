"""The call a Helion kernel's first call is timed behind
(``helion.inductor.kernel_sequence``), named where the wrapper code is
written. Name the preceding Helion call when it belongs to its kernel's
first run of consecutive calls and nothing else can launch work between
them. The one exception is a deferred input alignment check. The runtime
drops the prelude if this check copies its input. In the output code::

    helion_fused_0(arg0_1, buf0)
    buf1 = empty_strided_cuda((128, 96), (96, 1), torch.float32)
    helion_fused_sum_1(buf0, buf1)

defines ``helion_fused_sum_1`` as::

    helion_fused_sum_1 = helion_in_sequence(
        helion_fused_sum_1, globals(), "helion_fused_sum_1", after="helion_fused_0"
    )

A first call after ``extern_kernels.mm(buf0, arg1_1, out=buf2)`` gets
``after=None`` and is tuned alone: timed behind ``helion_fused_0``, its
search would replay a call that does not run just before it. In
``K(a, b); K(b, c); L(c, d)``, ``L`` gets ``after="K", after_repeats=1``.
The runtime records ``K(b, c)`` so that ``L`` reads the newly written ``c``.

When a kernel is called back to back with no intervening GPU launch (as in
``K(a, b); K(c, d)``), ``note_call()`` updates its definition line to pass
``followed=True`` to ``helion_in_sequence()`` so the kernel's first call
still runs inside ``followed_in_sequence(True)`` when no distinct kernel
names it as ``after``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from typing import TYPE_CHECKING
import weakref

from torch._inductor.codegen import wrapper as inductor_wrapper
from torch._inductor.codegen.wrapper import CommentLine
from torch._inductor.codegen.wrapper import FreeLine
from torch._inductor.codegen.wrapper import KernelDefinitionLine
from torch._inductor.codegen.wrapper import MemoryPlanningLine
from torch._inductor.utils import LineContext

if TYPE_CHECKING:
    from torch._inductor.codegen.wrapper import PythonWrapperCodegen

# Wrapper lines that launch no GPU work: buffer allocations, reuses, views
# and frees, comments and metadata checks. Other lines (an extern kernel,
# a fallback op, a copy_) may launch work. A device context also counts as
# a launch, since the next kernel may run on another device. Include the
# deferred assertion lines in versions of Inductor that define them.
_NO_LAUNCH = (
    MemoryPlanningLine,
    FreeLine,
    CommentLine,
    LineContext,
    *(
        cls
        for name in ("AssertSizeStrideLine", "GroupedAssertSizeStrideLine")
        if (cls := getattr(inductor_wrapper, name, None)) is not None
    ),
)
# Keep a conditional alignment check between two kernels. SequencedKernel
# drops the prelude if the check actually copies. Leave copies across
# streams (arg = copy_if_misaligned(arg_orig)) and other launches alone.
_ALIGN_INPUT = re.compile(r"(\w+) = copy_if_misaligned\(\1\)")


def _launches(line: object, *, observe_alignment: bool = False) -> bool:
    if isinstance(line, _NO_LAUNCH):
        return False
    if isinstance(line, str):
        stripped = line.strip()
        return (
            bool(stripped)
            and not stripped.startswith(("#", "del "))
            and not (observe_alignment and _ALIGN_INPUT.fullmatch(stripped))
        )
    return True


@dataclasses.dataclass
class _Definition:
    """A weak reference to a generated Helion kernel definition line, kept so
    a later back-to-back call of the same kernel can swap in its pre-rendered
    ``followed=True`` body without retaining the wrapper past compilation."""

    line_ref: weakref.ref[KernelDefinitionLine]
    followed_body: str
    followed: bool = False


@dataclasses.dataclass
class _Calls:
    """The Helion kernel calls written so far for one generated module: its
    root wrapper's and those of its subgraphs and graph partitions, which
    share the root's kernels (``src_to_kernel``), so a kernel's first call
    in one partition is not its first in the next."""

    called: set[str] = dataclasses.field(default_factory=set)
    # The last one, as (kernel name, the wrapper written to, index of its
    # line in that wrapper's lines), while still in its initial run.
    last: tuple[str, weakref.ref[PythonWrapperCodegen], int] | None = None
    repeats: int = 0
    # The immediately preceding Helion kernel call, first or repeated, used to
    # detect consecutive calls of the same kernel with no launch between them.
    prev_call: tuple[str, weakref.ref[PythonWrapperCodegen], int] | None = None
    # The buffers the last call in each kernel's initial run passed (``_buffer``), by position
    args: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # The key each kernel's module is loaded under (module_key)
    keys: dict[str, str] = dataclasses.field(default_factory=dict)
    # The KernelDefinitionLine written for each kernel when tune_in_sequence is on.
    definitions: dict[str, _Definition] = dataclasses.field(default_factory=dict)


_CALLS: weakref.WeakKeyDictionary[PythonWrapperCodegen, _Calls] = (
    weakref.WeakKeyDictionary()
)


def predecessor(wrapper: PythonWrapperCodegen) -> str | None:
    """The kernel the next first call written to ``wrapper`` is timed
    behind (module docstring); None: tuned alone,
    also when the call before was written to another wrapper (another graph
    partition, across the op that split the graph)."""
    calls = _CALLS.get(wrapper.get_root_graph())
    if calls is None or calls.last is None:
        return None
    name, written_to, index = calls.last
    if written_to() is not wrapper or any(
        _launches(line, observe_alignment=True) for line in wrapper.lines[index + 1 :]
    ):
        return None
    return name


def predecessor_repeats(wrapper: PythonWrapperCodegen) -> int:
    """Number of extra calls to observe before the named predecessor ends."""
    return _CALLS[wrapper.get_root_graph()].repeats


def _buffer(arg: str) -> str:
    """The buffer a call argument passes: ``buf0`` of ``buf0``,
    ``buf0.view(64, 128, 3072)`` or ``reinterpret_tensor(buf0, ...)``."""
    inner = re.match(r"reinterpret_tensor\(\s*(\w+)", arg)
    if inner is not None:
        return inner.group(1)
    match = re.match(r"\w+", arg)
    return match.group(0) if match is not None else arg


def module_key(
    wrapper: PythonWrapperCodegen,
    name: str,
    after: str,
    after_source: str,
    args: list[str],
) -> str:
    """The key kernel ``name``, called with ``args``, loads its module under,
    timed behind kernel ``after`` (of source ``after_source``): a hash of
    that source, of the key ``after``'s own module has, and of which of
    ``after``'s buffers each argument passes. C behind B behind A and C
    behind B behind D get modules of their own: B runs at the config
    selected behind A in one and behind D in the other. So do B in
    ``A(x, tmp); B(tmp, out)`` and in ``A(x, tmp); B(y, out)``: behind the
    first A, B reads the buffer A has just written; behind the second, a
    buffer A did not touch."""
    calls = _CALLS.setdefault(wrapper.get_root_graph(), _Calls())
    before = [_buffer(arg) for arg in calls.args.get(after, [])]
    shared = [
        before.index(buffer) if buffer in before else -1
        for buffer in map(_buffer, args)
    ]
    chained = f"{after_source}{calls.keys.get(after, '')}{shared}"
    calls.keys[name] = hashlib.sha256(chained.encode()).hexdigest()[:16]
    return calls.keys[name]


def note_definition(
    wrapper: PythonWrapperCodegen,
    name: str,
    line: object,
    followed_body: str,
) -> None:
    """Record a weak reference to the definition line written for kernel
    ``name`` along with its pre-rendered ``followed=True`` body so a
    consecutive repeat call in the same wrapper can swap it in."""
    if not isinstance(line, KernelDefinitionLine) or line.kernel_name != name:
        return
    calls = _CALLS.setdefault(wrapper.get_root_graph(), _Calls())
    calls.definitions[name] = _Definition(
        line_ref=weakref.ref(line), followed_body=followed_body
    )


def note_call(wrapper: PythonWrapperCodegen, name: str, args: list[str]) -> None:
    """Record the call of kernel ``name`` with ``args`` just written to
    ``wrapper``.  When the call directly follows an earlier call of the same
    kernel in the same wrapper with no intervening GPU launch, mark the
    kernel's definition ``followed=True`` while its line is alive; a line that
    its wrapper has already rendered (an earlier graph partition's) keeps the
    body it was rendered with."""
    calls = _CALLS.setdefault(wrapper.get_root_graph(), _Calls())
    prev = calls.prev_call
    same = prev is not None and prev[0] == name and prev[1]() is wrapper
    between = wrapper.lines[prev[2] + 1 : -1] if prev is not None and same else []
    if same and not any(_launches(line) for line in between):
        defn = calls.definitions.get(name)
        if defn is not None and not defn.followed:
            line = defn.line_ref()
            if line is not None:
                defn.followed = True
                line.kernel_body = defn.followed_body
    # Once another launch or partition separates two calls, the second
    # runs bare. Even a further repeat cannot start a new observed run.
    repeated = (
        same
        and calls.last is not None
        and not any(_launches(line, observe_alignment=True) for line in between)
    )
    calls.repeats = calls.repeats + 1 if repeated else 0
    calls.prev_call = (name, weakref.ref(wrapper), len(wrapper.lines) - 1)
    calls.last = calls.prev_call if name not in calls.called or repeated else None
    calls.called.add(name)
    if calls.last is not None:
        calls.args[name] = list(args)
