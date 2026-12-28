"""L2 eviction policies on TMA loads from Gluon kernels with policy markers.

A load's ``eviction_policy`` (``hl.load(..., eviction_policy=...)``, else its
``load_eviction_policies`` config slot) reaches pointer loads as Triton's
``tl.load(..., eviction_policy=...)``, but Triton 3.8 drops it from a TMA copy:
Gluon's ``tma.async_load`` takes none and the NVIDIA lowering of
``ttng.async_tma_copy_global_to_local`` rejects one.  A Gluon kernel whose TMA
loads resolve to a policy carries a marker (``mark``, an inline-asm comment in
its body) naming, for every TMA load site, the tensor-descriptor argument it
copies from (by its place among the kernel's descriptor arguments) and the
site's policy.  Importing this module (a marked kernel does) registers a
compiler stage hook that rewrites the PTX of marked kernels: every
``cp.async.bulk.tensor`` global-to-shared copy whose tensor map is a descriptor
parameter all of whose sites resolve to ``evict_first`` (``evict_last``) takes
the policy as Triton's ``tl.load`` does::

    { .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0;
      @pred cp.async.bulk.tensor...L2::cache_hint [dst], [map, {..}], [bar], p; }

A descriptor whose sites resolve to different policies, a form the rewrite does
not know, or a marker that does not match the PTX's parameters leaves the copies
unhinted with a warning; the marker itself is removed.  Unmarked kernels are
unchanged; the hook adds this module's source hash to the cache key of the
kernels compiled after it in the process.  Triton 3.9 accepts a native policy
on Gluon's ``tma.async_load``. Kernels still emitting the marker use this hook
on both versions.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import logging
from pathlib import Path
import re
from typing import Any

import triton
import triton.language as tl

from .stage_hooks import install

# Compiled kernels are cached under a key that tracks this pass's source.
_KEY = (
    "helion_tma_cache_policy_" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
)
log: logging.Logger = logging.getLogger(__name__)

_TAG = "helion_tma_cache_policy"
# The policies a site may carry (Triton's ``tl.load`` eviction policies); ``-``:
# none.
POLICIES = ("evict_first", "evict_last")
_NONE = "-"


def marker_asm(descriptors: int, sites: list[tuple[int, str, str]]) -> str:
    """The marker's inline asm: the kernel's count of tensor-descriptor arguments
    and, per TMA load site, (the place of its descriptor among them, the
    descriptor's name, its policy or "")."""
    entries = " ".join(
        f"{index}:{name}:{policy or _NONE}" for index, name, policy in sites
    )
    return f"mov.u32 $0, 0; // {_TAG} n={descriptors} {entries}"


@triton.jit
def mark(asm: tl.constexpr):  # noqa: ANN201
    """Carry ``asm`` (``marker_asm``) into the kernel's PTX for the stage hook."""
    tl.inline_asm_elementwise(
        asm,  # pyrefly: ignore [bad-argument-type]
        "=r",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


_MARKER = re.compile(
    rf"^[^\n]*// {_TAG} n=(\d+)((?: [^\s:]+:[^\s:]*:[\w-]+)*)[ \t]*(?:\n|$)",
    re.MULTILINE,
)
# A TMA tensor copy: optional predicate, the opcode ``cp.async.bulk.tensor.<n>d``
# and its qualifiers (in any order: Triton puts a load mode or a CTA group ahead
# of the state spaces), then its operands up to the semicolon.
_COPY = re.compile(
    r"^(?P<indent>[ \t]*)(?P<pred>@!?%[\w$]+[ \t]+)?"
    r"(?P<op>cp\.async\.bulk\.tensor\.[1-5]d(?:\.[\w:]+)+)"
    r"[ \t]+(?P<operands>[^;]*);(?P<rest>[ \t]*(?://[^\n]*)?)$",
    re.MULTILINE,
)
# A tensor copy's opcode wherever it stands.
_ANY_COPY = re.compile(r"cp\.async\.bulk\.tensor\.[1-5]d(?:\.[\w:]+)+")
_HINT = "L2::cache_hint"
_LOAD_MODES = frozenset(
    ["tile", "tile::gather4", "im2col", "im2col::w", "im2col::w::128"]
)
_GROUPS = frozenset(["multicast::cluster", "cta_group::1", "cta_group::2"])


def _copy_form(op: str) -> str:
    """The form of tensor copy opcode ``op``: ``load``, a global-to-shared copy
    this pass knows (shared::cta / shared::cluster from global, the mbarrier
    completion, at most one load mode, multicast, a CTA group); ``hinted``, such
    a copy with a cache hint already; ``unknown``, another global-to-shared
    copy; ``other``, any other tensor copy (a store)."""
    qualifiers = op.split(".")[5:]
    spaces = [q for q in qualifiers if q == "global" or q.startswith("shared::")]
    if len(spaces) != 2 or spaces[1] != "global":
        return "other"
    rest = [q for q in qualifiers if q not in spaces]
    if (
        spaces[0] not in ("shared::cta", "shared::cluster")
        or rest.count("mbarrier::complete_tx::bytes") != 1
        or len(set(rest)) != len(rest)
        or len(_LOAD_MODES.intersection(rest)) > 1
        or not set(rest)
        <= {"mbarrier::complete_tx::bytes", _HINT, *_LOAD_MODES, *_GROUPS}
    ):
        return "unknown"
    return "hinted" if _HINT in rest else "load"


@functools.cache
def _warn(kernel: str, message: str) -> None:
    log.warning("TMA cache policy of %s: %s; the copies stay unhinted", kernel, message)


def _operands(text: str) -> list[str] | None:
    """Split an operand list at its top-level commas (brackets and braces nest)."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth < 0:
                return None
        elif ch == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    if depth != 0:
        return None
    parts.append(text[start:].strip())
    return parts


def _entry(ptx: str) -> tuple[list[str], int, int] | None:
    """The kernel entry's 128-byte tensor-map parameters, in order, and the span
    of its body (its definition's braces; the entry may be declared before it is
    defined); None without exactly one entry name or a body."""
    if len(set(re.findall(r"\.entry\s+([\w$]+)\s*\(", ptx))) != 1:
        return None
    definition = re.search(r"\.entry\s+[\w$]+\s*\(([^)]*)\)[^;{]*\{", ptx)
    if definition is None:
        return None
    depth = 0
    for token in re.finditer(r"[{}]", ptx[definition.end() - 1 :]):
        depth += {"{": 1, "}": -1}.get(token.group(0), 0)
        if depth == 0:
            params = re.findall(
                r"\.param\s+\.align\s+64\s+\.b8\s+([\w$]+)\[128\]",
                definition.group(1),
            )
            return params, definition.end(), definition.end() - 1 + token.start()
    return None


# An instruction's first operand (the register or vector of registers it writes).
_WRITES = re.compile(
    r"(?:^|[;{])[ \t]*(?:@!?%[\w$]+[ \t]+)?[a-z][\w.:]*[ \t]+(\{[^};]*\}|%[\w$]+)",
    re.MULTILINE,
)


def _map_registers(ptx: str, params: set[str]) -> dict[str, str]:
    """Registers holding a tensor-map parameter's address: ``mov.b64 r, param``
    (or ``.u64``), or a 32-bit move widened with ``cvt.u64.u32``, and
    ``cvta.param.u64 s, r`` of such a register. Each register in the chain
    must have a single writer."""
    writes = collections.Counter(
        register
        for m in _WRITES.finditer(ptx)
        for register in re.findall(r"%[\w$]+", m.group(1))
    )
    # Triton 3.9 can materialize the parameter address in a 32-bit
    # register. Only the zero-extended address can feed a tensor copy.
    narrow: dict[str, str] = {}
    holds: dict[str, str] = {}
    for m in re.finditer(r"\bmov\.[bu](32|64)\s+(%[\w$]+),\s*([\w$]+);", ptx):
        width, reg, param = m.groups()
        if param in params and writes[reg] == 1:
            (narrow if width == "32" else holds)[reg] = param
    for m in re.finditer(r"\bcvt\.u64\.u32\s+(%[\w$]+),\s*(%[\w$]+);", ptx):
        dest, src = m.groups()
        if src in narrow and writes[dest] == 1:
            holds[dest] = narrow[src]
    for m in re.finditer(r"\bcvta\.param\.u64\s+(%[\w$]+),\s*(%[\w$]+);", ptx):
        if m.group(2) in holds and writes[m.group(1)] == 1:
            holds[m.group(1)] = holds[m.group(2)]
    return holds


def _policies(kernel: str, match: re.Match[str], params: list[str]) -> dict[str, str]:
    """The policy of each hinted tensor-map parameter, from the marker ``match``;
    descriptors whose sites disagree or carry an unknown policy are left out."""
    sites: dict[int, set[str]] = {}
    names: dict[int, str] = {}
    for entry in match.group(2).split():
        index, name, policy = entry.split(":")
        if not index.isdigit() or int(index) >= len(params):
            _warn(kernel, f"marker site {entry!r} names no descriptor parameter")
            continue
        sites.setdefault(int(index), set()).add("" if policy == _NONE else policy)
        names[int(index)] = name
    result: dict[str, str] = {}
    for index, policies in sorted(sites.items()):
        if len(policies) > 1:
            _warn(
                kernel,
                f"the TMA loads of {names[index]} resolve to different policies "
                f"{sorted(policies)}",
            )
        elif (policy := next(iter(policies))) and policy not in POLICIES:
            _warn(kernel, f"{names[index]}: unknown policy {policy!r}")
        elif policy:
            result[params[index]] = policy
    return result


def tma_cache_policy_ptx(ptx: str) -> str:
    """Hint the TMA loads of a marked kernel's PTX (see the module docstring);
    unmarked PTX is returned unchanged."""
    markers = list(_MARKER.finditer(ptx))
    if not markers:
        return ptx
    # A marker LLVM duplicated is the same text; strip every copy.
    stripped = _MARKER.sub("", ptx)
    # Use one view of the instructions to find the entry, count writers
    # and trace addresses. Preserve offsets into the original for rewriting.
    code = re.sub(
        r"//[^\n]*|/\*.*?\*/",
        lambda m: re.sub(r"[^\n]+", lambda line: " " * len(line[0]), m[0]),
        stripped,
        flags=re.DOTALL,
    )
    kernel = next(iter(re.findall(r"\.entry\s+([\w$]+)", code)), "?")
    if len({(m.group(1), m.group(2)) for m in markers}) != 1:
        _warn(kernel, "the kernel carries different markers")
        return stripped
    entry = _entry(code)
    if entry is None or len(entry[0]) != int(markers[0].group(1)):
        _warn(
            kernel,
            f"the marker counts {markers[0].group(1)} descriptor arguments, the "
            f"PTX entry has {'no single entry' if entry is None else len(entry[0])} "
            "tensor-map parameters",
        )
        return stripped
    params, start, end = entry
    policy = _policies(kernel, markers[0], params)
    if not policy:
        return stripped
    body = stripped[start:end]
    instructions = code[start:end]
    holds = _map_registers(instructions, set(params))
    loads = [f for f in map(_copy_form, _ANY_COPY.findall(code)) if f != "other"]
    known = [
        m for m in _COPY.finditer(instructions) if _copy_form(m.group("op")) != "other"
    ]
    if "unknown" in loads or len(loads) != len(known):
        _warn(
            kernel, "a TMA copy of a form this pass does not know, or outside the entry"
        )

    # Match complete copies in code only. Splice hints into the original
    # text so a sample instruction in a comment cannot hide the next copy,
    # and comments inside a real instruction retain their position.
    parts = [stripped[:start]]
    cursor = 0
    for m in known:
        operands = _operands(m.group("operands"))
        if _copy_form(m.group("op")) != "load" or operands is None or len(operands) < 3:
            continue  # already hinted or a form the pass does not know
        tensor_map = re.match(r"\[\s*(%?[\w$]+)\s*,", operands[1])
        name = tensor_map.group(1) if tensor_map else ""
        param = name if name in params else holds.get(name)
        if param is None:
            _warn(
                kernel,
                "a TMA copy's tensor map is no descriptor parameter it can trace",
            )
            continue
        if param not in policy:
            continue
        parts.extend(
            (
                body[cursor : m.end("indent")],
                f"{{ .reg .b64 %hl2pol; createpolicy.fractional.L2::{policy[param]}.b64 %hl2pol, 1.0; ",
                body[m.end("indent") : m.end("op")],
                f".{_HINT}",
                body[m.end("op") : m.end("operands")],
                ", %hl2pol; }",
            )
        )
        cursor = m.start("rest")
    parts.extend((body[cursor:], stripped[end:]))
    return "".join(parts)


def _wrap_stages(stages: dict[str, Any], *_: object) -> None:
    if "ptx" not in stages:
        return
    make_ptx = stages["ptx"]
    stages["ptx"] = lambda src, metadata: tma_cache_policy_ptx(make_ptx(src, metadata))


install(__name__, _KEY, _wrap_stages)
