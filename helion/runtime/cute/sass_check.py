"""SASS-level checks of compiled CuTe kernels.

The launcher runs them on the cubin ``cute.compile`` produced, before the
kernel's first launch and before the module is persisted to the on-disk cache
(``_CompiledCuteLauncher``).  A failed check raises
:class:`helion.exc.CuteSassCheckFailed`: the kernel never runs, and the
autotuner drops the config as it drops any config that fails to compile.

Every kernel gets ``special_register_order``.  At its default -O3 the
assembler of cutlass-dsl 4.8.1 (13.4.59) can place the ``S2R`` that loads a
thread index below an instruction that uses it, although the PTX is in order:
the kernel then computes with whatever the register held, and faults or
writes wrong values (``early_special_register_use``).  The same PTX assembles
in order at -O2.  Which programs it hits depends on the schedule, so nothing
at plan time can rule it out.

A kernel declares the checks its instruction forms need as the
``_helion_cute_sass_checks`` attribute the device codegen emits beside
``_helion_cute_wrapper_plans``.  There is one, ``hinted_cp_async``.  It
guards the L2-hinted ``cp.async`` copies
(``cp.async.cg.shared.global.L2::cache_hint``) of the mma_dag emitter's
operand packets (``cute_mma_dag_codegen.emit_issue_tile``) and of
the row lookahead's slots (``row_lookahead_runtime``).  The CuTe DSL's embedded
assembler (cutlass-dsl 4.7.0: "Cuda compilation tools, release 13.3,
V13.3.27", the producer its cubins name) has dropped the uniform-register
operand fields of that instruction whenever it keeps a uniform term of the
shared address in a uniform register: the SASS reads ``[R42+UR0+0xc00],
desc[UR1]`` where ptxas 13.4.59 writes ``[R42+UR10+0xc00], desc[UR11]`` for
the same PTX (UR10 the shared base, UR11 the policy word, both written
just before), and UR0 / UR1 are registers no instruction of the kernel
writes -- the kernel dies with an illegal instruction at launch.  Which
packets get that encoding is the assembler's register allocation (the same
render encodes differently across kernels and the first hinted packet of a
kernel is often fine), so nothing at plan time can rule it out; the check
reads the assembler's actual output instead (``hinted_cp_async_misencoding``:
the defect's signature, a uniform register the kernel never writes, plus a
documented conservative condition on the instruction form).
"""

from __future__ import annotations

import logging
import os
import re
import struct
import subprocess
import tempfile
from typing import TYPE_CHECKING

from ... import exc
from ..._compiler.cute import cutedsl_compat

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

log = logging.getLogger(__name__)

# The check name the mma_dag emitter and the row lookahead declare
# (``MMA_DAG_HINTED_CP_ASYNC_CHECK``; a literal here so the launcher does not
# import the compiler's planner).
HINTED_CP_ASYNC_CHECK = "hinted_cp_async"
KNOWN_CHECKS: frozenset[str] = frozenset({HINTED_CP_ASYNC_CHECK})
# The check of every kernel, declared by none.
SPECIAL_REGISTER_ORDER_CHECK = "special_register_order"
# Whether a kernel that this check could not judge was reported
# (``_report_unjudged``).
_UNJUDGED_WARNED = False

# One SASS instruction line of ``nvdisasm -c``: ``/*0040*/ [@!P0] OPCODE
# operands ;`` (the trailing ``/* encoding */`` comment is optional).
_INSTRUCTION_RE = re.compile(
    r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P[T0-9]+\s+)?(?P<text>[A-Z][A-Z0-9_.]*(?:\s[^;]*)?);"
)
# The ``.section .text.<function>`` header that opens each function of a
# listing.
_SECTION_RE = re.compile(r"^\s*\.section\s+\.text\.")
_UR_RE = re.compile(r"\bUR\d+\b")
# An instruction's uniform-register destination: its first operand
# (``UMOV UR10, UR8``, ``LDCU.64 UR12, c[0x0][0x358]``, ``S2UR UR8,
# SR_CgaCtaId``, ``UIADD3 UR4, UP0, UR4, UR6, URZ``), or the register after
# the completion predicate of ``R2UR P1, UR10, R4``.
_UR_DESTINATION_RE = re.compile(
    r"^(?P<opcode>[A-Z][A-Z0-9_.]*) (?:U?P[T0-9]+, )?(?P<ur>UR\d+)(?:,|$)"
)
# The assembler a cubin names in its ``.note.nv.tkinfo`` section.
_PRODUCER_RE = re.compile(rb"Cuda compilation tools, release \d+\.\d+, V[\d.]+")


def functions(sass: str) -> list[list[str]]:
    """The instruction texts of an ``nvdisasm`` listing (predicates and
    encodings stripped), in order, grouped by function (``.text`` section);
    lines ahead of the first section header form a group of their own."""
    groups: list[list[str]] = []
    current: list[str] = []
    for line in sass.splitlines():
        if _SECTION_RE.match(line):
            if current:
                groups.append(current)
            current = []
            continue
        match = _INSTRUCTION_RE.match(line)
        if match is not None:
            current.append(" ".join(match.group("text").split()))
    if current:
        groups.append(current)
    return groups


def instructions(sass: str) -> list[str]:
    """The instruction texts of an ``nvdisasm`` listing (predicates and
    encodings stripped), in order."""
    return [text for group in functions(sass) for text in group]


def written_uniform_registers(texts: Iterable[str]) -> set[str]:
    """The uniform registers the instructions ``texts`` write (``URZ``, the
    zero register, always counts).  A 64-bit destination (``LDCU.64 UR12``,
    ``UIMAD.WIDE.U32 UR4``) writes the next register too."""
    written = {"URZ"}
    for text in texts:
        match = _UR_DESTINATION_RE.match(text)
        if match is None:
            continue
        register = match.group("ur")
        written.add(register)
        modifiers = match.group("opcode").split(".")[1:]
        if "64" in modifiers or "WIDE" in modifiers:
            written.add(f"UR{int(register[2:]) + 1}")
    return written


def _ldgsts(texts: Iterable[str]) -> list[str]:
    return [text for text in texts if text.split(" ", 1)[0].startswith("LDGSTS")]


def unwritten_uniform_register_read(sass: str) -> str | None:
    """The defect's signature: the first LDGSTS of ``sass`` that names a
    uniform register no instruction of its function writes (the operand
    fields the DSL's assembler dropped decode as UR0 / UR1, which the
    kernel never writes; a correct encoding names only registers it loaded
    or computed), or None.  Reads only the LDGSTS: the misencoding is
    theirs, and a predicate-first destination form this parser does not
    know would otherwise refuse a correct kernel."""
    for texts in functions(sass):
        written = written_uniform_registers(texts)
        for text in _ldgsts(texts):
            unwritten = sorted(
                set(_UR_RE.findall(text)) - written,
                key=lambda register: int(register[2:]),
            )
            if unwritten:
                return (
                    f"{text} reads {', '.join(unwritten)}, which no instruction "
                    "of the kernel writes"
                )
    return None


def uniform_shared_address_beside_descriptor(sass: str) -> str | None:
    """The conservative condition: the first LDGSTS of ``sass`` whose shared
    address names a uniform register beside a cache-policy descriptor
    (``[R42+UR10+0xc00], desc[UR11]``), or None.

    This is the *form* the misencoding took, not the misencoding: ptxas
    13.4.59 emits the same form, correctly encoded, for the same PTX (the
    shared base kept uniform in a K loop), and the written-register rule
    above passes that listing.  The DSL's assembler dropped the operand
    fields in every observed instance of the form, and a kernel that
    happened to write UR0 and UR1 elsewhere would hide the defect from the
    written-register rule, so until a DSL release ships an assembler
    validated on this form the check refuses the form as well.  The cost is
    the hint on the kernels whose shared base the assembler keeps uniform
    (K-loop kernels such as the kda WY transform); retire this condition
    behind a gate on the producer the cubin names (``assembler``) once that
    assembler is validated.  A uniform register in the shared address
    without a descriptor is a plain packet's legal form.
    """
    for texts in functions(sass):
        for text in _ldgsts(texts):
            open_bracket = text.find("[")
            close_bracket = text.find("]", open_bracket)
            if open_bracket < 0 or close_bracket < 0:
                return f"unparsable LDGSTS operands: {text}"
            shared = text[open_bracket + 1 : close_bracket]
            if _UR_RE.search(shared) and "desc[" in text[close_bracket:]:
                return (
                    f"{text} keeps a uniform register in its shared address "
                    "beside the cache-policy descriptor (the form the "
                    "misencoding took; refused conservatively)"
                )
    return None


def hinted_cp_async_misencoding(sass: str) -> str | None:
    """The first finding against the hinted ``cp.async`` packets of ``sass``
    (``unwritten_uniform_register_read``, then the conservative
    ``uniform_shared_address_beside_descriptor``), or None when every LDGSTS
    passes both.  Every LDGSTS of an sm_90+ kernel carries a descriptor, so
    a kernel that declares this check (one with hinted packets) is judged on
    all of them."""
    found = unwritten_uniform_register_read(sass)
    if found is None:
        found = uniform_shared_address_beside_descriptor(sass)
    return found


# Operations of the 128-bit instructions of sm_70 and later: the low 9 bits of
# the opcode, whose upper 3 say where the second and third operand come from.
_S2R = 0x119
_LDC = 0x182
# Those known to assign the general register in bits 16 to 23: ``MOV``,
# ``SEL``, ``FSEL``, ``IADD3``, ``LEA``, ``LOP3``, ``PRMT``, ``SHF``, ``FMUL``,
# ``FADD``, ``FFMA``, ``IMAD``, ``IMAD.WIDE``, ``HFMA2``, ``HMUL2``, ``MUFU``,
# ``LDG``, ``LDL``, ``LDS`` and ``SHFL``. Any other may keep a predicate, a
# barrier, part of an address or a source there.
_ASSIGNS = frozenset(
    {_S2R, _LDC, 0x002, 0x007, 0x008, 0x010, 0x011, 0x012, 0x016, 0x019, 0x020}
    | {0x021, 0x023, 0x024, 0x025, 0x031, 0x032, 0x108, 0x181, 0x183, 0x184, 0x189}
)
# Those whose operands have two registers at most: these, ``FSETP``, ``ISETP``
# and ``PLOP3``. A store or an MMA has operands of four.
_NARROW = _ASSIGNS | {0x00B, 0x00C, 0x01C}
# Those that name no general register: the uniform ones (0x080 to 0x0bf,
# ``LDCU``, ``S2UR``) and ``NOP``, ``PREEXIT``, ``ACQBULK`` and ``BRA``.
_WITHOUT_REGISTERS = frozenset(
    {*range(0x080, 0x0C0), 0x1AC, 0x1C3, 0x118, 0x02D, 0x02E, 0x147}
)
# The form whose second operand is a register. In another, an arithmetic
# operation of ``_NARROW`` has a constant there. Any other operation may have a
# register there in every form, as ``STSM``, ``BAR`` and the memory operations
# do, whose codes start at ``_MEMORY``.
_REGISTER_FORM = 1
_MEMORY = 0x17E
_RZ = 0xFF


def may_use_special_register_early(code: bytes) -> bool:
    """Whether the instructions ``code`` may use a register above the ``S2R``
    that loads it: a look at their bytes alone, which spares most kernels the
    disassembler. A byte that may name a register is taken to, and to be the
    first of the two or four of a wide operand, and only an operation known to
    assign a register does: this is True too often rather than too rarely."""
    used: set[int] = set()
    assigned: set[int] = set()
    for low, high in struct.iter_unpack("<QQ", code[: len(code) // 16 * 16]):
        operation, form = low & 0x1FF, low >> 9 & 7
        if operation in _WITHOUT_REGISTERS:
            continue
        destination = low >> 16 & 0xFF
        if operation == _S2R:
            if destination in used - assigned:
                return True
        else:
            operands = {low >> 24 & 0xFF}
            if operation != _LDC:
                operands.add(high & 0xFF)
                arithmetic = operation in _NARROW and operation < _MEMORY
                if form == _REGISTER_FORM or not arithmetic:
                    operands.add(low >> 32 & 0xFF)
            if operation not in _ASSIGNS:
                operands.add(destination)
            width = 2 if operation in _NARROW else 4
            for first in operands - {_RZ}:
                used.update({*range(first, first + width)} - assigned)
        if operation in _ASSIGNS:
            assigned.add(destination)
    return False


# The table that ``nvdisasm --print-life-ranges`` prints beside a listing.
_LIFE_RANGES = "// |"


def early_special_register_use(sass: str) -> str | None:
    """The first instruction of a kernel's entry code that uses a register
    which nothing has assigned and which an ``S2R`` below it assigns, or None.

    ``sass`` is a listing with life ranges (``disassemble``), whose columns
    say what each instruction does to each register: ``^`` assigns it, ``v``
    uses it, ``x`` does both.  Correct code uses an unassigned register too,
    where the value is undefined in the program: an ``STL`` saves one around
    a spill, and a ``PRMT`` takes the half it will not need from one.  Those
    two are not counted, and an ``x`` counts as an assignment.  The first
    label ends the search in a function: a block below it may be entered from
    one further down, which assigned the register.  A register that held
    another value before is out of the check's sight.
    """
    column = 0
    searching = False
    used: dict[int, str] = {}
    assigned: set[int] = set()
    for line in sass.splitlines():
        if _SECTION_RE.match(line):
            searching, used, assigned = True, {}, set()
        elif line.startswith(".L"):
            searching = False
        _, _, ranges = line.partition(_LIFE_RANGES)
        match = _INSTRUCTION_RE.match(line)
        if match is None:
            if "#" in ranges:
                column = ranges.index("#") + 2
            continue
        if not searching:
            continue
        text = " ".join(match.group("text").split())
        for register, mark in enumerate(ranges[column:].split("|", 1)[0]):
            if mark in "^x":
                if register not in assigned:
                    if text.startswith("S2R ") and register in used:
                        return f"{used[register]} uses R{register} ahead of {text}"
                    assigned.add(register)
            elif mark == "v" and register not in assigned:
                if not text.startswith(("STL", "PRMT")):
                    used.setdefault(register, text)
    return None


_ELF_MAGIC = b"\x7fELF"
# NVIDIA fat binary container header magic (little-endian 0xBA55ED50): the
# form ``cute.compile`` embeds the device code in (one or more cubins and
# PTX entries behind per-entry headers).
_FATBIN_MAGIC = b"\x50\xed\x55\xba"


def elf_images(blob: bytes) -> list[bytes]:
    """The ELF images inside ``blob``: the blob itself when it is one, else
    every ELF of a fat binary container, each sized from its own header (the
    section header table ends an nvcc / ptxas cubin)."""
    if blob[:4] == _ELF_MAGIC:
        return [blob]
    if blob[:4] != _FATBIN_MAGIC:
        return []
    images: list[bytes] = []
    start = blob.find(_ELF_MAGIC)
    while start >= 0:
        header = blob[start : start + 64]
        if len(header) < 64:
            break
        # ELF64 little-endian: e_phoff / e_shoff at 0x20 / 0x28 (u64),
        # e_phentsize / e_phnum / e_shentsize / e_shnum at 0x36.. (u16).
        phoff, shoff = struct.unpack_from("<QQ", header, 0x20)
        phentsize, phnum, shentsize, shnum = struct.unpack_from("<HHHH", header, 0x36)
        end = max(phoff + phentsize * phnum, shoff + shentsize * shnum, 64)
        end = min(start + end, len(blob))
        images.append(blob[start:end])
        start = blob.find(_ELF_MAGIC, end)
    return images


def assembler(cubin: bytes) -> str | None:
    """The assembler that produced ``cubin``, as its ``.note.nv.tkinfo``
    names it (``"Cuda compilation tools, release 13.3, V13.3.27"``), or
    None."""
    match = _PRODUCER_RE.search(cubin)
    return match.group(0).decode("ascii") if match is not None else None


def _producer(cubin: bytes) -> str:
    return assembler(cubin) or "an assembler the cubin does not name"


def _cubin_blobs(ir_module: object) -> list[bytes]:
    """The cubins embedded in a compiled module: ``cute.compile`` lowers the
    device code into an LLVM string global of the host module (the fat
    binary ``kernels_binary``), so every ELF of every string global that
    holds a fat binary or a bare cubin is one."""
    from cutlass._mlir import ir

    advance = ir.WalkResult.ADVANCE  # pyrefly: ignore[missing-attribute]
    string_attr = ir.StringAttr  # pyrefly: ignore[missing-attribute]
    blobs: list[bytes] = []
    failures: list[str] = []

    def visit(op: object) -> object:
        if op.name != "llvm.mlir.global":  # pyrefly: ignore[missing-attribute]
            return advance
        try:
            attributes = op.attributes  # pyrefly: ignore[missing-attribute]
            if "value" in attributes:
                value = attributes["value"]
                if isinstance(value, string_attr):
                    blobs.extend(elf_images(bytes(value.value_bytes)))
        except Exception as error:
            # (An exception escaping the walk callback loses its message.)
            failures.append(f"{type(error).__name__}: {error}")
        return advance

    ir_module.operation.walk(visit)  # pyrefly: ignore[missing-attribute]
    if failures:
        raise RuntimeError("; ".join(failures[:3]))
    return blobs


def disassemble(cubin: bytes, *, life_ranges: bool = False) -> str:
    """``nvdisasm -c`` of one cubin, with a column per register that shows its
    life ranges on request."""
    tool = cutedsl_compat.nvdisasm_path()
    if tool is None:
        raise FileNotFoundError(
            f"no usable nvdisasm ({cutedsl_compat.nvdisasm_unusable_reason()})"
        )
    fd, path = tempfile.mkstemp(suffix=".cubin")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(cubin)
        options = ["-plr", "-lrm", "narrow"] if life_ranges else []
        result = subprocess.run(
            [tool, "-c", *options, path], capture_output=True, text=True, check=False
        )
    finally:
        os.unlink(path)
    if result.returncode != 0:
        raise RuntimeError(
            f"nvdisasm failed ({result.returncode}): {result.stderr.strip()[-500:]}"
        )
    return result.stdout


def misencoding(sass: str, checks: Iterable[str]) -> str | None:
    """The first finding of ``checks`` over ``sass`` as ``"<check>: <text>"``,
    or None when every check passes."""
    for check in checks:
        if check == HINTED_CP_ASYNC_CHECK:
            found = hinted_cp_async_misencoding(sass)
        else:
            found = f"unknown SASS check {check!r}"
        if found is not None:
            return f"{check}: {found}"
    return None


def _text_sections(cubin: bytes) -> Iterator[bytes]:
    """The code of each function of a cubin: its ``.text.<name>`` sections."""
    (table,) = struct.unpack_from("<Q", cubin, 0x28)
    entry_size, count, names = struct.unpack_from("<HHH", cubin, 0x3A)

    def section(index: int) -> tuple[int, int, int]:
        # sh_name, then sh_offset and sh_size at 0x18.
        start = table + index * entry_size
        (name,) = struct.unpack_from("<I", cubin, start)
        return name, *struct.unpack_from("<QQ", cubin, start + 0x18)

    _, names_offset, _ = section(names)
    for index in range(count):
        name, offset, size = section(index)
        if cubin.startswith(b".text.", names_offset + name):
            yield cubin[offset : offset + size]


def _report_unjudged(kernel_name: str, error: Exception) -> None:
    """Say that a kernel launches without the check of every kernel: a warning
    the first time, as a search can meet many."""
    global _UNJUDGED_WARNED
    log.log(
        logging.DEBUG if _UNJUDGED_WARNED else logging.WARNING,
        "The CuTe kernel %s may use a thread index above the instruction that "
        "loads it, a defect of the assembler in cutlass-dsl 4.8.1, and could "
        "not be checked: %s. It launches unchecked. The check takes an "
        "nvdisasm of CUDA 13 that runs on this host. Code assembled at -O2 "
        "(Settings.cute_ptxas_opt_level=2) has not shown the defect. Further "
        "kernels are logged at debug level.",
        kernel_name,
        error,
    )
    _UNJUDGED_WARNED = True


def verify_special_register_order(blobs: Iterable[bytes], kernel_name: str) -> bool:
    """Refuse a kernel whose cubins ``blobs`` use a register ahead of the
    ``S2R`` that loads it (``early_special_register_use``), and return whether
    all of them could be judged.

    Every kernel is held to it, so one that cannot be judged launches: on a
    host without a disassembler, or for a kernel of all 255 registers, at
    whose life ranges the ``nvdisasm`` of CUDA 13.0 fails."""
    judged = True
    for blob in blobs:
        try:
            if not any(map(may_use_special_register_early, _text_sections(blob))):
                continue
            sass = disassemble(blob, life_ranges=True)
            if _LIFE_RANGES not in sass:
                raise RuntimeError("nvdisasm printed no life ranges")
            found = early_special_register_use(sass)
        except (OSError, RuntimeError, struct.error) as error:
            _report_unjudged(kernel_name, error)
            judged = False
            continue
        if found is not None:
            raise exc.CuteSassCheckFailed(
                kernel_name,
                SPECIAL_REGISTER_ORDER_CHECK,
                f"{found} (assembled by {_producer(blob)}). Try another config, or "
                "assemble the kernel at -O2 (Settings.cute_ptxas_opt_level=2)",
            )
    return judged


def verify_compiled(compiled: object, checks: Sequence[str], kernel_name: str) -> bool:
    """Hold every cubin of the compiled module ``compiled`` (``cute.compile``'s
    result, whose ``ir_module`` holds the kernels' binaries) to
    ``verify_special_register_order`` and run the ``checks`` the kernel
    declares.  Those fail closed: a cubin that cannot be found or disassembled
    fails them like a misencoding does.  A refusal names the assembler the
    cubin was produced by.

    Returns whether the kernel is verified. One that could not be judged may
    launch, but no later process may take it for verified."""
    try:
        blobs = _cubin_blobs(compiled.ir_module)  # pyrefly: ignore[missing-attribute]
        if not blobs:
            raise RuntimeError("the compiled module holds no cubin")
    except RuntimeError as error:
        if not checks:
            _report_unjudged(kernel_name, error)
            return False
        raise exc.CuteSassCheckFailed(
            kernel_name, ", ".join(checks), f"could not read the cubin: {error}"
        ) from error
    verified = verify_special_register_order(blobs, kernel_name)
    if not checks:
        return verified
    for blob in blobs:
        try:
            sass = disassemble(blob)
        except Exception as error:
            raise exc.CuteSassCheckFailed(
                kernel_name, ", ".join(checks), f"could not disassemble: {error}"
            ) from error
        found = misencoding(sass, checks)
        if found is not None:
            raise exc.CuteSassCheckFailed(
                kernel_name,
                ", ".join(checks),
                f"{found} (assembled by {_producer(blob)}); plain packets are "
                "unaffected",
            )
    log.debug(
        "SASS checks %s passed for %s (%d cubin(s), assembled by %s)",
        ", ".join(checks),
        kernel_name,
        len(blobs),
        assembler(blobs[0]),
    )
    return verified


__all__ = [
    "HINTED_CP_ASYNC_CHECK",
    "KNOWN_CHECKS",
    "SPECIAL_REGISTER_ORDER_CHECK",
    "assembler",
    "disassemble",
    "early_special_register_use",
    "functions",
    "hinted_cp_async_misencoding",
    "instructions",
    "may_use_special_register_early",
    "misencoding",
    "uniform_shared_address_beside_descriptor",
    "unwritten_uniform_register_read",
    "verify_compiled",
    "verify_special_register_order",
    "written_uniform_registers",
]
