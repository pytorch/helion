"""The launcher's SASS checks (``helion.runtime.cute.sass_check``): the LDGSTS
encoding the CuTe DSL's assembler produced for the mma_dag emitter's hinted
``cp.async`` packets against the correct encoding of the same PTX, parsed
from real ``nvdisasm`` / ``cuobjdump`` lines; the cubin extraction from a
fat binary; the fail-closed verification of a compiled module; the choice of
the disassembler among the installed binaries, and which tests skip by it
and which by the DSL's own.  Pure Python: no GPU, and nothing compiled with
the DSL."""

from __future__ import annotations

import importlib.metadata
import logging
import os
from pathlib import Path
from pathlib import PurePosixPath
import struct
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch

from cutlass._mlir import ir
from cutlass.base_dsl import env_manager as cute_dsl_env
from cutlass.base_dsl.common import DSLUserCodeError
import pytest

from helion import exc
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute.cute_mma_dag import MMA_DAG_HINTED_CP_ASYNC_CHECK
from helion._testing.cute_sass import skip_unless_cute_dsl_dumps_sass
from helion._testing.cute_sass import skip_unless_nvdisasm_runs
from helion.runtime.cute import compile_cache
from helion.runtime.cute import sass_check

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

# The kda WY transform's autotune-fault config (``_WY_FAULT_CONFIG`` of the
# GPU tests), its one PTX assembled twice and disassembled with the same
# ``nvdisasm -c``; each excerpt is the first staging region's fourteen
# LDGSTS plus every instruction that writes a uniform register they name.
#
# cutlass-dsl 4.7.0's embedded assembler ("Cuda compilation tools, release
# 13.3, V13.3.27"): six packets split the shared address into ``[R42 + UR0
# + imm]`` beside ``desc[UR1]`` -- UR0 / UR1 are written nowhere (the
# operand fields were dropped); the kernel died with an illegal instruction.
_WY_DSL = """
        /*0070*/                   S2UR UR8, SR_CgaCtaId ;
        /*91f0*/                   LDCU.64 UR12, c[0x0][0x358] ;
        /*9220*/                   UMOV UR10, 0xf0 ;
        /*9510*/                   USHF.R.U32 UR10, UR10, 0x4, URZ ;
        /*9550*/                   UMOV UR10, URZ ;
        /*9850*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R6+0x800], desc[UR10][R16.64] ;
        /*9890*/                   UMOV UR10, UR8 ;
        /*9910*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x2800], desc[UR12][R44.64] ;
        /*9970*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR0+0xc00], desc[UR1][R12.64] ;
        /*9990*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x3000], desc[UR12][R44.64+0x20] ;
        /*99b0*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR0+0x1000], desc[UR1][R14.64] ;
        /*99c0*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x3800], desc[UR12][R44.64+0x40] ;
        /*99e0*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR0+0x1400], desc[UR1][R18.64] ;
        /*99f0*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x4000], desc[UR12][R44.64+0x60] ;
        /*9a10*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR0+0x1800], desc[UR1][R6.64] ;
        /*9a40*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x4800], desc[UR12][R44.64+0x80] ;
        /*9ad0*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR0+0x1c00], desc[UR1][R10.64] ;
        /*9af0*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x5000], desc[UR12][R44.64+0xa0] ;
        /*9b40*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR0+0x2000], desc[UR1][R12.64] ;
        /*9b70*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x5800], desc[UR12][R44.64+0xc0] ;
"""
# ptxas 13.4.59 (Triton's ``ptxas-blackwell``) on the same PTX, which runs
# correctly: the same fourteen packets in the same forms, the split ones
# naming UR10 (the shared base, ``UMOV UR10, UR8``) and UR11 (the policy
# word, ``UMOV / ULOP3 / USHF UR11``) -- every register written.
_WY_PTXAS = """
        /*0070*/                   S2UR UR8, SR_CgaCtaId ;
        /*91f0*/                   LDCU.64 UR12, c[0x0][0x358] ;
        /*9220*/                   UMOV UR10, 0xf0 ;
        /*9510*/                   USHF.R.U32 UR10, UR10, 0x4, URZ ;
        /*9520*/                   UMOV UR11, 0x140 ;
        /*9530*/                   ULOP3.LUT UR11, UR11, 0xf, UR10, 0xf8, !UPT ;
        /*9540*/                   USHF.L.U32 UR11, UR11, 0x14, URZ ;
        /*9550*/                   UMOV UR10, URZ ;
        /*9850*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R6+0x800], desc[UR10][R16.64] ;
        /*9890*/                   UMOV UR10, UR8 ;
        /*9910*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x2800], desc[UR12][R44.64] ;
        /*9970*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR10+0xc00], desc[UR11][R12.64] ;
        /*9990*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x3000], desc[UR12][R44.64+0x20] ;
        /*99b0*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR10+0x1000], desc[UR11][R14.64] ;
        /*99c0*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x3800], desc[UR12][R44.64+0x40] ;
        /*99e0*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR10+0x1400], desc[UR11][R18.64] ;
        /*99f0*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x4000], desc[UR12][R44.64+0x60] ;
        /*9a10*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR10+0x1800], desc[UR11][R6.64] ;
        /*9a40*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x4800], desc[UR12][R44.64+0x80] ;
        /*9ad0*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR10+0x1c00], desc[UR11][R10.64] ;
        /*9af0*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x5000], desc[UR12][R44.64+0xa0] ;
        /*9b40*/              @!P3 LDGSTS.E.BYPASS.LTC128B.128 [R42+UR10+0x2000], desc[UR11][R12.64] ;
        /*9b70*/                   LDGSTS.E.BYPASS.LTC128B.128 [R43+0x5800], desc[UR12][R44.64+0xc0] ;
"""
_WY_BROKEN_FIRST = "LDGSTS.E.BYPASS.LTC128B.128 [R42+UR0+0xc00], desc[UR1][R12.64]"
_WY_CORRECT_FIRST = "LDGSTS.E.BYPASS.LTC128B.128 [R42+UR10+0xc00], desc[UR11][R12.64]"
# The indexer decode's hinted kernel under the DSL's assembler (nvdisasm
# -c): every packet's shared address is a vector register plus an
# immediate and the descriptor's register is loaded.
_DECODE_OK = """
        /*0080*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*02c0*/                   LDGSTS.E.BYPASS.128 [R13], desc[UR4][R6.64] ;
        /*0300*/                   LDGSTS.E.BYPASS.128 [R15+0x200], desc[UR4][R6.64+0x200] ;
        /*0110*/                   LDG.E.128 R36, desc[UR4][R80.64] ;
        /*0120*/                   LDGDEPBAR ;
        /*0130*/                   DEPBAR.LE SB0, 0x0 ;
"""


def _line(text: str, address: int = 0x10) -> str:
    return f"        /*{address:04x}*/                   {text} ;\n"


def test_instruction_lines_drop_predicates_and_encodings() -> None:
    texts = sass_check.instructions(_WY_DSL)
    assert texts[:3] == [
        "S2UR UR8, SR_CgaCtaId",
        "LDCU.64 UR12, c[0x0][0x358]",
        "UMOV UR10, 0xf0",
    ]
    assert texts[8] == _WY_BROKEN_FIRST
    assert sass_check.instructions(_DECODE_OK)[-2:] == [
        "LDGDEPBAR",
        "DEPBAR.LE SB0, 0x0",
    ]
    assert sass_check.instructions("\t.target\tsm_100a\n// comment\n") == []
    # Functions are the listing's ``.text`` sections; a header-less excerpt
    # is one function.
    assert sass_check.functions(_DECODE_OK) == [sass_check.instructions(_DECODE_OK)]
    two = (
        '\t.section\t.text.kernel_a,"ax",@progbits\n'
        + _line("UMOV UR4, 0x1")
        + '\t.section\t.text.kernel_b,"ax",@progbits\n'
        + _line("UMOV UR6, 0x2")
    )
    assert sass_check.functions(two) == [["UMOV UR4, 0x1"], ["UMOV UR6, 0x2"]]


def test_uniform_register_destinations() -> None:
    written = sass_check.written_uniform_registers(sass_check.instructions(_WY_PTXAS))
    assert written == {"URZ", "UR8", "UR10", "UR11", "UR12", "UR13"}
    # A 64-bit or wide destination writes the pair; the register after
    # ``R2UR``'s completion predicate is its destination; a predicate
    # compare writes no uniform register; stores and the LDGSTS themselves
    # write none.
    assert sass_check.written_uniform_registers(
        [
            "UIMAD.WIDE.U32 UR4, UR6, 0x4, UR8",
            "R2UR P1, UR10, R4",
            "R2UR.OR P1, UR11, R5",
            "UISETP.GE.AND UP0, UPT, UR14, UR15, UPT",
            "STG.E [R2.64+UR16], R5",
            "LDGSTS.E.BYPASS.128 [R13+UR18], desc[UR20][R6.64]",
            "UIADD3 UR22, UP0, UR22, UR6, URZ",
        ]
    ) == {"URZ", "UR4", "UR5", "UR10", "UR11", "UR22"}


def test_the_defect_is_a_uniform_register_the_kernel_never_writes() -> None:
    # The DSL's listing: the first split packet reads UR0 and UR1, which no
    # instruction writes.  ptxas 13.4.59's listing of the same PTX names
    # written registers on every LDGSTS and passes.
    found = sass_check.unwritten_uniform_register_read(_WY_DSL)
    assert found is not None and found.startswith(_WY_BROKEN_FIRST)
    assert found.endswith("reads UR0, UR1, which no instruction of the kernel writes")
    assert sass_check.unwritten_uniform_register_read(_WY_PTXAS) is None
    assert sass_check.unwritten_uniform_register_read(_DECODE_OK) is None
    # The dropped fields on a packet whose shared address is ``[R + imm]``:
    # the descriptor's register alone is unwritten, and the rule refuses it
    # (no shared-address form would).
    dropped = _line("LDGSTS.E.BYPASS.128 [R13+0x200], desc[UR1][R6.64]")
    assert sass_check.unwritten_uniform_register_read(_DECODE_OK + dropped) == (
        "LDGSTS.E.BYPASS.128 [R13+0x200], desc[UR1][R6.64] reads UR1, which no "
        "instruction of the kernel writes"
    )
    assert sass_check.uniform_shared_address_beside_descriptor(dropped) is None
    # Written in another function does not count: each function is judged
    # on its own instructions.
    other = '\t.section\t.text.other,"ax",@progbits\n' + _line("UMOV UR1, 0x1")
    own = '\t.section\t.text.kernel,"ax",@progbits\n' + dropped
    assert sass_check.unwritten_uniform_register_read(other + own) is not None
    assert (
        sass_check.unwritten_uniform_register_read(_line("UMOV UR1, 0x1") + dropped)
        is None
    )
    # The zero register needs no writer.
    assert (
        sass_check.unwritten_uniform_register_read(
            _line("LDGSTS.E.BYPASS.128 [R13+URZ], desc[UR4][R6.64]")
            + _line("LDCU.64 UR4, c[0x0][0x358]")
        )
        is None
    )
    assert sass_check.unwritten_uniform_register_read("") is None


def test_the_form_condition_is_conservative_and_documented_as_such() -> None:
    # The split shared address beside a descriptor is the form the
    # misencoding took; ptxas 13.4.59 emits it correctly encoded for the
    # same PTX, and the form condition flags that listing too (the price,
    # until the DSL's assembler is validated on the form, is the hint on
    # kernels whose shared base the assembler keeps uniform).
    found = sass_check.uniform_shared_address_beside_descriptor(_WY_PTXAS)
    assert found is not None and found.startswith(_WY_CORRECT_FIRST)
    assert "refused conservatively" in found
    found = sass_check.uniform_shared_address_beside_descriptor(_WY_DSL)
    assert found is not None and found.startswith(_WY_BROKEN_FIRST)
    assert sass_check.uniform_shared_address_beside_descriptor(_DECODE_OK) is None
    # A uniform register in the shared address without a descriptor is a
    # plain packet's legal form (pre-descriptor architectures).
    assert (
        sass_check.uniform_shared_address_beside_descriptor(
            _line("LDGSTS.E.BYPASS.128 [R2+UR4+0x400], [R6.64]")
        )
        is None
    )
    # Only LDGSTS is judged: a hinted LDG with a descriptor is fine.
    assert (
        sass_check.uniform_shared_address_beside_descriptor(
            _line("LDG.E.128 R36, desc[UR4][R80.64+UR5]")
        )
        is None
    )
    assert sass_check.uniform_shared_address_beside_descriptor("") is None


def test_the_check_reports_the_defect_first_then_the_form() -> None:
    assert sass_check.hinted_cp_async_misencoding(_DECODE_OK) is None
    found = sass_check.hinted_cp_async_misencoding(_WY_DSL)
    assert found is not None and "which no instruction of the kernel writes" in found
    assert found.startswith(_WY_BROKEN_FIRST)
    found = sass_check.hinted_cp_async_misencoding(_WY_PTXAS)
    assert found is not None and "refused conservatively" in found
    assert found.startswith(_WY_CORRECT_FIRST)


def test_misencoding_names_its_check_and_rejects_unknown_checks() -> None:
    assert sass_check.misencoding(_DECODE_OK, [MMA_DAG_HINTED_CP_ASYNC_CHECK]) is None
    assert MMA_DAG_HINTED_CP_ASYNC_CHECK == sass_check.HINTED_CP_ASYNC_CHECK
    found = sass_check.misencoding(_WY_DSL, [sass_check.HINTED_CP_ASYNC_CHECK])
    assert found is not None and found.startswith("hinted_cp_async: LDGSTS")
    assert sass_check.misencoding(_DECODE_OK, ["no_such_check"]) == (
        "no_such_check: unknown SASS check 'no_such_check'"
    )


def _elf(payload: bytes) -> bytes:
    """A minimal ELF64 image: the header, ``payload``, then a one-entry
    section header table (which ends the image)."""
    body = payload
    shoff = 64 + len(body)
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    struct.pack_into("<QQ", header, 0x20, 0, shoff)
    struct.pack_into("<HHHH", header, 0x36, 0, 0, 64, 1)
    return bytes(header) + body + bytes(64)


_PRODUCER = b"Cuda compilation tools, release 13.3, V13.3.27"


def test_elf_images_come_out_of_a_fat_binary_sized_by_their_headers() -> None:
    first = _elf(b"first cubin " + _PRODUCER)
    second = _elf(b"second, longer cubin payload")
    assert sass_check.elf_images(first) == [first]
    fatbin = (
        b"\x50\xed\x55\xba"
        + bytes(12)
        + bytes(48)  # an entry header
        + first
        + bytes(16)  # padding between entries
        + bytes(48)
        + second
        + bytes(8)
    )
    assert sass_check.elf_images(fatbin) == [first, second]
    assert sass_check.elf_images(b"neither an ELF nor a fat binary") == []
    # A truncated image is clamped to the blob.
    cut = fatbin[: len(fatbin) - len(second) // 2 - 8]
    images = sass_check.elf_images(cut)
    assert images[0] == first and images[1] == second[: len(images[1])]
    # The producer a cubin names in its ``.note.nv.tkinfo``.
    assert sass_check.assembler(first) == _PRODUCER.decode()
    assert sass_check.assembler(second) is None


def test_a_global_that_cannot_be_read_fails_the_search_for_cubins() -> None:
    def module(*attributes: object) -> SimpleNamespace:
        globals_ = [
            SimpleNamespace(name="llvm.mlir.global", attributes=a) for a in attributes
        ]
        return SimpleNamespace(
            operation=SimpleNamespace(walk=lambda visit: [visit(g) for g in globals_])
        )

    cubin = _elf(_PRODUCER)
    with ir.Context():  # pyrefly: ignore[missing-attribute]
        value = ir.StringAttr.get(cubin)  # pyrefly: ignore[missing-attribute]
    readable = {"value": value}
    assert sass_check._cubin_blobs(module(readable, {})) == [cubin]
    with pytest.raises(RuntimeError, match="TypeError: "):
        sass_check._cubin_blobs(module(readable, None))


def test_verify_compiled_fails_closed() -> None:
    compiled = SimpleNamespace(ir_module=object())
    checks = (sass_check.HINTED_CP_ASYNC_CHECK,)
    cubin = _elf(_PRODUCER)
    with (
        patch.object(sass_check, "_cubin_blobs", return_value=[cubin]),
        patch.object(sass_check, "disassemble", return_value=_DECODE_OK),
    ):
        sass_check.verify_compiled(compiled, checks, "k")
        sass_check.verify_compiled(compiled, (), "k")
    # The refusal quotes the instruction and names the assembler.
    with (
        patch.object(sass_check, "_cubin_blobs", return_value=[cubin]),
        patch.object(sass_check, "disassemble", return_value=_WY_DSL),
        pytest.raises(
            exc.CuteSassCheckFailed,
            match=r"\[R42\+UR0\+0xc00\].*release 13\.3, V13\.3\.27",
        ),
    ):
        sass_check.verify_compiled(compiled, checks, "k")
    with (
        patch.object(sass_check, "_cubin_blobs", return_value=[b"cubin"]),
        patch.object(sass_check, "disassemble", return_value=_WY_PTXAS),
        pytest.raises(
            exc.CuteSassCheckFailed,
            match=r"refused conservatively.*an assembler the cubin does not name",
        ),
    ):
        sass_check.verify_compiled(compiled, checks, "k")
    # Two cubins: the second one's defect fails the kernel too.
    with (
        patch.object(sass_check, "_cubin_blobs", return_value=[b"a", b"b"]),
        patch.object(sass_check, "disassemble", side_effect=[_DECODE_OK, _WY_DSL]),
        pytest.raises(exc.CuteSassCheckFailed, match="hinted_cp_async"),
    ):
        sass_check.verify_compiled(compiled, checks, "k")
    # No cubin, an unreadable module, a failing disassembler: refused.
    with (
        patch.object(sass_check, "_cubin_blobs", return_value=[]),
        pytest.raises(exc.CuteSassCheckFailed, match="holds no cubin"),
    ):
        sass_check.verify_compiled(compiled, checks, "k")
    with (
        patch.object(sass_check, "_cubin_blobs", side_effect=RuntimeError("walk")),
        pytest.raises(exc.CuteSassCheckFailed, match="could not read the cubin: walk"),
    ):
        sass_check.verify_compiled(compiled, checks, "k")
    with (
        patch.object(sass_check, "_cubin_blobs", return_value=[b"cubin"]),
        patch.object(
            sass_check, "disassemble", side_effect=FileNotFoundError("nvdisasm")
        ),
        pytest.raises(exc.CuteSassCheckFailed, match="could not disassemble"),
    ):
        sass_check.verify_compiled(compiled, checks, "k")
    # The refusal's text must not read as a device fault: the autotuner
    # treats those as unrecoverable and restarts its worker.
    from helion.autotuner.logger import match_unrecoverable_runtime_error

    error = exc.CuteSassCheckFailed("k", "hinted_cp_async", "x")
    assert not match_unrecoverable_runtime_error(error)
    for listing in (_WY_DSL, _WY_PTXAS):
        found = sass_check.misencoding(listing, checks)
        assert found is not None
        assert not match_unrecoverable_runtime_error(
            exc.CuteSassCheckFailed(
                "k", "hinted_cp_async", f"{found} (assembled by {_PRODUCER.decode()})"
            )
        )


# The entry code of one kernel at two configs, assembled by the 13.4.59 of
# cutlass-dsl 4.8.1 at -O3 (the kernel of ``cute-ptxas-o3-tile-loop-miscompile``
# in KNOWN_GAPS.md), as ``nvdisasm -c -plr -lrm narrow`` prints it, without
# some of the instructions and the columns right of the general registers.  In
# both a register pair that the program never sets is live from the start.
_EARLY_INDEX = """
	.section	.text.k,"ax",@progbits
                                                              // |  # 0123456789012345678901234567890123456789012345  |
        /*0000*/                   LDC R1, c[0x0][0x37c] ;    // |  4  ^            :                 ::              |
        /*0020*/                   LOP3.LUT R30, R14, 0x1f, RZ, 0xc0, !PT ; // |  7  :            v     ::        ^ ::              |
        /*0070*/                   S2R R2, SR_TID.X ;         // | 10  :^           :   : ::        ::::              |
        /*00e0*/              @!P1 VIADD R0, R0, 0x8 ;        // | 12 x:            : ::: ::        ::::              |
        /*0150*/                   IMAD.WIDE.U32 R16, R14, 0x4, R16 ; // | 14 ::            v xx: ::::      ::::              |
        /*0160*/                   S2R R14, SR_TID.X ;        // | 14 ::            ^ ::: ::::      ::::              |
"""
_INDEX_IN_ORDER = """
	.section	.text.k,"ax",@progbits
                                                              // |  # 012345678901234567890123456789012345678901234567890123  |
        /*0000*/                   LDC R1, c[0x0][0x37c] ;    // |  3  ^                                    ::                |
        /*0010*/                   S2R R9, SR_TID.X ;         // |  4  :       ^                            ::                |
        /*00f0*/                   LOP3.LUT R0, R9.reuse, 0x1f, RZ, 0xc0, !PT ; // | 12 ^:       v::   :::::                  ::                |
        /*0140*/                   IMAD.WIDE.U32 R10, R9.reuse, 0x4, R10 ; // | 12  :       vxx   :::::                  :::               |
"""


def test_a_use_of_a_thread_index_ahead_of_its_load_is_found() -> None:
    found = sass_check.early_special_register_use(_EARLY_INDEX)
    assert found == (
        "LOP3.LUT R30, R14, 0x1f, RZ, 0xc0, !PT uses R14 ahead of S2R R14, SR_TID.X"
    )
    assert sass_check.early_special_register_use(_INDEX_IN_ORDER) is None
    # Each function is read apart from the one ahead of it.
    assert (
        sass_check.early_special_register_use(_INDEX_IN_ORDER + _EARLY_INDEX) == found
    )


def _listing(*rows: str) -> str:
    """A listing of one function from ``instruction|marks of R0 to R2``."""
    listing = ['\t.section\t.text.k,"ax",@progbits', "    // |  # 012  |"]
    for offset, row in enumerate(rows):
        text, marks = row.split("|")
        where = "" if text.startswith(".L") else f"        /*{16 * offset:04x}*/  "
        listing.append(f"{where}{text}  // |  3 {marks:3}  |")
    return "\n".join(listing)


@pytest.mark.parametrize(
    "rows",
    [
        # An undefined value saved around a spill, or half of one merged.
        ("STL [R1+0x8], R2 ;|  v", "S2R R2, SR_TID.X ;|  ^"),
        ("PRMT R0, R0, 0x7610, R2 ;|x v", "S2R R2, SR_TID.X ;|  ^"),
        # The register had another value in between, or takes one there.
        ("MOV R0, R2 ;|^ v", "MOV R2, R0 ;|v ^", "S2R R2, SR_TID.X ;|: ^"),
        ("IADD3 R2, R2, 0x1, RZ ;|  x", "S2R R2, SR_TID.X ;|  ^"),
        ("LDC R2, c[0x0][0x37c] ;|  ^", "S2R R2, SR_TID.X ;|  ^"),
        # A register that no S2R loads.
        ("MOV R0, R2 ;|^ v", "LDC R2, c[0x0][0x37c] ;|: ^"),
    ],
    ids=["spill", "half", "reassigned", "updated", "unused", "constant"],
)
def test_an_unassigned_register_alone_is_no_finding(rows: tuple[str, ...]) -> None:
    assert sass_check.early_special_register_use(_listing(*rows)) is None


def test_the_search_ends_at_the_first_label() -> None:
    """The block that assigns R2 runs first here, although it stands below."""
    rows = (
        "BRA `(.L_x_1) ;|",
        ".L_x_0:|  :",
        "MOV R0, R2 ;|^ v",
        "EXIT ;|",
        ".L_x_1:|",
        "S2R R2, SR_TID.X ;|  ^",
        "BRA `(.L_x_0) ;|  :",
    )
    assert sass_check.early_special_register_use(_listing(*rows)) is None
    entry = tuple(row for row in rows if not row.startswith(".L"))
    assert sass_check.early_special_register_use(_listing(*entry)) == (
        "MOV R0, R2 uses R2 ahead of S2R R2, SR_TID.X"
    )


def _code(*instructions: tuple[int, int, int, int, int]) -> bytes:
    """Instructions of (opcode, destination, first, second, third operand)."""
    return b"".join(
        struct.pack("<QQ", op | d << 16 | a << 24 | b << 32, c)
        for op, d, a, b, c in instructions
    )


_RZ = 255
_S2R_R19 = (0x919, 19, _RZ, 0, 0)


@pytest.mark.parametrize(
    ("instructions", "suspect"),
    [
        # IMAD R0, R0, 4, R19 and ISETP on R19 ahead of the load.
        ([(0x824, 0, 0, 4, 19), _S2R_R19], True),
        ([(0x80C, 0, 19, 0x1F, _RZ), _S2R_R19], True),
        ([_S2R_R19, (0x824, 0, 0, 4, 19)], False),
        # UMOV UR19 writes no R19, and neither does R2UR.
        ([(0x882, 19, 0, 0, 0), (0x824, 0, 0, 4, 19), _S2R_R19], True),
        ([(0x2CA, 19, 5, 0, 0), (0x824, 0, 0, 4, 19), _S2R_R19], True),
        # MOV R19 does; its value was used there.
        ([(0x202, 19, 0, 5, 0), (0x824, 0, 0, 4, 19), _S2R_R19], False),
        # The second operand 19 is a constant, then a register.
        ([(0x810, 0, 5, 19, _RZ), _S2R_R19], False),
        ([(0x210, 0, 5, 19, _RZ), _S2R_R19], True),
        # IMAD.WIDE reads the pair R18 and R19, a 128-bit STG R16 to R19, and
        # so may an operation that the filter does not know.
        ([(0x825, 4, 2, 4, 18), _S2R_R19], True),
        ([(0x986, 0, 2, 16, 0), _S2R_R19], True),
        ([(0x23F, 0, 16, 40, 44), _S2R_R19], True),
        ([(0x810, 0, 16, 4, _RZ), _S2R_R19], False),
        # PLOP3 and BSSY keep something else in the byte of the destination.
        ([(0x81C, 19, 0, 0, 0), (0x812, 30, 19, 0x1F, _RZ), _S2R_R19], True),
        ([(0x945, 19, 0, 0, 0), (0x812, 30, 19, 0x1F, _RZ), _S2R_R19], True),
        # That of a 256-bit STG holds its second source.
        ([(0x97F, 16, 2, 4, 4), _S2R_R19], True),
        # STSM and BAR name one there in forms where arithmetic has a constant.
        ([(0x844, 0, 14, 16, 0), _S2R_R19], True),
        ([(0x51D, 0, 0, 19, 0), _S2R_R19], True),
        # A constant load and NOP name no R0 in their zeros; ISETP writes none.
        ([(0xB82, 1, _RZ, 0, 0), (0x918, 0, 0, 0, 0), (0x919, 0, _RZ, 0, 0)], False),
        ([(0x80C, 0, 0, 0x1F, _RZ), (0x919, 0, _RZ, 0, 0)], True),
    ],
)
def test_the_bytes_tell_most_kernels_need_no_disassembler(
    instructions: list[tuple[int, int, int, int, int]], suspect: bool
) -> None:
    assert sass_check.may_use_special_register_early(_code(*instructions)) is suspect


def _cubin(code: bytes) -> bytes:
    """An ELF image of one function: a name table and its ``.text`` section."""
    names = b"\0.text.k\0"
    section = struct.Struct("<IIQQQQIIQQ")
    header = struct.pack(
        "<4s28xQQ4x6H", b"\x7fELF", 0, 64, 64, 0, 0, section.size, 2, 0
    )
    body = 64 + 2 * section.size
    table = section.pack(0, 3, 0, 0, body, len(names), 0, 0, 1, 0)
    table += section.pack(1, 1, 0, 0, body + len(names), len(code), 0, 0, 1, 0)
    return header + table + names + code


def test_every_kernel_is_held_to_the_order_of_its_special_registers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    compiled = SimpleNamespace(ir_module=object())
    suspect = _cubin(_code((0x824, 0, 0, 4, 19), _S2R_R19))
    ordered = _cubin(_code(_S2R_R19, (0x824, 0, 0, 4, 19)))

    def verify(cubin: bytes, disassemble: MagicMock) -> bool:
        with (
            patch.object(sass_check, "_cubin_blobs", return_value=[cubin]),
            patch.object(sass_check, "disassemble", disassemble),
        ):
            return sass_check.verify_compiled(compiled, (), "k")

    with pytest.raises(
        exc.CuteSassCheckFailed, match=r"order refused kernel 'k'.*R14 ahead of S2R"
    ):
        verify(suspect, MagicMock(return_value=_EARLY_INDEX))
    assert verify(suspect, MagicMock(return_value=_INDEX_IN_ORDER))
    never = MagicMock(side_effect=AssertionError("disassembled"))
    assert verify(ordered, never)
    # A kernel that cannot be judged launches, as it declared no check, and
    # the first one is reported.
    monkeypatch.setattr(sass_check, "_UNJUDGED_WARNED", False)
    with caplog.at_level(logging.INFO, logger=sass_check.__name__):
        assert not verify(suspect, MagicMock(side_effect=FileNotFoundError("none")))
        assert not verify(suspect, MagicMock(side_effect=RuntimeError("count")))
        # A listing without the life ranges says nothing either.
        plain = _EARLY_INDEX.replace("// |", "")
        for listing in ("", plain):
            assert not verify(suspect, MagicMock(return_value=listing))
    (record,) = caplog.records
    assert "kernel k may use a thread index" in record.getMessage()
    assert "could not be checked: none." in record.getMessage()
    for blobs in ({"side_effect": RuntimeError("walk")}, {"return_value": []}):
        with patch.object(sass_check, "_cubin_blobs", **blobs):
            assert not sass_check.verify_compiled(compiled, (), "k")
    # Any other failure to find the cubin is a defect of the search for it.
    with (
        patch.object(sass_check, "_cubin_blobs", side_effect=TypeError("walk")),
        pytest.raises(TypeError, match="walk"),
    ):
        sass_check.verify_compiled(compiled, (), "k")


def test_a_kernel_that_could_not_be_judged_is_checked_when_it_is_reloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    context, parse = ir.Context, ir.Module.parse  # pyrefly: ignore[missing-attribute]
    with context():
        module = parse("module {}")
    compiled = MagicMock(ir_module=module, function_name="k", has_gpu_module=True)
    compiles = MagicMock(return_value=compiled)
    suspect = _cubin(_code((0x824, 0, 0, 4, 19), _S2R_R19))
    monkeypatch.setenv("CUTE_DSL_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(compile_cache, "compile_with_options", compiles)
    monkeypatch.setattr(sass_check, "_cubin_blobs", lambda _: [suspect])
    launcher = compile_cache.CompiledCuteLauncher
    monkeypatch.setattr(
        launcher, "_jit_cuda_dialect_function", lambda *_, **__: compiled
    )

    def start(disassemble: MagicMock) -> tuple[int, int]:
        """The compiles and launches after a new process called the kernel."""
        monkeypatch.setattr(sass_check, "disassemble", disassemble)
        launcher(object(), None, cache_key="key", kernel_name="k")()
        return compiles.call_count, compiled.call_count

    # Without a disassembler the kernel launches, from the disk cache as well.
    missing = MagicMock(side_effect=FileNotFoundError("nvdisasm"))
    assert start(missing) == (1, 1)
    assert start(missing) == (1, 2)
    # With one, a hit does not get past the check, and neither does the kernel
    # compiled in its place.
    with pytest.raises(exc.CuteSassCheckFailed, match="uses R14 ahead of"):
        start(MagicMock(return_value=_EARLY_INDEX))
    assert (compiles.call_count, compiled.call_count) == (2, 2)
    # A module that passes is stored as verified, and not checked again.
    assert start(MagicMock(return_value=_INDEX_IN_ORDER)) == (2, 3)
    never = MagicMock(side_effect=AssertionError("disassembled"))
    assert start(never) == (2, 4)


def test_disassemble_needs_the_disassembler() -> None:
    with (
        patch.object(cutedsl_compat, "nvdisasm_path", return_value=None),
        pytest.raises(FileNotFoundError),
    ):
        sass_check.disassemble(b"\x7fELF")
    # The availability gate the normalizer and the seeds consult is the
    # same probe.
    with patch.object(cutedsl_compat, "nvdisasm_path", return_value=None):
        assert not cutedsl_compat.hinted_cp_async_available()
    with patch.object(cutedsl_compat, "nvdisasm_path", return_value="/x/nvdisasm"):
        assert cutedsl_compat.hinted_cp_async_available()


def test_the_bundled_nvdisasm_is_found() -> None:
    # Helion's cute extra installs the nvidia-cuda-nvdisasm wheel; where it is
    # installed its binary is the first candidate (the environment this
    # repository tests the cute backend in), whether or not it runs: on the
    # aarch64 GB300 hosts it dies at startup, and the checks take the next
    # candidate that runs or have no disassembler.  (The DSL is installed:
    # the module imports it.)  A system toolkit binary must not hide a
    # missing package dependency.
    dist = importlib.metadata.distribution("nvidia-cuda-nvdisasm")
    assert dist.version
    shipped = {
        str(dist.locate_file(entry))
        for entry in dist.files or ()
        if entry.name == "nvdisasm"
    }
    first = cutedsl_compat._nvdisasm_candidates()[0]
    assert first in shipped
    # Where it runs (CI), the checks accept it: a version banner they could
    # not read would turn every SASS check off there, and the tests that read
    # SASS would skip.  (Asked for real: one child process.)
    failure = cutedsl_compat._nvdisasm_failure(first)
    assert failure is None or not failure.startswith(
        (f"{first} is from CUDA", f"{first} --version names no CUDA release")
    ), failure


def _banner(release: str) -> bytes:
    """``nvdisasm --version`` of the CUDA toolkit ``release`` (as 13.0's)."""
    return (
        "nvdisasm: NVIDIA (R) CUDA disassembler\n"
        "Copyright (c) 2005-2025 NVIDIA Corporation\n"
        f"Cuda compilation tools, release {release}, V{release}.85\n"
    ).encode()


def _version_of(
    kind: str, args: list[str], **kwargs: object
) -> subprocess.CompletedProcess:
    """What the ``--version`` of a stand-in of ``kind`` does: ``runs``
    answers as CUDA 13.0's, ``crashes`` dies as the aarch64 wheel's binary
    does on the GB300 hosts, ``hangs`` never answers, ``broken`` cannot be
    started, ``old`` answers as CUDA 12.8's (which cannot decode an SM103
    cubin), ``other`` answers as no CUDA tool does.  No child is started: a
    real child's start and reaping take the host's time
    (``test_cute_mma_dag.py``'s crashing stand-in says why)."""
    tool, flag = args
    assert flag == "--version" and kwargs["check"] is False
    assert kwargs["timeout"] == cutedsl_compat._NVDISASM_PROBE_TIMEOUT_S
    if kind == "hangs":
        raise subprocess.TimeoutExpired(args, cutedsl_compat._NVDISASM_PROBE_TIMEOUT_S)
    if kind == "broken":
        raise PermissionError(13, "Permission denied", tool)
    if kind == "crashes":
        return subprocess.CompletedProcess(args, -11, b"", b"")
    stdout = {"runs": _banner("13.0"), "old": _banner("12.8"), "other": b"v2.1\n"}
    return subprocess.CompletedProcess(args, 0, stdout[kind], b"")


class _StandIns:
    """Stand-in ``nvdisasm`` files where the lookup searches: the wheel's
    (``importlib.metadata`` finds a stand-in distribution), a directory on
    ``PATH``, and the ``bin`` directories of ``CUDA_HOME`` and
    ``CUDA_PATH``; none of them is set until a test installs there."""

    def __init__(self, root: Path, env: pytest.MonkeyPatch) -> None:
        self.root = root
        self.env = env
        self.wheel: Path | None = None
        # Each stand-in's kind, by its real path: the path of a test's
        # temporary directory may name a kind anywhere above it.
        self.kinds: dict[str, str] = {}
        env.setenv("PATH", str(root / "nothing"))
        env.delenv("CUDA_HOME", raising=False)
        env.delenv("CUDA_PATH", raising=False)

    def install(self, place: str, kind: str) -> str:
        """A binary of ``kind`` (``_version_of``) at ``place``: "wheel",
        "PATH", "CUDA_HOME" or "CUDA_PATH"."""
        home = self.root / place / kind
        bin_dir = home / ("nvidia/cu13/bin" if place == "wheel" else "bin")
        bin_dir.mkdir(parents=True)
        binary = bin_dir / "nvdisasm"
        binary.write_text("#!/bin/sh\nexit 1\n")
        binary.chmod(0o755)
        self.kinds[os.path.realpath(binary)] = kind
        if place == "wheel":
            self.wheel = home
        elif place == "PATH":
            self.env.setenv("PATH", str(bin_dir))
        else:
            self.env.setenv(place, str(home))
        return str(binary)

    def run(self, args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        """``subprocess.run`` for the stand-ins' ``--version``."""
        return _version_of(self.kinds[os.path.realpath(args[0])], args, **kwargs)

    def distribution(self, name: str) -> object:
        """``importlib.metadata.distribution`` with the stand-in wheel."""
        if name != "nvidia-cuda-nvdisasm":
            return _distribution(name)
        site = self.wheel
        if site is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return SimpleNamespace(
            files=[PurePosixPath("nvidia/cu13/bin/nvdisasm")],
            locate_file=lambda entry: site / entry,
        )


_distribution = importlib.metadata.distribution


@pytest.fixture
def stand_ins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[_StandIns, MagicMock]]:
    """The stand-ins and the ``subprocess.run`` that answers for them; the
    probe's cache is empty before and after."""
    installed = _StandIns(tmp_path, monkeypatch)
    cutedsl_compat._probe_nvdisasm.cache_clear()
    try:
        with (
            patch.object(
                importlib.metadata, "distribution", side_effect=installed.distribution
            ),
            patch.object(subprocess, "run", side_effect=installed.run) as probe,
        ):
            yield installed, probe
    finally:
        cutedsl_compat._probe_nvdisasm.cache_clear()


def _probed(probe: MagicMock) -> list[str]:
    return [call.args[0][0] for call in probe.call_args_list]


def test_the_checks_take_the_first_installed_disassembler_that_runs(
    stand_ins: tuple[_StandIns, MagicMock],
) -> None:
    # The wheel's binary dies at startup and the one on PATH runs: the
    # checks disassemble with it, and hinted packets may render.  The one
    # under CUDA_HOME, which runs too, is not asked.
    installed, probe = stand_ins
    wheel = installed.install("wheel", "crashes")
    on_path = installed.install("PATH", "runs")
    installed.install("CUDA_HOME", "runs")
    assert cutedsl_compat.nvdisasm_path() == on_path
    assert cutedsl_compat.nvdisasm_unusable_reason() is None
    assert cutedsl_compat.hinted_cp_async_available()
    assert _probed(probe) == [wheel, on_path]
    # One probe of each per process: the answer is cached.
    assert cutedsl_compat.nvdisasm_path() == on_path
    assert probe.call_count == 2


def test_the_cuda_toolkit_disassemblers_come_last(
    stand_ins: tuple[_StandIns, MagicMock],
) -> None:
    # Nothing on PATH: CUDA_HOME's binary, which hangs, then CUDA_PATH's.
    installed, probe = stand_ins
    wheel = installed.install("wheel", "crashes")
    cuda_home = installed.install("CUDA_HOME", "hangs")
    cuda_path = installed.install("CUDA_PATH", "runs")
    assert cutedsl_compat.nvdisasm_path() == cuda_path
    assert _probed(probe) == [wheel, cuda_home, cuda_path]


def test_no_installed_disassembler_runs(
    stand_ins: tuple[_StandIns, MagicMock],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every candidate fails, each its own way: no disassembler, as without
    # one, and the reason gives each failure in the order they were tried.
    # CUDA_HOME's binary is the file on PATH under another name: tried once.
    installed, probe = stand_ins
    wheel = installed.install("wheel", "crashes")
    on_path = installed.install("PATH", "hangs")
    cuda_path = installed.install("CUDA_PATH", "broken")
    alias = tmp_path / "toolkit"
    alias.symlink_to(Path(on_path).parent.parent)
    monkeypatch.setenv("CUDA_HOME", str(alias))
    assert cutedsl_compat._nvdisasm_candidates() == [wheel, on_path, cuda_path]
    assert cutedsl_compat.nvdisasm_path() is None
    assert cutedsl_compat.nvdisasm_unusable_reason() == (
        f"{wheel} --version exits with status -11; "
        f"{on_path} --version does not answer within "
        f"{cutedsl_compat._NVDISASM_PROBE_TIMEOUT_S} s; "
        f"{cuda_path} does not start: [Errno 13] Permission denied: '{cuda_path}'"
    )
    assert not cutedsl_compat.hinted_cp_async_available()
    assert _probed(probe) == [wheel, on_path, cuda_path]


def test_a_disassembler_older_than_the_backends_cuda_is_passed_over(
    stand_ins: tuple[_StandIns, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The wheel's binary dies, the one on PATH is CUDA 12.8's (it answers
    # --version but cannot decode the SM103 cubins the DSL writes: taken,
    # it would have every hinted kernel refused at its launch), and the one
    # under CUDA_HOME is another program of that name: the checks take
    # CUDA_PATH's, a CUDA 13 one.
    installed, probe = stand_ins
    wheel = installed.install("wheel", "crashes")
    on_path = installed.install("PATH", "old")
    cuda_home = installed.install("CUDA_HOME", "other")
    cuda_path = installed.install("CUDA_PATH", "runs")
    assert cutedsl_compat.nvdisasm_path() == cuda_path
    assert _probed(probe) == [wheel, on_path, cuda_home, cuda_path]
    # Without it, none is left: no disassembler, and hinted packets render
    # plain, as where no candidate runs.
    cutedsl_compat._probe_nvdisasm.cache_clear()
    monkeypatch.delenv("CUDA_PATH")
    assert cutedsl_compat.nvdisasm_path() is None
    assert cutedsl_compat.nvdisasm_unusable_reason() == (
        f"{wheel} --version exits with status -11; "
        f"{on_path} is from CUDA 12.8, older than the CUDA "
        f"{cutedsl_compat.CUTE_MIN_CUDA_VERSION} the backend requires; "
        f"{cuda_home} --version names no CUDA release"
    )
    assert not cutedsl_compat.hinted_cp_async_available()


def test_no_disassembler_is_installed(stand_ins: tuple[_StandIns, MagicMock]) -> None:
    # No wheel, nothing on PATH, no CUDA toolkit: nothing to probe.
    _, probe = stand_ins
    assert cutedsl_compat._nvdisasm_candidates() == []
    assert cutedsl_compat.nvdisasm_unusable_reason() == "no nvdisasm binary"
    assert cutedsl_compat.nvdisasm_path() is None
    assert not cutedsl_compat.hinted_cp_async_available()
    assert not probe.called


def _skip_reason(skip_unless: Callable[[], None]) -> str | None:
    """The reason ``skip_unless`` skips with, or None when it lets the test
    run (a skip must not pass for a test that ran)."""
    try:
        skip_unless()
    except unittest.SkipTest as skip:
        return str(skip)
    return None


@pytest.mark.parametrize(
    "helion_disassembles", [True, False], ids=["checks-disassemble", "checks-cannot"]
)
@pytest.mark.parametrize("dsl_dumps", [True, False], ids=["dsl-dumps", "dsl-refuses"])
def test_a_sass_dump_of_the_dsl_is_gated_by_the_dsls_own_lookup(
    dsl_dumps: bool, helion_disassembles: bool
) -> None:
    # A test that has the DSL write the SASS (CUTE_DSL_KEEP=sass, in a child)
    # runs where the DSL's own lookup accepts a binary, whatever the SASS
    # checks have; a test that disassembles with the checks' binary runs
    # where that one runs, whatever the DSL would do.  The two differ on the
    # aarch64 GB300 hosts: the DSL takes the wheel's binary, which dies at
    # startup (and would refuse a CUDA 13.0 toolkit's as older than the
    # release it was built with), while the checks take the toolkit's.
    refusal = DSLUserCodeError(
        "nvdisasm at '/wheel/nvdisasm' reports an unknown version, which is"
        " not supported for SASS dumping."
    )
    checks_failure = "/wheel/nvdisasm --version exits with status -11"
    major, minor = cute_dsl_env._min_nvdisasm_version()
    with (
        patch.object(
            cute_dsl_env,
            "_find_nvdisasm_binary",
            return_value="/wheel/nvdisasm",
            side_effect=None if dsl_dumps else refusal,
        ) as dsl_lookup,
        patch.object(
            cutedsl_compat,
            "nvdisasm_unusable_reason",
            return_value=None if helion_disassembles else checks_failure,
        ) as checks_lookup,
    ):
        assert _skip_reason(skip_unless_cute_dsl_dumps_sass) == (
            None
            if dsl_dumps
            else "the CuTe DSL cannot dump SASS on this host (CUTE_DSL_KEEP=sass): "
            "nvdisasm at '/wheel/nvdisasm' reports an unknown version, which is "
            f"not supported for SASS dumping. It requires nvdisasm >= {major}.{minor}."
        )
        dsl_lookup.assert_called_once_with()
        checks_lookup.assert_not_called()
        assert _skip_reason(skip_unless_nvdisasm_runs) == (
            None
            if helion_disassembles
            else f"nvdisasm cannot run on this host: {checks_failure}"
        )
        checks_lookup.assert_called_once_with()
        dsl_lookup.assert_called_once_with()
