"""Helion's Gluon kernels compile without LLVM's SLP vectorizer on sm_100 and later
(interim, until Triton takes the switch per kernel).

SLP packs a tile's per-element compares into ``<N x i1>`` vectors, which NVPTX
keeps as bits in general registers and extracts lane by lane: an attention
step's masks cost 80 to 260 more SASS instructions.  Triton compiles every sm_80
kernel without SLP, but on later targets its ``make_llir`` decides the switch by
capability alone when it calls ``triton._C.libtriton.llvm.optimize_module``.
Importing this module (every Gluon kernel imports it through ``gluon_ops``)
registers a compiler stage hook that runs the LLVM stage of a Helion Gluon
kernel (entry ``_helion_*``) for sm_100 or later with that binding forcing
``disable_slp_vectorizer``; a ``make_llir`` that no longer optimizes through the
binding fails the compile, and a binding without the argument rejects the call.
Other kernels are unchanged; the hook adds this module's source hash to the
cache key of the kernels compiled after it in the process.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from triton._C.libtriton import ir  # pyrefly: ignore[missing-module-attribute]
from triton._C.libtriton import llvm  # pyrefly: ignore[missing-module-attribute]
from triton.backends.compiler import Language

from .stage_hooks import install

if TYPE_CHECKING:
    from collections.abc import Callable

# Compiled kernels are cached under a key that tracks this pass's source.
_KEY = "helion_gluon_slp_" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
# Device function names Helion generates (``DeviceFunction``'s ``_helion_<name>``).
_HELION_ENTRY = "_helion_"
_NO_SLP = threading.local()


def _optimize_module(
    mod: object, opt: object, *args: object, **kwargs: object
) -> object:
    if getattr(_NO_SLP, "active", False):
        kwargs["disable_slp_vectorizer"] = True
        _NO_SLP.applied = True
    return _optimize_module.wrapped(mod, opt, *args, **kwargs)  # pyrefly: ignore[missing-attribute]


if not hasattr(llvm.optimize_module, "wrapped"):  # (not again on a reload)
    _optimize_module.wrapped = llvm.optimize_module  # pyrefly: ignore[missing-attribute]
    llvm.optimize_module = _optimize_module  # pyrefly: ignore[bad-assignment]


def _without_slp(
    make_llir: Callable[[ir.module, object], object], src: ir.module, metadata: object
) -> object:
    if not src.get_entry_func_name().startswith(_HELION_ENTRY):
        return make_llir(src, metadata)
    _NO_SLP.active, _NO_SLP.applied = True, False
    try:
        result = make_llir(src, metadata)
    finally:
        _NO_SLP.active = False
    if not _NO_SLP.applied:
        raise RuntimeError(
            "helion: Triton's make_llir no longer calls "
            "triton._C.libtriton.llvm.optimize_module, so Gluon kernels would keep "
            "LLVM's SLP vectorizer (helion.runtime.triton.gluon_slp)"
        )
    return result


def _wrap_stages(stages: dict[str, Any], language: object, capability: object) -> None:
    if language == Language.GLUON and cast("int", capability) >= 100:
        make_llir = stages["llir"]
        stages["llir"] = lambda src, metadata: _without_slp(make_llir, src, metadata)


install(__name__, _KEY, _wrap_stages)
