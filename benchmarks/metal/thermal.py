"""Read the campaign's NSProcessInfo.thermalState without building a trace dylib."""

from __future__ import annotations

import ctypes
from functools import cache
import time
from typing import Callable


class Unstable(RuntimeError):
    """Stop the sweep if clean measurements cannot be obtained."""


@cache
def _reader() -> Callable[[], int]:
    # Foundation exposes a process-wide singleton. Bind the two return types
    # separately: +processInfo returns an object; -thermalState an NSInteger.
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = ctypes.c_void_p
    lookup = ctypes.CFUNCTYPE(ptr, ctypes.c_char_p)
    get_class = lookup(("objc_getClass", objc))
    selector = lookup(("sel_registerName", objc))
    get_info = ctypes.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", objc))
    read = ctypes.CFUNCTYPE(ctypes.c_long, ptr, ptr)(("objc_msgSend", objc))
    info = get_info(get_class(b"NSProcessInfo"), selector(b"processInfo"))
    if not info:
        raise Unstable("NSProcessInfo unavailable")
    thermal_state = selector(b"thermalState")
    return lambda: read(info, thermal_state)


def state() -> str:
    value = _reader()()
    states = ("nominal", "fair", "serious", "critical")
    if not 0 <= value < len(states):
        raise Unstable("Unknown macOS thermal state")
    return states[value]


def wait_for_nominal(
    thermal: Callable[[], str], cap_s: float, step_s: float
) -> tuple[float, bool]:
    """Wait for nominal thermal pressure, without sleeping past the budget."""
    start = time.perf_counter()
    while True:
        nominal = thermal() == "nominal"
        waited = time.perf_counter() - start
        if nominal or waited >= cap_s:
            return waited, nominal
        time.sleep(min(step_s, cap_s - waited))


def cool_down(*, cap_s: float = 240.0, step_s: float = 10.0) -> float:
    """Wait for nominal pressure or fail without recording a hot measurement."""
    waited, nominal = wait_for_nominal(state, cap_s, step_s)
    if not nominal:
        raise Unstable(f"Thermal pressure did not return to nominal within {cap_s:g}s")
    return waited
