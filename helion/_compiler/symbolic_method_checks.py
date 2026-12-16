"""Checks ahead of torch's symbolic methods that guard provenance does not see.

``ShapeEnv`` records with each guard the innermost frame outside torch's own
shape machinery (``uninteresting_files()``), and Helion tells a comparison
that the kernel's code makes from one that torch or the compiler makes by
that frame (``compile_environment._recorded_by_compiler``).  A function that
stands between a caller and, say, ``torch.SymBool.__bool__`` would be that
frame for every guard the method records: a test of a tunable in a helper
defined outside the kernel would read as the compiler's, and the kernel
would compile with the answer at the tunable's hint for every config.

``checked_first`` makes such go-betweens.  This file is registered with
torch's ``uninteresting_files()``, so the search for a guard's frame passes
over them to their caller, as if the method had been called directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch.fx.experimental.symbolic_shapes import uninteresting_files

if TYPE_CHECKING:
    from collections.abc import Callable


def checked_first(
    method: Callable[..., object], check: Callable[..., None]
) -> Callable[..., object]:
    """``method`` of a symbolic value behind ``check``, which is called with
    the method's arguments first: it raises to refuse them, and returns for
    the method to run."""

    def checked(*args: object) -> object:
        check(*args)
        return method(*args)

    # torch builds the set once and hands out the same object.
    uninteresting_files().add(checked.__code__.co_filename)
    return checked
