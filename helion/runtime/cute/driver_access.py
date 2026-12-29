"""Whether this process may ask the CUDA driver.

It may, but for a worker forked from a process that uses CUDA
(``compile_ahead``): a call into the driver there is answered with an error at best.
So such a worker takes the driver's functions out of the modules through which
Helion calls them, and what asks for a fact of a launch stops with an error of
Helion's own before the driver is entered.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING
from typing import NoReturn

import torch

from ... import exc

if TYPE_CHECKING:
    from collections.abc import Callable

_refused = False


def refuse_driver_queries() -> None:
    """From here on this process asks the driver nothing (never undone).

    Of PyTorch's own calls, the ones by which Helion's launches come to the driver:
    a switch to another device, the current stream as an object, and the two
    questions whether it captures a graph.
    """
    global _refused
    _refused = True
    for owner, function in (
        (torch.cuda, "_exchange_device"),
        (torch.cuda, "current_stream"),
        (torch.cuda, "is_current_stream_capturing"),
        (torch._C, "_cuda_isCurrentStreamCapturing"),
    ):
        setattr(owner, function, _refusal(function))
    for name in ("cuda.bindings.driver", "cuda.bindings.runtime"):
        module = importlib.import_module(name)
        for function, value in list(vars(module).items()):
            # (The classes, a stream's type for one, call nothing.)
            if (
                function.startswith("cu")
                and callable(value)
                and not isinstance(value, type)
            ):
                setattr(module, function, _refusal(function))


def _refusal(fact: str) -> Callable[..., NoReturn]:
    def refuse(*args: object, **kwargs: object) -> NoReturn:
        raise exc.BackendUnsupported(
            "cute", f"{fact} is the driver's to tell, which a forked worker cannot ask"
        )

    return refuse


def check_driver_access(fact: str) -> None:
    """Raise where this process must not ask the driver for ``fact``, ahead of what
    prepares the question."""
    if _refused:
        _refusal(fact)()
