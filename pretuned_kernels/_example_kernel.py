"""Pretuned CuTe entries for kernels that an example defines.

A kernel in ``examples/`` is written once, for every backend, and tuned online
(``@helion.kernel``).  ``pretuned_cute_kernel`` builds the pretuned entry of such
a kernel: the same function compiled for the CuTe backend, with the configs of
the entry's checked-in heuristic file at the inputs that were tuned and the
kernel's ordinary search at any other input.  The entry does not define the
kernel a second time.

``helion.aot_kernel`` does not build such an entry: the runtime looks for an AOT
kernel's heuristic file beside the file that defines the kernel's function, and
that file is the example.  The heuristic files here have the names and the
functions of an AOT heuristic all the same (``_helion_aot_<entry>_<device>_
<compute>.py`` beside the entry, with ``autotune_<entry>(*args)``), so
``pretuned_kernels/run.py`` reads the hardware of an entry from them as it does
for every other one; ``autotune_<entry>`` returns None for arguments that were
not tuned.  An entry looks its file up itself, for the GPU that holds the
kernel's tensors (``heuristic_file``), and searches as well where the backend
declines the file's config for the tensors of a call (``_TunedOrSearched``).
"""

from __future__ import annotations

import functools
import importlib.util
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import helion
from helion._hardware import get_hardware_info
from helion.autotuner.base_search import BaseAutotuner
from helion.runtime.settings import default_autotuner_fn

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    import torch

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

log = logging.getLogger(__name__)

# The structural policy that an ordinary CuTe search binds a kernel to.  The
# configs of the entries were selected by such searches, so they are configs
# of this policy's schema, and an entry's kernel is bound to it by name: the
# policy that a later Helion gives a new search can be another.
SEARCH_POLICY = helion.CuteStructuralPolicy.from_dict(
    {
        "schema": "helion.cute.structural_policy",
        "version": 1,
        "settings": {
            "cute_region_fission": True,
            "cute_full_slice_matmul_tiling": True,
            "cute_segmented_matmul_tiling": True,
            "cute_flatten_nested_reductions": True,
            "cute_materialize_transformed_operands": True,
        },
    }
)


def heuristic_file(entry: Path, device: torch.device) -> Path | None:
    """The heuristic file that the entry module ``entry`` has for the GPU
    ``device``, or None: the file beside the entry that is named for that
    GPU's compute capability.

    The lookup is by the device of the kernel's tensors, which on a machine
    with GPUs of two kinds need not be the first one.  It is not the lookup of
    an AOT kernel's model in two more ways.  No file of an older capability
    stands in: a table holds configs that were measured on one kind of GPU,
    and another kind need not even compile them (a staged row that fits the
    shared memory of one does not fit another's).  And ``HELION_HEURISTIC_DIR``,
    which redirects the lookups of AOT kernels, does not apply.
    """
    hardware = get_hardware_info(device)
    path = entry.with_name(
        f"_helion_aot_{entry.stem}_{hardware.device_kind}"
        f"_{hardware.compute_capability}.py"
    )
    return path if path.exists() else None


@functools.cache
def _selector(path: Path, name: str) -> Callable[..., dict[str, object] | None]:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def tuned_configs(
    entry: Path, device: torch.device
) -> Callable[..., dict[str, object] | None] | None:
    """``autotune_<entry>`` of the heuristic file that the entry module
    ``entry`` has for the GPU ``device``, or None when it has none."""
    path = heuristic_file(entry, device)
    return None if path is None else _selector(path, f"autotune_{entry.stem}")


class _TunedOrSearched(BaseAutotuner):
    """The config that the entry's heuristic file has for the arguments; the
    search of the example's kernel where it has none, where the backend
    declines that config for this binding, and where the caller forces a
    search."""

    def __init__(
        self,
        entry: Path,
        bound_kernel: BoundKernel,
        args: Sequence[object],
        options: dict[str, object],
    ) -> None:
        self.entry = entry
        self.bound_kernel = bound_kernel
        self.args = args
        self.options = options

    def autotune(self, *, skip_cache: bool = False) -> helion.Config:
        config = None if skip_cache else self._tuned()
        if config is not None:
            return config
        return default_autotuner_fn(
            self.bound_kernel, self.args, **self.options
        ).autotune(skip_cache=skip_cache)

    def _tuned(self) -> helion.Config | None:
        """The heuristic's config for the arguments, if Helion generates the
        kernel's code for this binding with it."""
        select = tuned_configs(self.entry, self.bound_kernel.env.device)
        tuned = None if select is None else select(*self.args)
        if tuned is None:
            return None
        config = helion.Config.from_dict(tuned)
        try:
            # Code generation and the load of its result, which the kernel
            # keeps for the config's use.  The CuTe compile of the device code
            # comes with the first launch: an error there is raised to the
            # caller, where a search would have skipped the candidate.
            self.bound_kernel.compile_config(config)
        except (helion.exc.BackendUnsupported, helion.exc.InvalidConfig) as error:
            # A config was selected for the benchmark's tensors.  A kernel is
            # bound to more than the heuristic's key reads of them (where a
            # tensor's data starts, to 16 bytes; the GPU's shared memory), and
            # the backend can decline the config for another binding of the
            # same shapes.  A search skips a candidate that it declines.
            log.warning(
                "%s: the tuned config of this input is declined for the tensors "
                "of this call, so the kernel searches (%s: %s)",
                self.entry.stem,
                type(error).__name__,
                error,
            )
            return None
        return config


def pretuned_cute_kernel(
    kernel: Kernel,
    entry: str | Path,
    *,
    ignore_warnings: Sequence[type[helion.exc.BaseWarning]] = (),
) -> Kernel:
    """The pretuned CuTe entry of ``kernel``, an example's kernel, for the
    entry module ``entry`` (its ``__file__``).  ``ignore_warnings`` names
    warnings of the example's kernel that the entry does not repeat."""
    entry = Path(entry).resolve()

    def autotuner_fn(
        bound_kernel: BoundKernel, args: Sequence[object], **options: object
    ) -> BaseAutotuner:
        return _TunedOrSearched(entry, bound_kernel, args, options)

    return helion.kernel(
        kernel.fn,
        backend="cute",
        cute_structural_policy=SEARCH_POLICY,
        autotuner_fn=autotuner_fn,
        # A kernel per input shape, whatever HELION_STATIC_SHAPES says: the
        # heuristic's configs were selected for exact shapes, and a config can
        # depend on one (``cute_host_paired_sum="epilogue"`` needs the count
        # of partial rows as a constant).
        static_shapes=True,
        # The warnings are the example's on purpose: the host statements that
        # the example leaves outside its loops, and no ``fast_math``.
        ignore_warnings=[
            *kernel.settings.ignore_warnings,
            helion.exc.TensorOperationInWrapper,
            helion.exc.FastMathUnused,
            *ignore_warnings,
        ],
    )
