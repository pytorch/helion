"""The config models that ship with Helion, and the model a kernel's
settings name (``Settings.autotune_config_model``).

Helion ships at most one model per backend: ``models/<backend>.json`` in this
package, a ``ConfigModel.save`` file that the package data carries. A
setting of ``"builtin"`` names the kernel's backend's model; any other
non-empty setting is the path of a model's file.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path

from .model import ConfigModel

log = logging.getLogger(__name__)

# The setting that names the model Helion ships for the kernel's backend.
BUILTIN = "builtin"

_MODELS_DIR = Path(__file__).parent / "models"


def shipped_model(backend: str) -> ConfigModel | None:
    """The model Helion ships for ``backend``, or None where it ships none."""
    path = _MODELS_DIR / f"{backend}.json"
    if not path.is_file():
        return None
    return _model_file(str(path))


def _model_file(path: str) -> ConfigModel:
    """The model in the file at ``path``, read again only when the file
    changes (a long-lived process, as helion.inductor's tuner process is,
    sees a retrained model)."""
    stat = os.stat(path)
    return _read_model(path, stat.st_mtime_ns, stat.st_size)


@functools.cache
def _read_model(path: str, mtime_ns: int, size: int) -> ConfigModel:
    return ConfigModel.load(path)


def find_config_model(name: str, backend: str) -> tuple[ConfigModel | None, str]:
    """The model ``name`` names for a kernel of ``backend`` (Helion's own for
    ``"builtin"``, else the model in the file at the path ``name``), or None
    and why there is none: Helion ships no model for the backend, the file
    cannot be read as a model of this Helion's features, or its model
    trained on another backend's kernels."""
    if name == BUILTIN:
        model = shipped_model(backend)
        return model, "" if model else "Helion ships no model for that backend"
    try:
        model = _model_file(name)
    except (OSError, ValueError) as error:
        return None, str(error)
    if model.backend != backend:
        return None, f"its model trained on {model.backend} kernels"
    return model, ""


def resolve_config_model(name: str, backend: str) -> ConfigModel | None:
    """``find_config_model``'s model; where there is none, None with a
    warning (once per setting, backend and reason) that the kernel runs the
    default search."""
    model, reason = find_config_model(name, backend)
    if model is None:
        warn_unusable(name, backend, reason)
    return model


@functools.cache
def warn_unusable(name: str, backend: str, reason: str) -> None:
    log.warning(
        "autotune_config_model=%r names no config model for a %s kernel (%s); "
        "it runs the default search",
        name,
        backend,
        reason,
    )
