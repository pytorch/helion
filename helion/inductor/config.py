"""Settings of Helion's Inductor backend, set through torch.compile's options
with a "helion." prefix. helion.inductor registers this module with Inductor,
which makes it part of the FX graph cache key."""

# install_config_module() rejects the `annotations` global that
# `from __future__ import annotations` defines.
# ruff: noqa: I002

import hashlib
import pathlib
import sys
import typing
from typing import Literal

from torch._environment import is_fbcode
from torch.utils._config_module import install_config_module

from .._compiler.backend_registry import get_backend
from .._compiler.backend_registry import list_backends
from ..runtime.settings import _env_get_literal


def _default_backend() -> Literal["triton", "cute"]:
    """backend's default: "cute" unless HELION_BACKEND names another backend,
    which gives "triton" (tileir included); an unknown name raises. Unset or
    empty, where a @helion.kernel without backend= is Triton's,
    helion.inductor's kernels are CuTe's."""
    backend = _env_get_literal(
        "HELION_BACKEND", "cute", mapping={name: name for name in list_backends()}
    )
    return "cute" if backend == "cute" else "triton"


# Lower matmuls natively (dot reductions) and emit them as Helion. A matmul that
# HelionChoices declines when lowering (dynamic shapes, dims of size 1, the
# strict and deterministic modes, emulate_precision_casts, cpp_wrapper) keeps
# its extern kernel. One whose
# kernel Helion cannot emit, which only scheduling shows (a[i] @ b with an i of
# unknown range, whose bounds check Helion kernels lack, or a CPU scalar in its
# epilogue), fails the compile with Unsupported.
native_matmul: bool = True
# The generated kernels' @helion.kernel(backend=...): "triton" or "cute" for
# CUDA, "metal" for MPS, which takes it as an option (_default_backend():
# "cute" unless HELION_BACKEND names another backend, Metal included, which
# gives "triton").
backend: Literal["triton", "cute", "metal"] = _default_backend()
# "none", "quick" or "full"; HELION_AUTOTUNE_EFFORT sets the default, read as
# @helion.kernel reads it: HELION_AUTOTUNE_EFFORT="" leaves "quick", where a
# raw read would generate autotune_effort="" and fail at the kernel's first
# call with KeyError: ''.
autotune_effort: Literal["none", "quick", "full"] = _env_get_literal(
    "HELION_AUTOTUNE_EFFORT",
    "quick",
    mapping={key: key for key in ("none", "quick", "full")},
)
# Choose each kernel's config with a config model instead of searching it
# (Helion's autotune_config_model setting, experimental): "builtin" for the
# model Helion ships for the backend (a backend it ships none for keeps the
# search), or the path of a model's JSON file (relative to the working
# directory of the compile); "" searches as before. The model scores configs
# without running them, so the first call costs a few compiles, not a search.
# Only kernels that search their config (autotune_effort other than "none")
# read it.
config_model: str = ""
# How many of the config model's best configs a kernel times
# (autotune_config_model_top_k): 1 compiles, checks and times its first
# choice (moving down its ranking past one that fails); 0 takes the first
# choice unchecked.
config_model_top_k: int = 1
# Helion's fast_math: approximate fp32 division and exp (on CuTe also erf and
# rsqrt; exc.FastMathUnused lists the rest). Off, as in Triton kernels, leaves
# Helion's default, which HELION_FAST_MATH=1 turns on.
fast_math: bool = False
# Tune each kernel of a graph behind the kernel that runs before it, in the
# state of L2 it runs in (helion.inductor.kernel_sequence).
tune_in_sequence: bool = True
# Search each kernel's config in a tuner process of helion.inductor's own
# (helion.inductor.tuner), not in the process that runs the graph, whose
# benchmark worker would rerun the user's script first: a script that calls
# its compiled function at its top level, with no
# `if __name__ == "__main__":` guard, then fails every kernel's search
# (NoConfigFound). Off on Windows, where subprocess.Popen cannot hand the
# tuner process its connection (pass_fds), and in fbcode, whose
# sys.executable runs no `-m helion.inductor.tuner`.
tune_in_subprocess: bool = sys.platform != "win32" and not is_fbcode()


def _source_files() -> list[pathlib.Path]:
    """Every module of helion.inductor, those in codegen/ and fx_passes/
    included: a glob of the package's top level alone would leave
    codegen/kernel.py out of the cache key, and a graph compiled before a change
    to it would keep the output code the old one generated."""
    return sorted(pathlib.Path(__file__).parent.rglob("*.py"))


def _hash_sources() -> str:
    """The modules of helion.inductor and every registered backend's matmul
    rules (Backend.inductor_rules_key())."""
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in _source_files()))
    for name in sorted(list_backends()):
        digest.update(get_backend(name).inductor_rules_key().encode())
    return digest.hexdigest()


# The cache key includes private entries too: a graph whose output code another
# version of helion.inductor generated is not reused.
_source_hash: str = _hash_sources()

# Not TYPE_CHECKING, which would be a setting.
if typing.TYPE_CHECKING:
    from torch.utils._config_typing import *  # noqa: F403

install_config_module(sys.modules[__name__])
