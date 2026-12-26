"""Passes of the CuTe DSL's compiler that tests run on their own, by the names
that the installed release registers."""

from __future__ import annotations

from packaging.version import Version

from helion._compiler.cute.cutedsl_compat import installed_cute_dsl_version


def cute_to_core_pass() -> str:
    """The pass that lowers CuTe's tensor operations to core ones; CuTe DSL
    4.9.0 renames it."""
    installed = installed_cute_dsl_version()
    assert installed is not None
    if installed >= Version("4.9.0"):
        return "convert-cute-to-pre-llvm"
    return "convert-cute-to-core"
