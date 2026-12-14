"""Compatibility for the original checkout-only Dist-MoE kernel imports."""

from __future__ import annotations

from importlib import import_module
from pkgutil import iter_modules
import sys

kernels = import_module("helion.dist_moe.kernels")

# Old generated sources name the full module. Both names must share the same
# function and Kernel objects so a measured preset still matches its caller.
for module in iter_modules(kernels.__path__):
    sys.modules[f"{__name__}.{module.name}"] = import_module(
        f"{kernels.__name__}.{module.name}"
    )
sys.modules[__name__] = kernels
