"""Compile a kernel's generated CuTe code without a GPU and read its PTX."""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

from .cute_codegen import cpu_bind
from .cute_codegen import cpu_target
from .cute_codegen import load_generated_module
from .cute_conditional_compile import compile_launch

if TYPE_CHECKING:
    from pathlib import Path

    import torch

    import helion


def offline_ptx(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], directory: Path
) -> str:
    """The PTX of ``kernel``'s device function at its default config, compiled
    for sm_100a without a GPU.

    ``args`` are the kernel's CPU tensors (float ones, and nothing else: the
    launch is compiled with fake tensors of their layout).  The generated
    module and the SDK's dump are written into ``directory``."""
    launches: list[
        tuple[object, tuple[int, ...], tuple[torch.Tensor, ...], tuple[int, ...]]
    ] = []

    def record(
        entry: object,
        grid: tuple[int, ...],
        *tensors: torch.Tensor,
        block: tuple[int, ...],
    ) -> None:
        launches.append((entry, grid, tensors, block))

    with cpu_target(forbid_native=False):
        bound = cpu_bind(kernel, args)
        source = directory / f"{kernel.name}_generated.py"
        source.write_text(bound.to_code(bound.config_spec.default_config()))
        getattr(load_generated_module(source), kernel.name)(*args, _launcher=record)
        ((entry, grid, tensors, block),) = launches
        # The dump is asked for in this compile's own options.  A dump
        # switched on through the SDK's settings stays on in its default
        # options, which every later compile of the process shares: each
        # would write its PTX into the SDK's dump directory, the working
        # directory (a checkout's root under pytest).  The SDK splits the
        # string as a shell does: the path is quoted.
        compile_launch(
            entry,
            grid,
            tensors,
            block,
            options=f"--keep-ptx --dump-dir={shlex.quote(str(directory))}",
        )
    (ptx,) = directory.rglob("*.ptx")
    return ptx.read_text()
