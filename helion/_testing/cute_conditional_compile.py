"""Compile the normal conditional-root entry using its actual CPU host arguments."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_tensor
import torch

from . import cute_dsl_compile

if TYPE_CHECKING:
    from pathlib import Path


@cute.jit
def launch_entry(
    entry: cutlass.Constexpr,
    tensors: tuple,
    grid: cutlass.Constexpr,
    block: cutlass.Constexpr,
    stream: object,
) -> None:
    entry(*tensors).launch(grid=grid, block=block, stream=stream)


_ELEMENT_TYPES = {
    torch.float16: cutlass.Float16,
    torch.bfloat16: cutlass.BFloat16,
    torch.float32: cutlass.Float32,
    torch.float64: cutlass.Float64,
    torch.int8: cutlass.Int8,
    torch.uint8: cutlass.Uint8,
    torch.int32: cutlass.Int32,
}


def compile_launch(
    entry: object,
    grid: tuple[int, ...],
    tensors: tuple[torch.Tensor, ...],
    block: tuple[int, ...],
    *,
    options: str | None = None,
) -> object:
    """Compile one recorded launch of a generated kernel without a GPU.

    ``entry`` is the normal generated kernel and ``tensors`` are the CPU
    tensors that its host function passed: the launch is compiled with fake
    tensors of their layout, without the JIT engine and the SDK's cache.
    ``options`` is the SDK's option string for this compile alone.
    Call it under ``cpu_target(forbid_native=False)``."""
    cuda = importlib.import_module("cuda.bindings.driver")
    fakes = tuple(
        make_fake_tensor(
            _ELEMENT_TYPES[tensor.dtype],
            tuple(tensor.shape),
            tuple(tensor.stride()),
            assumed_align=16,
        )
        for tensor in tensors
    )
    return cute.compile(
        launch_entry,
        entry,
        fakes,
        (*grid, *([1] * (3 - len(grid)))),
        block,
        cuda.CUstream(0),
        no_jit_engine=True,
        no_cache=True,
        options=options,
    )


def compile_conditional_entries(
    source: Path, inputs: tuple[object, ...], *, complete: bool = False
) -> list[str]:
    """Run only the CPU host factory; fake arguments retain its view metadata."""
    outputs, launches = cute_dsl_compile.record_launches(
        source,
        "written_conditional_attention"
        if complete
        else "conditional_online_attention_prefix",
        inputs,
    )
    assert len(launches) == (2 if complete else 1) and len(outputs) == 2
    assert all(
        isinstance(arg, torch.Tensor) and arg.device.type == "cpu"
        for _entry, _grid, args, _block in launches
        for arg in args
    )
    # The entry is exactly the normal generated kernel; only the host launch
    # trampoline uses fake arguments and suppresses JIT-engine/device loading.
    return [
        cute_dsl_compile.compile_launch(source, number, launch)
        for number, launch in enumerate(launches)
    ]
