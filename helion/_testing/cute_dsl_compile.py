"""Generated CuTe kernels compiled by the CuTe DSL itself, on the CPU.

The CPU lanes read generated CuTe code or run it through stand-ins, which
accept Python that the DSL refuses.  Here each launch of a generated host
function is handed to ``cute.compile`` with fake tensors and no JIT engine:
the DSL stages the kernel and builds its IR, and no device is touched.
"""

from __future__ import annotations

import importlib
import shlex
from typing import TYPE_CHECKING
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_tensor
import torch

from ..runtime.cute.arg_signature import kernel_param_is_constexpr
from ..runtime.cute.arg_signature import normalize_scalar
from ..runtime.cute.arg_signature import scalar_annotation
from .cute_codegen import cpu_target
from .cute_codegen import load_generated_module

if TYPE_CHECKING:
    from pathlib import Path

    # The kernel, the grid, the arguments and the block of one launch.
    Launch = tuple[object, tuple[int, ...], tuple[object, ...], tuple[int, ...]]


def record_launches(
    source: Path, name: str, inputs: tuple[object, ...]
) -> tuple[Any, list[Launch]]:
    """What the host function ``name`` of the generated module ``source``
    returns on ``inputs`` (CPU tensors and scalars), and its launches.  For
    code of a default config: a launch that passes more than its block (a
    config's ``cute_compile_options``) is not taken."""
    launches: list[Launch] = []

    def record(
        entry: object, grid: tuple[int, ...], *args: object, block: tuple[int, ...]
    ) -> None:
        launches.append((entry, grid, args, block))

    outputs = getattr(load_generated_module(source), name)(*inputs, _launcher=record)
    return outputs, launches


_TENSOR_DTYPES = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
    torch.float64: cutlass.Float64,
    torch.int8: cutlass.Int8,
    torch.uint8: cutlass.Uint8,
    torch.int32: cutlass.Int32,
    torch.int64: cutlass.Int64,
}


def compile_launch(source: Path, number: int, launch: Launch) -> str:
    """The IR of ``launch``, the launch ``number`` of the generated module
    ``source``, compiled by the CuTe DSL.  A scalar argument is a run-time
    scalar of the type the launcher gives its kind, and the value of a
    ``cutlass.Constexpr`` parameter (a tunable) is written into the wrapper,
    as the launcher bakes it in."""
    cuda = importlib.import_module("cuda.bindings.driver")
    entry, grid, args, block = launch
    constant = kernel_param_is_constexpr(entry)
    parameters, baked, values = [], [], []
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor):
            parameters.append(f"a{index}")
            values.append(
                make_fake_tensor(
                    _TENSOR_DTYPES[arg.dtype],
                    tuple(arg.shape),
                    tuple(arg.stride()),
                    assumed_align=16,
                )
            )
            continue
        kind, value = normalize_scalar(arg)
        if constant[index]:
            baked.append(f"    a{index} = {value!r}\n")
        else:
            parameters.append(f"a{index}: {scalar_annotation(kind)}")
            values.append(value)
    # The DSL reads the source of what it stages: the launch wrapper is a
    # module on disk, with the scalar parameters annotated.  The kernel is
    # the generated one as it is; only this wrapper takes fake arguments.
    names = ", ".join(f"a{index}" for index in range(len(args)))
    wrapper = source.with_name(f"{source.stem}_launch_{number}.py")
    signature = ", ".join(
        [
            "entry: cutlass.Constexpr",
            *parameters,
            "grid: cutlass.Constexpr",
            "block: cutlass.Constexpr",
            "stream",
        ]
    )
    wrapper.write_text(
        "import cutlass\nimport cutlass.cute as cute\n\n\n@cute.jit\n"
        f"def launch({signature}):\n"
        f"{''.join(baked)}"
        f"    entry({names}).launch(grid=grid, block=block, stream=stream)\n"
    )
    with cpu_target(forbid_native=False):
        compiled = cute.compile(
            load_generated_module(wrapper).launch,
            entry,
            *values,
            (*grid, *([1] * (3 - len(grid)))),
            block,
            cuda.CUstream(0),
            no_jit_engine=True,
            no_cache=True,
            # An option string gives this compile options of its own.  The
            # DSL's default options are one object for every compile of the
            # process, and a dump that an earlier compile switched on stays
            # on in them: the DSL would write this launch's PTX into the
            # working directory, a checkout's root under pytest.  What the
            # DSL is asked to keep of this compile goes beside the module.
            # (The DSL splits the string as a shell does: the path is
            # quoted.)
            options=f"--dump-dir={shlex.quote(str(source.parent))}",
        )
    return str(compiled.ir_module)


def compile_launches(source: Path, name: str, inputs: tuple[object, ...]) -> list[str]:
    """The IR of each kernel that the host function ``name`` of the
    generated module ``source`` launches on ``inputs``."""
    _outputs, launches = record_launches(source, name, inputs)
    return [
        compile_launch(source, number, launch) for number, launch in enumerate(launches)
    ]
