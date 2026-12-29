"""Launch the host zero fill of an output as a programmatic dependent kernel.

``acc = torch.zeros(...)`` ahead of a device loop that accumulates into
``acc`` (atomics, bulk reduce-adds) is a memset node in the stream
(``aten::zero_`` issues ``cudaMemsetAsync``).  In a CUDA graph such a node
costs 1.1-1.4 us of device time for a few hundred KB and, standing between
the previous kernel and this kernel, it also defeats programmatic dependent
launch: a ``cute_pdl`` kernel behind a memset node launches as a plain edge.
The example attention backward on (1, 4, 256, 64) reads 11.98 us per call
with the memset, 11.98 with ``cute_pdl`` on top of it and 9.99 with the fill
out of the chain (B200, 64-call graph).

When the kernel is launched as a programmatic dependent (``cute_pdl``), every
remaining host zero fill (``lower_host_zero_fills`` has already turned the
provably dead ones into ``empty``) becomes ``empty`` plus the launch of a
small fill kernel emitted into the same module: itself a dependent of the
previous kernel (its wait precedes its stores), releasing its own dependents
at entry so this kernel's launch overlaps the fill, and ordered ahead of this
kernel by this kernel's own wait.  The launch sits where the fill statement
stood, so stream order is the memset's and a host read of the tensor after
the statement sees zeros exactly as before (11.31 us per call with a
first-cut fill kernel against 11.98 with the memset).  A plain fill kernel
is slower than the memset (12.29 us), so without ``cute_pdl`` the fills stay
memsets.  So do the fills of a bundle of separately launched roots (ordered
barrier phases, a materialized fission), whose wrapper allocates and fills
the shared tensors once: no stage of it launches a fill kernel
(``zero_fill_launches_apply``).

Admitted fills: ``torch.zeros`` / ``torch.zeros_like`` / ``x.new_zeros``
top-level host assignments whose value is a contiguous tensor on the
kernel's device of a dtype the fill kernel spells (the 16-, 32- and 64-bit
floats and integers) and of fewer than 2**31 elements: the kernel counts in
Int32.  A static element count at or past that stays a memset (an 8 GB
fill is bandwidth-bound either way); a count the host sizes at runtime
(dynamic shapes) launches behind a host check that falls back to the
memset (``zero_()``) past the bound.  The kernel stores 16-byte packets over
the flat view from 256-thread CTAs in a grid-stride loop (at most four CTAs
per SM, one wave, so the entry release never holds slots the fill needs)
and a scalar tail.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

from ..ast_extension import ExtendedAST
from ..ast_extension import statement_from_string
from ..zero_fill_kernels import zero_fill_kernel_name
from .compile_options import compile_options_keyword
from .host_zero_fills import _EMPTY_FACTORY
from .host_zero_fills import _factory_call_source
from .host_zero_fills import _zero_factory
from .state import cute_codegen_state

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_function import DeviceFunction
    from ..host_function import HostFunction
    from ..source_location import SourceLocation

__all__ = [
    "MAX_FILL_NUMEL",
    "lower_host_zero_fill_launches",
    "static_numel",
    "zero_fill_kernel_launch",
    "zero_fill_launch_tensors",
    "zero_fill_launches_apply",
]

_FILL_DTYPES: dict[torch.dtype, str] = {
    torch.float32: "cutlass.Float32",
    torch.float16: "cutlass.Float16",
    torch.bfloat16: "cutlass.BFloat16",
    torch.int64: "cutlass.Int64",
    torch.int32: "cutlass.Int32",
    torch.int16: "cutlass.Int16",
}
_THREADS = 256
_CTAS_PER_SM = 4
_PACKET_BYTES = 16
# The fill kernel indexes in Int32: fills of this many elements or more
# keep their memset (statically) or fall back to it (a runtime check).
MAX_FILL_NUMEL = 2**31


def zero_fill_launches_apply(
    host: HostFunction,
    device_function: DeviceFunction,
    env: CompileEnvironment,
    config: Config,
) -> bool:
    """Whether this kernel's host zero fills launch as dependent kernels:
    the kernel itself launches as a programmatic dependent (``cute_pdl``,
    through the generic path, a wrapper plan's ``use_pdl`` or the tcgen05
    entry wait) on a target with ``griddepcontrol``.  Not when a whole-root
    plan's host entry replaces the kernel's launch (``whole_root_host_call``):
    the rewrite overlaps the fill with this kernel's launch and orders it by
    this kernel's entry wait, and the entry launches its own kernels instead.
    (The native proofs of those plans require a fully covered output, whose
    zero fill ``lower_host_zero_fills`` has already dropped as dead, so in
    practice such a kernel keeps no fill to rewrite.)

    Never in one stage of a bundle of separately launched roots
    (``host.partial_program``: ordered barrier phases, a materialized
    fission).  Every stage is generated from the whole host prelude, but the
    tensors that prelude allocates are the bundle's: its wrapper allocates
    and fills them once, ahead of the first stage, and passes them to every
    stage (``materialized_fission_codegen._capture_allocations`` drops the
    stage's own allocation statement, and would leave a fill launch
    standing).  A fill launched by a later stage would zero what an earlier
    stage stored: the partial products of a split-K phase ahead of the
    launch that sums them."""
    if host.partial_program:
        return False
    if env.backend_name != "cute" or config.config.get("cute_pdl") is not True:
        return False
    capability = env.config_spec.target_device_capability
    if capability is None or capability < (9, 0):
        return False
    from .passes.pdl import pdl_applies
    from .passes.pdl import whole_root_host_call

    if whole_root_host_call(device_function):
        return False

    state = device_function.cute_state
    return (
        state.tcgen05.pdl_entry_wait
        or pdl_applies(device_function)
        or any(
            plan.get("use_pdl")
            for plan in cute_codegen_state(device_function.codegen).wrapper_plans
        )
    )


def _admitted_fill(
    statement: ast.AST, env: CompileEnvironment
) -> tuple[str, str, ast.Call, torch.Tensor] | None:
    """``(target, factory, call, fake)`` when ``statement`` is a host zero
    fill the fill kernel can take: a contiguous strided tensor on the
    kernel's device of a dtype the kernel spells, of fewer than
    ``MAX_FILL_NUMEL`` elements when its element count is static (a dynamic
    count is checked on the host at launch, ``zero_fill_kernel_launch``)."""
    found = _zero_factory(statement, env)
    if found is None:
        return None
    target, factory, call = found
    fake = call._type_info.fake_value  # type: ignore[attr-defined]
    if (
        fake.device != env.device
        or fake.layout != torch.strided
        or fake.dtype not in _FILL_DTYPES
        or not fake.is_contiguous()
    ):
        return None
    numel = static_numel(fake)
    if numel is not None and numel >= MAX_FILL_NUMEL:
        return None
    return target, factory, call, fake


def static_numel(fake: torch.Tensor) -> int | None:
    """The element count of ``fake`` when every size is a plain int (static
    shapes); None when the host sizes it at runtime."""
    numel = 1
    for size in fake.size():
        if not isinstance(size, int):
            return None
        numel *= size
    return numel


def zero_fill_launch_tensors(
    host: HostFunction, env: CompileEnvironment, config: Config
) -> list[torch.Tensor]:
    """The fake tensors of the host zero fills that launch as fill kernels
    under ``config``: the fills the fill kernel can take, less the ones the
    dead-fill elision (``prove_host_zero_fills``) turns into ``empty``."""
    from .host_zero_fills import prove_host_zero_fills

    dead = {fill.target for fill in prove_host_zero_fills(host, env, config)}
    return [
        fill[3]
        for statement in host.body
        if (fill := _admitted_fill(statement, env)) is not None and fill[0] not in dead
    ]


def _fill_kernel_source(name: str, dtype: torch.dtype) -> str:
    element = _FILL_DTYPES[dtype]
    width = _PACKET_BYTES // dtype.itemsize
    return (
        "@cute.kernel\n"
        f"def {name}(zf_t):\n"
        "    cute.arch.griddepcontrol_wait()\n"
        "    cute.arch.griddepcontrol_launch_dependents()\n"
        "    zf_n = cutlass.Int32(cute.size(zf_t.layout))\n"
        f"    zf_tid = cutlass.Int32(cute.arch.block_idx()[0]) * {_THREADS}"
        " + cutlass.Int32(cute.arch.thread_idx()[0])\n"
        f"    zf_stride = cutlass.Int32(cute.arch.grid_dim()[0]) * {_THREADS}\n"
        f"    zf_zero = cute.make_rmem_tensor(({width},), {element})\n"
        f"    zf_zero.fill({element}(0))\n"
        "    zf_atom = cute.make_copy_atom("
        f"cute.nvgpu.CopyUniversalOp(), {element}, num_bits_per_copy={_PACKET_BYTES * 8})\n"
        f"    for zf_i in range(zf_tid, zf_n // {width}, zf_stride):\n"
        "        zf_dst = cute.make_tensor("
        f"zf_t.iterator + cute.assume(zf_i * {width}, divby={width}), "
        f"cute.make_layout(({width},), stride=(1,)))\n"
        "        cute.copy(zf_atom, zf_zero, zf_dst)\n"
        f"    zf_tail = zf_n % {width}\n"
        "    if zf_tid < zf_tail:\n"
        f"        (zf_t.iterator + (zf_n - zf_tail + zf_tid)).store({element}(0))\n"
    )


def zero_fill_kernel_launch(
    name: str,
    dtype: torch.dtype,
    target: str,
    *,
    num_sm: int | None,
    numel: int | None,
    launcher: str = "_launcher",
    compile_options: str = "",
) -> tuple[list[ast.stmt], ast.stmt]:
    """The module statements defining the fill kernel ``name`` for a
    contiguous ``dtype`` tensor (a programmatic dependent: it waits, releases
    its own dependents and stores) and the host statement launching it over
    ``target`` (a tensor expression) through ``launcher``.

    ``numel`` is the tensor's static element count, or None when the host
    sizes it at runtime.  The kernel counts in Int32, so a count the codegen
    cannot bound below ``MAX_FILL_NUMEL`` launches behind a host check that
    falls back to the memset (``zero_()``) past the bound; a static count at
    or past it is the caller's to decline (``_admitted_fill``) and gets the
    checked form as well.
    """
    module = ast.parse(_fill_kernel_source(name, dtype)).body
    module.append(statement_from_string(f"{name}._helion_cute_use_pdl = True"))
    max_ctas = _CTAS_PER_SM * max(1, num_sm or 1)
    per_cta = _THREADS * (_PACKET_BYTES // dtype.itemsize)
    option = compile_options_keyword(compile_options)
    call = (
        f"{launcher}({name}, (max(1, min(({target}.numel() + "
        f"{per_cta - 1}) // {per_cta}, {max_ctas})),), {target}.view(-1), "
        f"block=({_THREADS}, 1, 1){option})"
    )
    if numel is not None and numel < MAX_FILL_NUMEL:
        return module, statement_from_string(call)
    (launch,) = ast.parse(
        f"if {target}.numel() < {MAX_FILL_NUMEL}:\n"
        f"    {call}\n"
        "else:\n"
        f"    {target}.zero_()\n"
    ).body
    return module, launch


def lower_host_zero_fill_launches(
    host: HostFunction,
    body: list[ast.AST],
    *,
    env: CompileEnvironment,
    kernel_name: str,
    launcher: str = "_launcher",
    compile_options: str = "",
) -> tuple[list[ast.AST], list[ast.AST]]:
    """Rewrite the admitted zero fills of ``body`` (the host statements after
    the dead-fill elision) into ``empty`` plus a fill-kernel launch.

    The fills are read off ``host.body`` (the typed source statements; the
    generated statements keep the call's type but not its ``torch`` owner's)
    and rewritten where their statement survived generation unchanged, as
    ``lower_host_zero_fills`` does.  Returns the new host statements and the
    module-level statements (the fill kernel definitions and their launch
    attributes) to place ahead of the host function.  ``kernel_name`` is the
    device function's name; the fill kernels are named after it
    (``zero_fill_kernel_name``, the names everything else finds them by) so
    a module never holds two alike.
    """
    admitted: dict[SourceLocation, tuple[str, str, str, torch.dtype, int | None]] = {}
    for statement in host.body:
        fill = _admitted_fill(statement, env)
        if fill is None:
            continue
        target, factory, _call, fake = fill
        assert isinstance(statement, ExtendedAST)
        admitted[statement._location] = (
            target,
            factory,
            ast.unparse(statement),
            fake.dtype,
            static_numel(fake),
        )
    if not admitted:
        return body, []
    num_sm = env.config_spec.num_sm
    result: list[ast.AST] = []
    module: list[ast.AST] = []
    index = 0
    for statement in body:
        fill = (
            admitted.get(statement._location)
            if isinstance(statement, ExtendedAST)
            else None
        )
        if fill is None or ast.unparse(statement) != fill[2]:
            result.append(statement)
            continue
        target, factory, _text, dtype, numel = fill
        assert isinstance(statement, ast.Assign)
        call = statement.value
        assert isinstance(call, ast.Call)
        fill_name = zero_fill_kernel_name(index, kernel_name)
        index += 1
        definitions, launch = zero_fill_kernel_launch(
            fill_name,
            dtype,
            target,
            num_sm=num_sm,
            numel=numel,
            launcher=launcher,
            compile_options=compile_options,
        )
        module.extend(definitions)
        result.extend(
            (
                statement_from_string(
                    f"{target} = {_factory_call_source(call, _EMPTY_FACTORY[factory])}"
                ),
                launch,
            )
        )
    return result, module
