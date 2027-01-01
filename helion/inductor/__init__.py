"""Helion as an Inductor backend for CUDA (and MPS, below), as Halide and
Pallas are: Inductor emits every CUDA kernel (pointwise, reductions and
natively lowered matmuls) as a Helion kernel, on Helion's CuTe backend unless
config.backend says Triton::

    torch.compile(model, backend="helion")(x)

backend="helion" is the Dynamo backend of dynamo.py, a torch_dynamo_backends
entry point of helion's package (pip install -e . again to register it in a
checkout installed before it): torch.compile imports helion.inductor to look
the name up. It compiles under cuda_backend "helion" (dynamo.DEFAULT_OPTIONS),
which an import of helion.inductor also lets torch.compile's own options set:
torch.compile(model, options={"cuda_backend": "helion"}).

On Apple GPUs, the MPS device's kernels are Helion's Metal kernels where
helion.backend is "metal" too::

    torch.compile(model, backend="helion", options={"helion.backend": "metal"})

The option is needed: helion.backend serves CUDA graphs too, so
HELION_BACKEND=metal leaves its default "triton". Under another
helion.backend the MPS kernels stay Inductor's own Metal kernels; where
another backend registered its own MPS scheduling first, that scheduling
stays and helion.backend does not apply. helion.inductor's native matmuls are
CUDA's only, and so are its lowerings but two: that of copy_ acts on every device
but the CPU, that of as_strided on any.

Settings of helion.inductor.config go in the options with a "helion." prefix:
options={"helion.backend": "triton", "helion.native_matmul": False}. A kernel
that Helion does not support yet fails the compile with Unsupported, as with
Halide.

Helion compiles each kernel on its first call, after searching its config in a
tuner process of helion.inductor's own (tuner/) for CUDA, or in the calling
process for MPS, whose Metal benchmarks start no worker: either way nothing of
the user's script reruns, so it needs no `if __name__ == "__main__":` guard.
Helion's errors are not caught, so they fail the compile or that call. Needs the
Inductor of torch 2.16 (nightly), and for matmuls
InductorChoices.use_native_matmul (pytorch/pytorch#204025).

The package follows Inductor's stages: dynamo.py hands Dynamo's graphs to
Inductor, fx_passes/ marks the program's downcasts as they are traced
(explicit_casts.py) and rewrites the post-grad FX graph (HelionPostGradPrePass,
HelionPostGradPass), lowering/ holds the lowerings it adds to user_lowerings,
choices.py holds the heuristics Inductor asks while lowering, fusing and
generating code (HelionChoices), fusion_plan.py runs the fusion in several orders
and keeps the one that loads and stores the least, refusals.py holds what these
runs have in common, mix_order.py puts sums over x into the loop of a sum over r,
and codegen/ turns the fused nodes into Helion kernels (HelionScheduling,
HelionKernel, HelionOverrides)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch

from helion._compat import requires_torch_version

if not requires_torch_version("2.16"):
    # Rather than an ImportError or AttributeError from Inductor internals, e.g.
    # config.strict_reduction, which torch 2.15 does not have.
    raise ImportError(
        f"helion.inductor needs torch 2.16 or later, not {torch.__version__}"
    )

from torch._inductor import config as inductor_config
from torch._inductor.choices import register_inductor_choices
from torch._inductor.codegen import common
from torch._inductor.codegen.mps import MetalScheduling

from . import config
from .choices import HelionChoices
from .codegen.kernel import HelionKernel
from .codegen.overrides import HelionOverrides
from .codegen.overrides import HelionPrinter
from .codegen.scheduling import HelionScheduling
from .codegen.scheduling import Unsupported
from .codegen.scheduling import register_foreach
from .dynamo import dynamo_backend
from .fusion_plan import register_fusion_plan
from .fx_passes.explicit_casts import register_explicit_casts
from .fx_passes.post_grad import HelionPostGradPass
from .fx_passes.post_grad import HelionPostGradPrePass
from .fx_passes.post_grad import register_pre_pass
from .lowering import register_bmm
from .lowering import register_lowerings
from .lowering import register_mm

__all__ = [
    "HelionChoices",
    "HelionKernel",
    "HelionOverrides",
    "HelionPostGradPass",
    "HelionPostGradPrePass",
    "HelionPrinter",
    "HelionScheduling",
    "Unsupported",
    "config",
    "dynamo_backend",
]

if TYPE_CHECKING:
    from torch._inductor.scheduler import BaseScheduling
    from torch._inductor.scheduler import Scheduler
    from torch.utils._config_module import ConfigModule


def _register() -> None:
    """Make "helion" a value of torch._inductor.config.cuda_backend: Inductor's
    CUDA registration maps the others to their schedulings, and has no entry for
    this one. Also registers HelionChoices, helion.inductor.config as the
    options' "helion." namespace, which puts it in the FX graph cache key,
    HelionPostGradPass as the CUDA custom backend pass, after any registered
    before it, HelionPostGradPrePass as a post-grad custom pre-pass, after any
    set before it, the passes of fusion_plan around Inductor's fusion (the one
    behind it ends with GroupForeach) or, where a user has set the one before
    it, GroupForeach alone, the decomposition of fx_passes.explicit_casts and
    the user lowerings of helion.inductor.lowering (both inert outside the compiles
    helion.inductor serves; see there). Under
    cuda_backend "helion", MPS kernels are Helion's too where helion.backend
    is "metal" (_register_mps())."""
    register_inductor_choices("helion", HelionChoices)
    register_mm()
    register_bmm()
    register_lowerings()
    register_pre_pass()
    register_fusion_plan()
    register_foreach()
    register_explicit_casts()
    common.custom_backend_codegen_configs["helion"] = cast("ConfigModule", config)
    common.init_backend_registration()
    default = common.device_codegens["cuda"]

    def scheduling(scheduler: Scheduler | None) -> BaseScheduling:
        if inductor_config.cuda_backend == "helion":
            return HelionScheduling(scheduler)
        return default.scheduling(scheduler)

    common.register_backend_for_device(
        "cuda",
        scheduling,
        default.wrapper_codegen,
        default.cpp_wrapper_codegen,
        default.fx_wrapper_codegen,
        device_custom_pass=HelionPostGradPass(common.custom_backend_passes.get("cuda")),
        device_custom_config=common.custom_backend_codegen_configs.get("cuda"),
    )
    _register_mps()


def _register_mps() -> None:
    """Register _MpsScheduling as the MPS device's scheduling in place of
    Inductor's MetalScheduling. Another backend's MPS scheduling stays: as
    is_triton() reads the class, _MpsScheduling could not fall back to it."""
    mps = common.device_codegens["mps"]
    if mps.scheduling is not MetalScheduling:
        return
    common.register_backend_for_device(
        "mps",
        _MpsScheduling,
        mps.wrapper_codegen,
        mps.cpp_wrapper_codegen,
        mps.fx_wrapper_codegen,
        device_custom_pass=common.custom_backend_passes.get("mps"),
        device_custom_config=common.custom_backend_codegen_configs.get("mps"),
    )


class _MpsScheduling(MetalScheduling):
    """HelionScheduling under cuda_backend "helion" and helion.backend "metal",
    else Inductor's MetalScheduling. A class rather than a function as for
    CUDA, since Inductor's is_triton() checks the type of an MPS scheduling."""

    def __new__(cls, scheduler: Scheduler | None) -> BaseScheduling:
        if inductor_config.cuda_backend == "helion" and config.backend == "metal":
            return HelionScheduling(scheduler)
        return super().__new__(cls)


_register()
