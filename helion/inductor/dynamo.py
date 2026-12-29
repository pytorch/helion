"""torch.compile(backend="helion"): helion.inductor's Dynamo backend, which
pyproject.toml registers as the torch_dynamo_backends entry point "helion".
Dynamo imports helion.inductor to look the name up, so a model compiles with no
import of helion.inductor::

    torch.compile(model, backend="helion")
    torch.compile(model, backend="helion", options={"helion.backend": "triton"})

It compiles each graph Dynamo captures with Inductor, as backend="inductor"
does, under DEFAULT_OPTIONS and torch.compile's options or mode; settings of
helion.inductor.config take a "helion." prefix."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import exc
from .._compiler.cute.cutedsl_compat import _cute_backend_requirement_error
from . import config

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

# The Inductor config backend="helion" compiles under; torch.compile's options
# override it.
DEFAULT_OPTIONS: dict[str, object] = {
    # Every CUDA kernel is a Helion kernel (and every MPS kernel under
    # helion.backend "metal"). Without it, Inductor writes its
    # Triton kernels, torch.relu(x) as
    #     @triton.jit
    #     def triton_poi_fused_relu_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    # where with it
    #     @helion.kernel(backend="cute", static_shapes=True, autotune_effort="quick",
    #                    autotuner_fn=helion.inductor.tuner.autotuner_fn)
    #     def kernel(in0: torch.Tensor, out0: torch.Tensor) -> None:
    "cuda_backend": "helion",
    # No device assert of an indirect index: a Helion kernel checks no index of a lane.
    # Without it, x[i] fails the compile with "Unsupported: check_bounds", for
    # the check Inductor's Triton kernel makes of i:
    #     tl.device_assert(((0 <= tmp4) & (tmp4 < 64)) | ~(xmask), "index out ...")
    "assert_indirect_indexing": False,
}


def dynamo_backend(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    *,
    mode: str | None = None,
    options: dict[str, object] | None = None,
    name: str | None = None,
) -> Callable[..., object]:
    """Compile `gm`, a graph Dynamo captured, as backend="inductor" would under
    DEFAULT_OPTIONS and torch.compile's `options` and `mode`, which torch.compile
    hands a backend other than "inductor" unchecked. Inductor's wrapper of them
    checks each option (an unknown name raises), applies the mode, and patches
    Inductor's config and helion.inductor.config around the compile and around
    the backward's, which AOTAutograd compiles at its first run, after this
    returns: a config.patch() here would leave the backward's kernels Triton's."""
    inductor = torch._TorchCompileInductorWrapper(
        mode, {**DEFAULT_OPTIONS, **(options or {})}, None, name
    )
    # The options as Inductor applies them: options={"cuda-backend": "triton"}
    # sets config.cuda_backend, after DEFAULT_OPTIONS' "cuda_backend".
    patches = inductor.config
    if (
        patches["cuda_backend"] == "helion"
        and patches.get("helion.backend", config.backend) == "cute"
        and any(isinstance(arg, torch.Tensor) and arg.is_cuda for arg in example_inputs)
        and (reason := _cute_backend_requirement_error())
    ):
        # Before Inductor compiles a graph of CUDA tensors into Helion kernels
        # (a CPU graph's are C++, and cuda_backend "triton" writes Triton's).
        # Without it, the compile succeeds and the first call binds the first
        # kernel, @helion.kernel(backend="cute"), which raises the same error
        # without the way out.
        raise exc.CuteBackendUnavailable(
            f"{reason}; HELION_BACKEND=triton or "
            "options={'helion.backend': 'triton'} compiles Triton kernels instead"
        )
    return inductor(gm, example_inputs)
