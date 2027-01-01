"""helion.inductor's generated code on the CPU lane: fake CUDA tensors and a
GB300's device properties, so that a graph compiles to its output code with no
GPU touched and no Helion kernel compiled or run."""

from __future__ import annotations

import contextlib
import os
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
import unittest
from unittest import mock

import torch
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.source import ConstantSource
from torch._functorch.aot_autograd import make_boxed_func
from torch._guards import detect_fake_mode
from torch._inductor.debug import DebugContext
from torch._inductor.graph import GraphLowering
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import StrictMinMaxConstraint
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.value_ranges import ValueRanges

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

GB300 = DeviceProperties(
    type="cuda",
    index=0,
    multi_processor_count=152,
    cc=103,
    major=10,
    regs_per_multiprocessor=65536,
    max_threads_per_multi_processor=2048,
    warp_size=32,
)
_PROPERTIES = SimpleNamespace(
    name="NVIDIA GB300",
    major=10,
    minor=3,
    multi_processor_count=152,
    total_memory=284 * 2**30,
    regs_per_multiprocessor=65536,
    max_threads_per_multi_processor=2048,
    warp_size=32,
    L2_cache_size=126 * 2**20,
    shared_memory_per_block_optin=232448,
    shared_memory_per_multiprocessor=233472,
    gcnArchName="",
    uuid="fake",
)
# The source of each Helion kernel in the output code.
SOURCE_RE = re.compile(r'helion_\w+_source = """\\\n(.*?)"""', re.DOTALL)
FAKE_MODE = FakeTensorMode(allow_non_fake_inputs=True)


class _FactoriesOnCpu(TorchDispatchMode):
    """Constant folding runs a graph's factory ops (aten.full on cuda) to
    deduce their values: on the CPU here."""

    def __torch_dispatch__(
        self,
        func: Callable[..., Any],
        types: object,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:  # noqa: ANN401
        kwargs = dict(kwargs or {})
        device = kwargs.get("device")
        if device is not None and torch.device(device).type == "cuda":
            kwargs["device"] = torch.device("cpu")
        args = tuple(
            torch.device("cpu")
            if isinstance(a, torch.device) and a.type == "cuda"
            else a
            for a in args
        )
        return func(*args, **kwargs)


def require_cuda_build() -> None:
    """Skip the calling test on a build of PyTorch without CUDA (the CPU
    wheel's, XPU's, TPU's): such a build places no tensor on the cuda device,
    fake or not, so the fake GB300 and its tensors need one, though no GPU."""
    if not torch.backends.cuda.is_built():
        raise unittest.SkipTest("fake CUDA tensors need a CUDA build of PyTorch")


@contextlib.contextmanager
def stock_inductor_fusion() -> Iterator[None]:
    """Inductor's fusion configs as PyTorch's open-source builds default
    them, which the kernel counts and sources the helion.inductor tests
    expect: loop_ordering_after_fusion and triton.mix_order_reduction, which
    fbcode's builds turn off (torch._inductor.config, is_fbcode()). A test
    that patches either config itself still wins inside this."""
    from torch._inductor import config as inductor_config

    with inductor_config.patch(
        {"loop_ordering_after_fusion": True, "triton.mix_order_reduction": True}
    ):
        yield


def inductor_names_z0() -> bool:
    """Whether the installed Inductor names its z axis z0_, as HelionKernel's
    axes do (TILE_NAMES); the torch nightlies before that rename call it z,
    and a HelionKernel built over a z0_ tiling finds no range tree there."""
    return hasattr(SymT, "Z0_BLOCK")


@contextlib.contextmanager
def fake_cuda() -> Iterator[None]:
    """A CUDA device (GB300) for Inductor's compile, on the CPU."""
    require_cuda_build()
    import torch._dynamo.utils as dynamo_utils
    import torch._functorch.aot_autograd as aot_autograd
    import torch._inductor.compile_fx as compile_fx
    import torch._inductor.constant_folding as constant_folding
    import torch._inductor.fx_passes.fuse_attention as fuse_attention
    import torch._inductor.fx_passes.pad_mm as pad_mm
    from torch.utils._triton import has_triton

    run = constant_folding.ConstantFolder.run

    def folding_on_cpu(
        self: constant_folding.ConstantFolder, *args: object, **kwargs: object
    ) -> object:
        with _FactoriesOnCpu():
            return run(self, *args, **kwargs)

    patches = [
        mock.patch.object(
            DeviceProperties, "create", classmethod(lambda cls, d: GB300)
        ),
        mock.patch.object(compile_fx, "_check_triton_bf16_support", lambda g: None),
        mock.patch("torch.cuda.get_device_properties", lambda *a, **k: _PROPERTIES),
        mock.patch("torch.cuda.get_device_capability", lambda *a, **k: (10, 3)),
        mock.patch("torch.cuda.is_available", lambda: True),
        mock.patch("torch.cuda.device_count", lambda: 1),
        mock.patch("torch.cuda.current_device", lambda: 0),
        mock.patch.object(
            aot_autograd, "preserve_rng_state", contextlib.nullcontext, create=True
        ),
        mock.patch.object(dynamo_utils, "preserve_rng_state", contextlib.nullcontext),
        mock.patch(
            "torch.cuda.get_rng_state",
            lambda *a, **k: torch.zeros(16, dtype=torch.uint8),
        ),
        mock.patch("torch.cuda.set_rng_state", lambda *a, **k: None),
        mock.patch("torch.cuda._exchange_device", lambda index: 0),
        mock.patch("torch.cuda._maybe_exchange_device", lambda index: 0),
        mock.patch("torch.cuda.set_device", lambda *a, **k: None),
        mock.patch.object(constant_folding.ConstantFolder, "run", folding_on_cpu),
        mock.patch.object(fuse_attention, "_sfdp_init", lambda *a, **k: None),
        # _should_pad() times a product with and without padding on the GPU of the
        # host, so that the kernels of linear(x, w) with 3581 columns depend on it:
        # rows of 3584 where the padded product runs faster. Without a GPU, pad_mm
        # leaves before it. (force_shape_pad is read before it, too.)
        mock.patch.object(pad_mm, "_should_pad", lambda *a, **k: False),
        # The Triton backend's hash, which Inductor puts in its autotune cache
        # key and in its Triton kernels' metadata: the real one asks Triton's
        # driver for the device, whose CUDA driver loads libcuda, which a host
        # without a GPU need not have.
        mock.patch("torch.utils._triton.triton_hash_with_backend", lambda: "GB300"),
    ]
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        # has_triton() caches its answer per process: asked before on this
        # host, without a GPU, it says False, and the compile would find no
        # Triton for the fake device; asked here, its True would outlive the
        # fake device. Ask it afresh on the way in and out.
        has_triton.cache_clear()
        stack.callback(has_triton.cache_clear)
        yield


@contextlib.contextmanager
def restored_triton_libdevice() -> Iterator[None]:
    """Undo, after the block, the process-wide libdevice choice that a
    compile under emulate_precision_casts makes: stock Inductor's Triton
    kernels and helion.inductor's Triton kernel modules
    (helion.inductor.support.link_toolkit_libdevice()) point Triton's
    knobs.nvidia.libdevice_path and TRITON_LIBDEVICE_PATH at the CUDA
    toolkit's libdevice for the rest of the process, so later tests of the
    worker, and the processes they start, would otherwise compile with it.
    Only that variable: the rest of the environment keeps what the block set
    (a cached setup such as _set_triton_ptxas_path() sets TRITON_PTXAS_PATH
    once per process)."""
    try:
        from triton import knobs
    except ImportError:
        knobs = None

    overridden = knobs is not None and "libdevice_path" in knobs.nvidia.__dict__
    saved = knobs.nvidia.__dict__.get("libdevice_path") if knobs is not None else None
    saved_env = os.environ.get("TRITON_LIBDEVICE_PATH")
    try:
        yield
    finally:
        if knobs is not None:
            knobs.nvidia.__dict__.pop("libdevice_path", None)
            if overridden:
                knobs.nvidia.__dict__["libdevice_path"] = saved
        if saved_env is None:
            os.environ.pop("TRITON_LIBDEVICE_PATH", None)
        else:
            os.environ["TRITON_LIBDEVICE_PATH"] = saved_env


def cuda_tensor(
    *shape: int | torch.SymInt,
    dtype: torch.dtype = torch.float32,
    mode: FakeTensorMode = FAKE_MODE,
    device: str = "cuda",
) -> torch.Tensor:
    """A fake CUDA tensor of `shape`, contiguous, of `mode` (a symbolic
    size's, symbolic_size())."""
    require_cuda_build()
    with mode:
        return torch.empty(*shape, dtype=dtype, device=device)


def symbolic_size(
    hint: int, bounds: tuple[int, int] | None = None
) -> tuple[FakeTensorMode, int | torch.SymInt]:
    """A dynamic size, whose example is `hint` and which lies in `bounds`, and
    the fake mode of its shape environment, for the tensors of a graph compiled
    with it."""
    shape_env = ShapeEnv()
    symbol = shape_env.create_symbol(
        hint,
        ConstantSource("s0"),
        DimDynamic.DYNAMIC,
        bounds and StrictMinMaxConstraint(vr=ValueRanges(*bounds), warn_only=False),
    )
    mode = FakeTensorMode(shape_env=shape_env, allow_non_fake_inputs=True)
    return mode, shape_env.create_symintnode(symbol, hint=hint)


def helion_sources(
    fn: Callable[..., Any],
    *args: torch.Tensor,
    backend: str = "cute",
    autotune_effort: str = "none",
    **options: object,
) -> list[str]:
    """The Helion kernels helion.inductor writes for `fn` over the fake CUDA
    tensors `args` (cuda_tensor()), at `autotune_effort` (none by default),
    with Inductor's `options`."""
    return SOURCE_RE.findall(
        helion_output_code(
            fn, *args, backend=backend, autotune_effort=autotune_effort, **options
        )
    )


def helion_output_code(
    fn: Callable[..., Any],
    *args: torch.Tensor,
    backend: str = "cute",
    autotune_effort: str = "none",
    **options: object,
) -> str:
    """The output code (the kernels and the wrapper that calls them)
    helion.inductor writes for `fn`, as helion_sources() compiles it, its
    kernels at `autotune_effort` (rendered only: the kernels never run)."""
    from torch._inductor import config as inductor_config
    from torch._inductor.compile_fx import compile_fx
    from torch._inductor.graph import GraphLowering
    from torch._inductor.utils import fresh_cache
    from torch.fx.experimental.proxy_tensor import make_fx

    import helion.inductor

    codes: list[str] = []
    with (
        fake_cuda(),
        fresh_cache(),
        mock.patch.object(GraphLowering, "save_output_code", codes.append),
        inductor_config.patch({"cuda_backend": "helion", **options}),
        helion.inductor.config.patch(backend=backend, autotune_effort=autotune_effort),
        torch.no_grad(),
    ):
        with detect_fake_mode(args) or FAKE_MODE:
            gm = make_fx(fn)(*args)
        compile_fx(gm, list(args))
    return "\n".join(codes)


def inspect_schedule(
    inspect_graph: Callable[[GraphLowering], object],
    *,
    execute: bool = True,
    optimize: bool = False,
) -> Callable[..., Any]:
    """Run Inductor's scheduler on CPU and optionally execute the AOT graph."""

    def forward_compiler(
        gm: torch.fx.GraphModule, examples: list[torch.Tensor]
    ) -> Callable[..., Any]:
        if optimize:
            from torch._functorch.compile_utils import fx_graph_cse
            from torch._inductor.fx_passes.joint_graph import (
                constant_fold_uniform_value,
            )
            from torch._inductor.fx_passes.post_grad import remove_noop_ops

            gm.graph = fx_graph_cse(gm.graph)
            constant_fold_uniform_value(gm)
            remove_noop_ops(gm.graph)
            gm.graph.lint()
            gm.recompile()
        # Keep the symbols of the AOT graph, as compile_fx does. A new
        # ShapeEnv renames tensor sizes but leaves scalar operands alone.
        fake_mode = detect_fake_mode(examples)
        assert fake_mode is not None
        graph = GraphLowering(
            gm, examples, shape_env=fake_mode.shape_env, is_inference=True
        )
        with (
            V.set_fake_mode(fake_mode),
            V.set_graph_handler(graph),
            DebugContext(),
            _disable_current_modes(),
        ):
            graph.run(*examples)
            graph.init_wrapper_code()
            graph._update_scheduler()
            inspect_graph(graph)
        if not execute:
            # The example pointer table used to inspect tuning isn't live.
            return make_boxed_func(
                lambda *args: [torch.zeros(()) for _ in graph.graph_outputs]
            )
        return make_boxed_func(gm.forward)

    return aot_autograd(fw_compiler=forward_compiler)
