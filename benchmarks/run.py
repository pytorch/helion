"""Performance comparison between Helion, torch.compile, Triton, and PyTorch eager by leveraging TritonBench.

Currently supported kernels are listed in `KERNEL_MAPPINGS` in `benchmarks/run.py`.

Usage:
$ python benchmarks/run.py [tritonbench args...] [--kernel <kernel_name(s)>]

Example usage:
$ python benchmarks/run.py --metrics speedup,accuracy --kernel vector_add  # Runs vector_add kernel
$ python benchmarks/run.py --metrics speedup,accuracy --kernel vector_add,rms_norm  # Runs multiple kernels
$ python benchmarks/run.py --helion-backend cute --metrics speedup,accuracy --kernel gemm  # Runs using the CuTe backend
$ python benchmarks/run.py --metrics speedup,accuracy  # Runs all kernels

# On GPU-1, run first 1/4 of inputs for all kernels and save results to CSV in the current directory
$ CUDA_VISIBLE_DEVICES=1 python benchmarks/run.py --input-shard 1/4 --metrics accuracy,tflops,gbps,speedup --csv --output-dir ./

# Equally-spaced-k mode: Select 5 equally spaced inputs from all available inputs
$ python benchmarks/run.py --metrics speedup,accuracy --kernel softmax --input-sample-mode equally-spaced-k --num-inputs 5
"""

from __future__ import annotations

import argparse
import collections
from contextlib import contextmanager
from contextlib import nullcontext
from contextlib import suppress
import csv
import dataclasses
import datetime
import gc
import importlib.util
import itertools
import json
import logging
import math
import os
from pathlib import Path
from pprint import pformat
import shutil
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import cast

from tabulate import tabulate
import torch
from torch.utils._pytree import tree_leaves
from torch.utils._pytree import tree_map

from helion._compat import get_device_name
from helion._compile_time import enable as enable_compile_time
from helion._compile_time import get_total_time as get_compile_total_time
from helion._compile_time import reset as reset_compile_time
from helion._compiler.backend_registry import list_backends
from helion._testing import get_nvidia_gpu_model
from helion._utils import counters
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.metrics import register_post_autotune_hook
from helion.runtime.settings import _get_backend

logger: logging.Logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager

StrPath = str | os.PathLike[str]

if os.getenv("HELION_BENCHMARK_DISABLE_LOGGING", "0") == "1":
    logging.disable(logging.CRITICAL)


def is_cuda() -> bool:
    return torch.version.cuda is not None


IS_B200 = is_cuda() and get_nvidia_gpu_model() == "NVIDIA B200"


def log_tensor_metadata(args: tuple[object, ...], kwargs: dict[str, object]) -> None:
    structure = (args, kwargs)
    if not any(isinstance(leaf, torch.Tensor) for leaf in tree_leaves(structure)):
        return

    def describe_tensor(obj: object) -> object:
        if isinstance(obj, torch.Tensor):
            return {
                "shape": tuple(obj.shape),
                "stride": tuple(obj.stride()),
                "dtype": str(obj.dtype),
                "device": str(obj.device),
            }
        return obj

    described_args, described_kwargs = tree_map(describe_tensor, structure)

    logger.warning(
        "Input tensor metadata:\n%s",
        pformat({"args": described_args, "kwargs": described_kwargs}, indent=2),
    )


# Maximum number of inputs to use
MAX_NUM_INPUTS = 20
MAMBA2_LARGE_SHAPE = (64, 64, 1, 8192, 256, 64, 128)
MAMBA2_LARGE_SHAPE_MIN_FREE_MEMORY_BYTES = 100 * 1024**3

# These patches mutate TritonBench operator classes, so remember patched classes
# to avoid wrapping the same methods more than once in a long benchmark process.
_PATCHED_MAMBA_OPERATOR_CLASSES: set[type[Any]] = set()
_PATCHED_ROPE_OPERATOR_CLASSES: set[type[Any]] = set()
_PATCHED_GDN_OPERATOR_CLASSES: set[type[Any]] = set()
_STABILIZED_OPERATOR_CLASSES: set[type[Any]] = set()
_INPUT_SKIPPING_OPERATOR_CLASSES: set[type[Any]] = set()
# How many first inputs each operator class drops (skip_first_tritonbench_inputs).
_SKIPPED_FIRST_INPUTS: dict[type[Any], int] = {}

# KERNEL_MAPPINGS arguments that this script handles instead of passing them
# to TritonBench as flags.
HARNESS_OPERATOR_ARGS = frozenset(
    {"min_cuda_capability", "remove_flags", "skip_first_inputs"}
)

# TritonBench modes whose timed call runs a backward.
BACKWARD_MODES = frozenset({"bwd", "fwd_bwd"})

# TritonBench devices whose non-graph latency measurements of a backward are
# steadied (stabilize_non_graph_timing), the default --settle-seconds, and the
# length of a call (waited for) from which an implementation is not settled
# (settle).
STABILIZED_DEVICES = frozenset({"cuda", "xpu"})
DEFAULT_SETTLE_SECONDS = 1.0
SLOW_CALL_SECONDS = 1e-3

_RopeInput = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


@dataclasses.dataclass
class RunResult:
    model: str
    device: str
    shape: list[str]
    metrics: dict[str, list[float]]


def _mamba_valid_dA_cumsum_like(dt: torch.Tensor) -> torch.Tensor:
    # TritonBench PR #567 generates arbitrary random dA_cumsum values for the
    # Mamba2 operators, but mamba_ssm's optimized Triton kernels assume the real
    # Mamba invariant: dA_cumsum is cumulative negative decay, so it is
    # non-increasing within each chunk. Patch the pinned benchmark inputs here so
    # the handwritten baseline is compared on valid Mamba data.
    return torch.cumsum(-torch.rand_like(dt), dim=-1)


def patch_mamba2_tritonbench_inputs(operator_name: str, Operator: type[Any]) -> None:
    if operator_name not in {"mamba2_chunk_scan", "mamba2_chunk_state"}:
        return
    if Operator in _PATCHED_MAMBA_OPERATOR_CLASSES:
        return

    original_get_input_iter = Operator.get_input_iter

    def get_input_iter(self: object) -> Iterator[tuple[object, ...]]:
        for example_inputs in original_get_input_iter(self):
            if operator_name == "mamba2_chunk_scan":
                cb, x, dt, _dA_cumsum, C, prev_states, D = example_inputs
                shape = (
                    x.shape[0],
                    x.shape[2],
                    C.shape[2],
                    x.shape[1],
                    dt.shape[3],
                    x.shape[3],
                    C.shape[3],
                )
                if shape == MAMBA2_LARGE_SHAPE and x.device.type == "cuda":
                    free_memory, _ = torch.cuda.mem_get_info(x.device)
                    # Accuracy checks run TritonBench's eager baseline, which
                    # expands cb across heads and OOMs below this free-memory level.
                    if free_memory < MAMBA2_LARGE_SHAPE_MIN_FREE_MEMORY_BYTES:
                        continue
                dt = torch.rand_like(dt)
                dA_cumsum = _mamba_valid_dA_cumsum_like(dt)
                yield cb, x, dt, dA_cumsum, C, prev_states, D
            else:
                B, x, dt, _dA_cumsum = example_inputs
                shape = (
                    x.shape[0],
                    x.shape[2],
                    B.shape[2],
                    x.shape[1],
                    dt.shape[3],
                    x.shape[3],
                    B.shape[3],
                )
                if shape == MAMBA2_LARGE_SHAPE and x.device.type == "cuda":
                    free_memory, _ = torch.cuda.mem_get_info(x.device)
                    # Helion autotune for this shape consistently fails on H100
                    # (~80 GB) after the 5 prior shapes have left behind cached
                    # buffers and JIT state, even though the kernel + autotune
                    # work on a freshly-cleared GPU. Gate on free memory so the
                    # shape still runs on devices with >100 GB free (e.g. B200).
                    if free_memory < MAMBA2_LARGE_SHAPE_MIN_FREE_MEMORY_BYTES:
                        continue
                dA_cumsum = _mamba_valid_dA_cumsum_like(dt)
                yield B, x, dt, dA_cumsum

    Operator.get_input_iter = get_input_iter
    _PATCHED_MAMBA_OPERATOR_CLASSES.add(Operator)


def patch_rope_tritonbench_inputs(operator_name: str, Operator: type[Any]) -> None:
    if operator_name != "rope":
        return
    if Operator in _PATCHED_ROPE_OPERATOR_CLASSES:
        return

    operator_module = cast("Any", sys.modules[Operator.__module__])
    original_rotary_embedding = operator_module.LlamaRotaryEmbedding

    def llama_rotary_embedding(*args: object, **kwargs: object) -> torch.nn.Module:
        # pyrefly: ignore [missing-import]
        from transformers.models.llama.configuration_llama import LlamaConfig

        if args and isinstance(args[0], LlamaConfig):
            kwargs["config"] = args[0]
            args = args[1:]
        return original_rotary_embedding(*args, **kwargs)

    operator_module.LlamaRotaryEmbedding = llama_rotary_embedding

    if hasattr(Operator, "prepare_input"):
        # TritonBench before meta-pytorch/tritonbench@3f34a4e ("Yield input
        # tensors from get_input_iter for rope (#1214)"): each
        # @register_benchmark variant calls prepare_input(hidden_size,
        # seq_length) itself, which creates fresh random inputs on every
        # call. Cache per-shape so accuracy compares all implementations
        # against the baseline using the same q/k/cos/sin tensors, and
        # provide get_bwd_fn so backward benchmarks reuse fixed dq/dk
        # gradients instead of the base BenchmarkOperator's default.
        input_cache: dict[tuple[str, torch.dtype, int, int, int, int], _RopeInput] = {}
        original_prepare_input = Operator.prepare_input

        def prepare_input(
            self: object, hidden_size: int, seq_length: int
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ]:
            key = (
                str(self.device),  # pyrefly: ignore [missing-attribute]
                self.dtype,  # pyrefly: ignore [missing-attribute]
                self.num_q_heads,  # pyrefly: ignore [missing-attribute]
                self.num_kv_heads,  # pyrefly: ignore [missing-attribute]
                hidden_size,
                seq_length,
            )
            if key not in input_cache:
                q, k, cos, sin, pos_ids = original_prepare_input(
                    self, hidden_size, seq_length
                )
                q.retain_grad()
                k.retain_grad()
                input_cache[key] = (
                    q,
                    k,
                    cos,
                    sin,
                    pos_ids,
                    self.dq,  # pyrefly: ignore [missing-attribute]
                    self.dk,  # pyrefly: ignore [missing-attribute]
                )

            q, k, cos, sin, pos_ids, dq, dk = input_cache[key]
            self.q = q  # pyrefly: ignore [missing-attribute]
            self.k = k  # pyrefly: ignore [missing-attribute]
            self.dq = dq  # pyrefly: ignore [missing-attribute]
            self.dk = dk  # pyrefly: ignore [missing-attribute]
            return q, k, cos, sin, pos_ids

        def get_bwd_fn(
            self: object, fwd_fn: Callable[[], object]
        ) -> Callable[[], list[torch.Tensor]]:
            q = self.q  # pyrefly: ignore [missing-attribute]
            k = self.k  # pyrefly: ignore [missing-attribute]
            dq = self.dq  # pyrefly: ignore [missing-attribute]
            dk = self.dk  # pyrefly: ignore [missing-attribute]
            state: dict[str, object] = {}

            def bwd_fn() -> list[torch.Tensor]:
                if q.grad is not None:
                    q.grad = None
                if k.grad is not None:
                    k.grad = None
                if "outputs" not in state:
                    state["outputs"] = fwd_fn()
                outputs = cast("tuple[torch.Tensor, torch.Tensor]", state["outputs"])
                torch.autograd.backward(outputs, (dq, dk), retain_graph=True)
                return [q, k]

            return bwd_fn

        Operator.prepare_input = prepare_input
        Operator.get_bwd_fn = get_bwd_fn
    else:
        # The TritonBench that yields the tensors from get_input_iter times
        # torch.autograd.grad of q and k, which leaves q.grad and k.grad unset,
        # while its backward accuracy check reads them ("No gradients were
        # computed"); and its _save_for_backward draws new upstream gradients
        # dq, dk in every implementation's benchmark method. Keep the first
        # pair for all the implementations of an input (they get the same q
        # and k), and store what the timed closure computes as the .grad of
        # leaf views of q and k, which it returns: TritonBench's accuracy
        # check fills the tensors that the closure returns with NaN, unless
        # they are leaves that require grad, and q and k are not leaves.
        original_save_for_backward = Operator._save_for_backward

        def save_for_backward(
            self: Any,  # noqa: ANN401
            q: torch.Tensor,
            k: torch.Tensor,
        ) -> None:
            saved = self.__dict__.get("_helion_rope_upstream")
            if saved is None or saved[0] is not q or saved[1] is not k:
                original_save_for_backward(self, q, k)
                saved = (q, k, self.dq, self.dk)
                self._helion_rope_upstream = saved
            self.q, self.k, self.dq, self.dk = saved

        def grad_storing_bwd_fn(
            self: Any,  # noqa: ANN401
            fwd_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
        ) -> Callable[[], list[torch.Tensor]]:
            q_out, k_out = fwd_fn()
            q, k, dq, dk = self.q, self.k, self.dq, self.dk
            q_view, k_view = q.detach().requires_grad_(), k.detach().requires_grad_()

            def bwd_fn() -> list[torch.Tensor]:
                # Drop the last call's gradients first, as the timer drops
                # what TritonBench's closure returns.
                q_view.grad = k_view.grad = None
                q_view.grad, k_view.grad = torch.autograd.grad(
                    (q_out, k_out),
                    (q, k),
                    (dq, dk),
                    allow_unused=True,
                    retain_graph=True,
                )
                return [q_view, k_view]

            return bwd_fn

        Operator._save_for_backward = save_for_backward
        Operator.get_bwd_fn = grad_storing_bwd_fn

    _PATCHED_ROPE_OPERATOR_CLASSES.add(Operator)


# Tolerances of each gdn_fwd_h state, relative to the reference state: of
# the error's Frobenius norm and of its largest element (gdn_states_close).
GDN_STATE_RTOL = 0.1
GDN_STATE_MAX_RTOL = 0.2
# Elements of the states compared at once (gdn_states_close): their float64
# copies stay near 400 MB, where the whole output at batch 16 and seqlen 4096
# would take about 18 GB.
GDN_STATE_GROUP_ELEMENTS = 1 << 24


def gdn_states_close(output: torch.Tensor, reference: torch.Tensor) -> bool:
    """Whether every state ``h[b, chunk, head]`` (a dhead x dstate matrix) of a
    gdn_fwd_h output is close to the reference's: the error's Frobenius norm
    within ``GDN_STATE_RTOL`` of the state's, and its largest element within
    ``GDN_STATE_MAX_RTOL`` of the state's largest.

    The recurrence rounds ``h`` and ``v_new`` to bf16 every chunk, and a state
    element is a sum of terms far larger than itself, so a correct kernel's
    error follows the size of the state, not of the element: an elementwise
    ``allclose`` rejects exact float64 results and the eager reference itself
    under a 1e-4 change of the gates, and at seqlen 4096 the eager fp32 result
    and Helion's.  On TritonBench's six inputs, correct results (eager without
    tf32 or with the gates rounded through log2 units, Helion, FLA with
    log2-unit gates, float64 with and without the bf16 rounding points) stay
    below 0.04 and 0.1 of these measures.  A wrong gate convention (FLA as
    TritonBench calls it), an off-by-one chunk, a missing decay or term, or a
    zeroed state reach 1 or more of both, and a zeroed 16x16 tile (0.2% of a
    state) 0.26 or more of the second.  An all-zero reference state (the
    first chunk) must stay exactly zero, and both tensors must be finite and
    of the same dtype (as ``torch.allclose`` requires).  The measures are
    taken in float64, so large states cannot overflow them, over groups of
    whole states of about ``GDN_STATE_GROUP_ELEMENTS`` elements, so the
    float64 copies stay small.
    """
    if output.shape != reference.shape or output.dtype != reference.dtype:
        return False
    states = output.reshape(-1, *output.shape[-2:])
    reference_states = reference.reshape(-1, *reference.shape[-2:])
    group = max(
        1, GDN_STATE_GROUP_ELEMENTS // max(1, states.shape[-2] * states.shape[-1])
    )
    dims = (-2, -1)
    for output_group, reference_group in zip(
        states.split(group), reference_states.split(group), strict=True
    ):
        if (
            not torch.isfinite(output_group).all()
            or not torch.isfinite(reference_group).all()
        ):
            return False
        expected = reference_group.double()
        error = output_group.double() - expected
        for measure, rtol in (
            (torch.linalg.vector_norm, GDN_STATE_RTOL),
            (lambda x, dim: x.abs().amax(dim=dim), GDN_STATE_MAX_RTOL),
        ):
            if not (
                measure(error, dim=dims) <= rtol * measure(expected, dim=dims)
            ).all():
                return False
    return True


def patch_gdn_tritonbench(operator_name: str, Operator: type[Any]) -> None:
    if operator_name != "gdn_fwd_h":
        return
    if Operator in _PATCHED_GDN_OPERATOR_CLASSES:
        return

    original_get_shape_iter = Operator.get_shape_iter
    limit_mi350_inputs = torch.version.hip is not None and "gfx950" in (
        get_device_name() or ""
    )

    def get_shape_iter(self: object) -> Iterator[object]:
        for input_id, shape in enumerate(original_get_shape_iter(self)):
            # ROCm 7.1 segfaults when the MI350 benchmark advances to input 2.
            # Keep the two inputs that completed successfully while preserving
            # the full input set on other GPUs.
            if limit_mi350_inputs and input_id >= 2:
                break
            yield shape

    def accuracy(
        self: object,
        fn: Callable[[], torch.Tensor],
        baseline_fn: Callable[[], torch.Tensor],
    ) -> bool:
        return gdn_states_close(fn(), baseline_fn())

    Operator.get_shape_iter = get_shape_iter
    Operator.accuracy = accuracy
    _PATCHED_GDN_OPERATOR_CLASSES.add(Operator)


def skip_first_tritonbench_inputs(Operator: type[Any], count: int) -> None:
    """Make the operator's runs from now on drop its first ``count`` inputs.

    Unlike ``--input-id``, which TritonBench rejects with
    ``--input-sample-mode equally-spaced-k`` (Benchmark CI's mode), this
    works in every sample mode: the operator simply has fewer inputs. Every
    kernel mapping sets the count of its operator class before its run, 0
    when it skips none, as mappings share operator classes (a forward and its
    ``-bwd`` kernel). The wrapper skips for instances of that class only, so
    a subclass that inherits it keeps its own count.
    """
    _SKIPPED_FIRST_INPUTS[Operator] = count
    if count <= 0 or Operator in _INPUT_SKIPPING_OPERATOR_CLASSES:
        return
    get_input_iter = Operator.get_input_iter

    def skipping_get_input_iter(self: object) -> Iterator[object]:
        inputs = get_input_iter(self)
        if type(self) is not Operator:
            return inputs
        return itertools.islice(inputs, _SKIPPED_FIRST_INPUTS[Operator], None)

    Operator.get_input_iter = skipping_get_input_iter
    _INPUT_SKIPPING_OPERATOR_CLASSES.add(Operator)


def kernel_operator_args(mapping: tuple[Any, ...]) -> dict[str, Any]:
    """The arguments dict of a KERNEL_MAPPINGS entry (its last element, if any)."""
    return mapping[-1] if isinstance(mapping[-1], dict) else {}


def unsupported_hardware_reason(operator_args: dict[str, Any]) -> str | None:
    """Why this device cannot run a kernel whose KERNEL_MAPPINGS entry sets
    ``min_cuda_capability``, or None if it can (or the entry sets none)."""
    required = operator_args.get("min_cuda_capability")
    if required is None:
        return None
    major, minor = required
    needed = f"an NVIDIA GPU of compute capability {major}.{minor} or newer"
    if not (is_cuda() and torch.cuda.is_available()):
        return f"it needs {needed}, and this is {get_device_name() or 'no NVIDIA GPU'}"
    if torch.cuda.get_device_capability() < (major, minor):
        found = ".".join(map(str, torch.cuda.get_device_capability()))
        return f"it needs {needed}, and {get_device_name()} is {found}"
    return None


def tritonbench_mode_args(tritonbench_args: list[str]) -> argparse.Namespace:
    """TritonBench's ``--mode`` and mode flags among these arguments."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--mode", default="fwd")
    for flag in ("--bwd", "--fwd-bwd", "--fwd-no-grad"):
        parser.add_argument(flag, action="store_true")
    return parser.parse_known_args(tritonbench_args)[0]


def times_backward(tb_args: argparse.Namespace) -> bool:
    """Whether a TritonBench run with these parsed arguments times a backward.

    TritonBench runs each mode of ``--mode`` (a comma-separated list) in turn,
    and in each its operator takes the last of the ``--fwd``, ``--bwd``,
    ``--fwd-bwd`` and ``--fwd-no-grad`` flags given instead
    (``_translate_mode``; the pinned TritonBench has no ``--fwd``).
    """
    modes = set(tb_args.mode.split(","))
    for flag in ("fwd", "bwd", "fwd_bwd", "fwd_no_grad"):
        if getattr(tb_args, flag, False):
            modes = {flag}
    return not modes.isdisjoint(BACKWARD_MODES)


@contextmanager
def override_stale_capture_stream() -> Iterator[None]:
    """Let autograd capture a backward whose graph was recorded on another stream.

    TritonBench's backward closures run the forward on their first call, and
    that call is the runtime estimate on the default stream. The graph timer
    then captures the backward on a side stream. Since PyTorch 2.13
    (pytorch/pytorch#180090) autograd refuses that capture ("autograd node ...
    has a stale reference to the default stream (stream 0) from warmup")
    unless ``set_override_stale_capture_stream(True)`` redirects the recorded
    streams to the capturing one. The setting is process-global, so restore it
    afterwards. Older PyTorch has no such setting; the context does nothing.
    """
    set_override = getattr(
        torch.autograd.graph, "set_override_stale_capture_stream", None
    )
    if set_override is None:
        yield
        return
    # The getter came with the setting (pytorch/pytorch#180090).
    previous = bool(torch._C._override_stale_capture_stream())
    set_override(True)
    try:
        yield
    finally:
        set_override(previous)


def backward_graph_capture_error(device: str) -> str | None:
    """Why a backward cannot be timed in a CUDA graph here, or None if it can.

    Replays TritonBench's order on a small autograd graph: the forward on the
    current stream, a warm-up backward on a side stream, then capture through
    ``torch.cuda.graph`` (its private capture stream). The replayed graph must
    recompute the gradients: a backward that ran outside the capture would
    leave a graph that times nothing. Devices other than CUDA/HIP keep their
    own graph path and are not probed.
    """
    if device != "cuda" or not torch.cuda.is_available():
        return None
    try:
        with override_stale_capture_stream():
            x = torch.randn(64, 64, device=device, requires_grad=True)
            w = torch.randn(64, 64, device=device, requires_grad=True)
            dy = torch.randn(64, 64, device=device)
            y = torch.relu(x @ w)
            expected = torch.autograd.grad(y, (x, w), dy, retain_graph=True)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                y.backward(dy, retain_graph=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    x.grad = None
                    w.grad = None
                    y.backward(dy, retain_graph=True)
            torch.cuda.synchronize()
            grads = (x.grad, w.grad)
            for grad in grads:
                assert grad is not None
                grad.zero_()
            graph.replay()
            torch.cuda.synchronize()
            if not all(
                itertools.starmap(torch.allclose, zip(grads, expected, strict=True))
            ):
                return "the replayed graph does not recompute the gradients"
            graph.reset()
    except Exception as e:
        # Any failure means the benchmark has to be timed without graphs.
        first_line = str(e).partition("\n")[0]
        return f"{type(e).__name__}: {first_line}"
    return None


def call_untimed(
    fn: Callable[[], object], grad_to_none: list[torch.Tensor] | None
) -> None:
    """Call a benchmark function once, as TritonBench's timers do, and wait
    for the device, which bounds the queued work to one call."""
    for tensor in grad_to_none or ():
        tensor.grad = None
    fn()
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()


def settle(
    fn: Callable[[], object],
    grad_to_none: list[torch.Tensor] | None,
    seconds: float,
) -> None:
    """Call a benchmark function untimed for ``seconds``, unless its calls are
    slow: once neither of its first two calls took less than
    ``SLOW_CALL_SECONDS``, it gets no more.

    The untimed calls wait out a transient of host time (up to about 20 us per
    call of rms_norm's backward on an MI350 host, with the threads pinned),
    which is small against a call of a millisecond or more. When such a call
    is bound by device time, a second of untimed calls keeps the device busy,
    and that changes its timing: grouped_gemm's aten_grouped_mm baseline at
    about 4 ms read 5% slower after it on that host.
    """
    deadline = time.perf_counter() + seconds
    fastest = float("inf")
    for calls in itertools.count(1):
        if time.perf_counter() >= deadline:
            return
        start = time.perf_counter()
        call_untimed(fn, grad_to_none)
        fastest = min(fastest, time.perf_counter() - start)
        if calls >= 2 and fastest >= SLOW_CALL_SECONDS:
            return


def l3_domain_cpus(cpu: int) -> set[int] | None:
    """The CPUs that share ``cpu``'s last-level cache, or None where Linux's
    sysfs does not say."""
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list")
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    cpus: set[int] = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


@contextmanager
def threads_in_one_l3_domain() -> Iterator[None]:
    """Keep every thread of this process in the L3 domain of the CPU the
    calling thread runs on, and restore their CPU affinities afterwards.

    A backward hands its work to autograd's device thread and waits for it;
    on a CPU with several L3 domains (AMD EPYC CCDs), a call whose two threads
    sit in different domains took 1.6x the host time on an MI350 host. Threads
    started inside are confined too, until the context ends. Does nothing
    outside Linux or when the calling thread may only run in one domain
    anyway.
    """
    try:
        stat = Path("/proc/thread-self/stat").read_text()
        allowed = os.sched_getaffinity(0)
    except OSError:
        yield
        return
    cpu = int(stat.rsplit(")", 1)[1].split()[36])
    cpus = (l3_domain_cpus(cpu) or set()) & allowed
    if not cpus or cpus == allowed:
        yield
        return
    previous: dict[int, set[int]] = {}
    for tid in map(int, os.listdir("/proc/self/task")):
        with suppress(OSError):  # the thread exited meanwhile
            previous[tid] = os.sched_getaffinity(tid)
            os.sched_setaffinity(tid, cpus)
    try:
        yield
    finally:
        # Threads started meanwhile get the caller's former CPUs.
        for tid in map(int, os.listdir("/proc/self/task")):
            with suppress(OSError):
                os.sched_setaffinity(tid, previous.get(tid, allowed))


def stabilize_non_graph_timing(
    Operator: type[Any], settle_seconds: float, pin_threads: bool
) -> None:
    """Steady the host before each latency measurement of a backward taken
    without CUDA graphs: after an implementation's first call, keep the
    process's threads in one L3 domain (``pin_threads``) and, if its calls
    are fast, call it untimed for ``settle_seconds`` (``settle``) before
    TritonBench times it.

    Such a measurement charges host time, which dominates for small kernels,
    and TritonBench starts it right after the call in which Helion autotuned
    or another implementation compiled. Measured with rms_norm's backward on
    an MI350 host: whenever the main thread and autograd's device thread run
    in different L3 domains, a call takes ~95 instead of ~59 us of host time.
    After the process did something else for a while (an autotune that
    benchmarks in a subprocess, a compile, even a busy Python loop) the
    scheduler often places them apart and needs 0.1-0.5 s of calls to bring
    them together, and it moves them apart again now and then. Pinned to one
    domain, no 50 ms slice exceeded 75 us (18 of 360 did unpinned). A forward
    runs without autograd's device thread, and a graph replay times only
    device work, so those measurements are left alone. The settings are
    fixed for the process.
    """
    if (settle_seconds <= 0 and not pin_threads) or (
        Operator in _STABILIZED_OPERATOR_CLASSES
    ):
        return
    measure_latency = Operator._measure_latency

    def _measure_latency(
        self: Any,  # noqa: ANN401
        fn: Callable[[], object],
        warmup: int | None,
        rep: int | None,
        repcnt: int | None,
    ) -> object:
        if (
            self.use_cuda_graphs
            or self.device not in STABILIZED_DEVICES
            or self.mode.value not in BACKWARD_MODES
        ):
            return measure_latency(self, fn, warmup, rep, repcnt)
        grad_to_none = self.get_grad_to_none(self.example_inputs)
        # The first call autotunes or compiles, and the worker processes it
        # starts inherit the caller's CPU affinity: make it before pinning.
        call_untimed(fn, grad_to_none)
        with threads_in_one_l3_domain() if pin_threads else nullcontext():
            settle(fn, grad_to_none, settle_seconds)
            return measure_latency(self, fn, warmup, rep, repcnt)

    Operator._measure_latency = _measure_latency
    _STABILIZED_OPERATOR_CLASSES.add(Operator)


def settle_seconds_arg(text: str) -> float:
    """``--settle-seconds``: a finite, non-negative number of seconds."""
    seconds = float(text)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError(f"not a duration in seconds: {text!r}")
    return seconds


def helion_benchmark_method_name(func_name: str) -> str:
    prefix = "helion_"
    return func_name if func_name.startswith(prefix) else f"{prefix}{func_name}"


# Maps tritonbench op names to Helion kernel examples
# Can map to a single kernel or a list of kernel variants
# Format options:
#   - Single kernel: (tritonbench_module, helion_module, helion_func)
#   - Single kernel with args: (tritonbench_module, helion_module, helion_func, args_dict)
#   - Multiple kernels: (tritonbench_module, [(helion_module, helion_func), ...])
#   - Multiple kernels with args: (tritonbench_module, [(helion_module, helion_func), ...], args_dict)
# pyrefly: ignore [bad-assignment]
KERNEL_MAPPINGS: dict[str, tuple[str, ...]] = {
    # <tritonbench_op_name>: (<tritonbench_module_path>, <helion_kernel_module_path>, <helion_kernel_function_name>)
    "vector_add": ("tritonbench.operators.vector_add.operator", "examples.add", "add"),
    "addmm": (
        "tritonbench.operators.addmm.operator",
        "examples.matmul",
        "addmm_tritonbench",
    ),
    "addmm-bwd": (
        "tritonbench.operators.addmm.operator",
        "examples.matmul",
        "addmm_tritonbench",
    ),
    "geglu": (
        "tritonbench.operators.geglu.operator",
        "examples.geglu",
        "geglu_tritonbench",
    ),
    "swiglu": (
        "tritonbench.operators.swiglu.operator",
        "examples.swiglu",
        "swiglu_tritonbench",
    ),
    "swiglu-bwd": (
        "tritonbench.operators.swiglu.operator",
        "examples.swiglu",
        "swiglu_tritonbench",
    ),
    "jsd": (
        "tritonbench.operators.jsd.operator",
        "examples.jsd",
        "jsd_tritonbench",
    ),
    "kl_div": (
        "tritonbench.operators.kl_div.operator",
        "examples.kl_div",
        "kl_div_tritonbench",
    ),
    "ragged_attention": (
        "tritonbench.operators.ragged_attention.operator",
        "examples.jagged_hstu_attn",
        "ragged_attention_tritonbench",
        {"target_size": 0},
    ),
    "embedding": (
        "tritonbench.operators.embedding.operator",
        "examples.embedding",
        "embedding_tritonbench",
    ),
    "vector_exp": (
        "tritonbench.operators.vector_exp.operator",
        "examples.exp",
        "exp_tritonbench",
    ),
    "vector_exp-bwd": (
        "tritonbench.operators.vector_exp.operator",
        "examples.exp",
        "exp_tritonbench",
    ),
    "rms_norm": (
        "tritonbench.operators.rms_norm.operator",
        "examples.rms_norm",
        "rms_norm_tritonbench",
    ),
    "rms_norm-bwd": (
        "tritonbench.operators.rms_norm.operator",
        "examples.rms_norm",
        "rms_norm_tritonbench",
        {
            "num_inputs": 5,  # rms_norm-bwd has 6 inputs total but last input raises Triton OOM at default config: https://github.com/pytorch/helion/issues/711
            # Benchmark CI publishes this kernel's timings without graphs, which
            # include host time. Graph capture works (backward_graph_capture_error)
            # but would time something else.
            "remove_flags": ["--cudagraph"],
        },
    ),
    "rope": (
        "tritonbench.operators.rope.operator",
        "examples.rope",
        "rope_tritonbench",
        {
            "num_inputs": 5,  # rope autotune takes long time on Benchmark CI, so use fewer inputs instead.
        },
    ),
    "rope-bwd": (
        "tritonbench.operators.rope.operator",
        "examples.rope",
        "rope_tritonbench",
        {
            # In a CUDA graph the backward is not timed: on an MI350 the eager
            # baseline read 2e-06 ms and failed the gradient check ("baseline
            # has grad=False"). Likely cause: TritonBench's graph timer detaches
            # each grad_to_none tensor in place, and rope's are the non-leaf
            # q and k of the input.
            "remove_flags": ["--cudagraph"],
        },
    ),
    "sum": ("tritonbench.operators.sum.operator", "examples.sum", "sum_tritonbench"),
    "softmax": (
        "tritonbench.operators.softmax.operator",
        "examples.softmax",
        "softmax_tritonbench",
    ),
    "softmax-bwd": (
        "tritonbench.operators.softmax.operator",
        "examples.softmax",
        "softmax_tritonbench",
    ),
    "jagged_mean": (
        "tritonbench.operators.jagged_mean.operator",
        "examples.jagged_mean",
        "jagged_mean_tritonbench",
        {},
    ),
    "fp8_gemm": (
        "tritonbench.operators.fp8_gemm.fp8_gemm",
        "examples.fp8_gemm",
        "fp8_gemm_tritonbench",
        {
            "num_inputs": 10,  # fp8_gemm takes long time on Benchmark CI, so use fewer inputs instead.
        },
    ),
    "flash_attention": (
        "tritonbench.operators.flash_attention.operator",
        "examples.attention",
        "attention",
        {
            "d_head": 128,  # Set default head dimension to 128 for TLX attention compatibility
            "num_inputs": 6,  # flash_attention takes long time on Benchmark CI, so use fewer inputs instead.
        },
    ),
    "cross_entropy": (
        "tritonbench.operators.cross_entropy.operator",
        "examples.cross_entropy",
        "cross_entropy",
        {},
    ),
    "fp8_attention": (
        "tritonbench.operators.fp8_attention.operator",
        "examples.fp8_attention",
        "fp8_attention_tritonbench",
        {
            "num_inputs": 10,  # fp8_attention takes long time on Benchmark CI, so use fewer inputs instead.
        },
    ),
    "layer_norm": (
        "tritonbench.operators.layer_norm.operator",
        "examples.layer_norm",
        "layer_norm_tritonbench",
    ),
    "layer_norm-bwd": (
        "tritonbench.operators.layer_norm.operator",
        "examples.layer_norm",
        "layer_norm_tritonbench",
        {
            "num_inputs": 10,  # layer_norm-bwd takes long time on Benchmark CI, so use fewer inputs instead.
            # As for rms_norm-bwd: Benchmark CI's timings of it are without graphs.
            "remove_flags": ["--cudagraph"],
        },
    ),
    "jagged_softmax": (
        "tritonbench.operators.jagged_softmax.operator",
        "examples.jagged_softmax",
        "jagged_softmax_tritonbench",
    ),
    "grouped_gemm": (
        "tritonbench.operators.grouped_gemm.operator",
        [
            # Packs the inputs in every timed call, as the CI baseline
            # aten_grouped_mm does.
            ("examples.grouped_gemm", "grouped_gemm_jagged_persistent_tritonbench"),
            # Packs them once, as preprocessed_aten_grouped_mm does. Benchmark
            # CI runs the implementations whose names start with one of the
            # -speedup entries of KERNEL_METRIC_MAPPINGS, which leave this one
            # out (--list-impls-for-benchmark-ci, --only-match-mode
            # prefix-with-baseline).
            (
                "examples.grouped_gemm",
                "grouped_gemm_jagged_persistent_preprocessed_tritonbench",
            ),
        ],
        {
            "num_inputs": 6,  # grouped_gemm takes long time on Benchmark CI, so use fewer inputs instead.
            # tritonbench's torch_compile_grouped_gemm recompiles during CUDA graph
            # capture, causing "Offset increment outside graph capture" errors.
            "remove_flags": ["--cudagraph"],
        },
    ),
    "fused_linear_jsd": (
        "tritonbench.operators.fused_linear_jsd.operator",
        "examples.fused_linear_jsd",
        "fused_linear_jsd_fwd_tritonbench",
    ),
    # Multiple kernel variants:
    "gemm": (
        "tritonbench.operators.gemm.operator",
        "examples.matmul",
        "matmul_tritonbench",
        {
            "num_inputs": 8,  # gemm takes long time on Benchmark CI, so use fewer inputs instead.
            "non_square": "",  # use --non-square shapes
            # gemm b200 can have noisy results from throttling. Not on XPU: a
            # timing-enabled Event.record() there costs ~200us of host time,
            # growing with the number of outstanding events, so the thousands
            # of iterations in a 3 s window inflate the recorded timings.
            **({} if torch.xpu.is_available() else {"rep": "3000"}),
        },
    ),
    "gemm-bwd": (
        "tritonbench.operators.gemm.operator",
        "examples.matmul",
        "matmul_tritonbench",
        {
            "num_inputs": 10,  # gemm-bwd takes long time on Benchmark CI, so use fewer inputs instead.
        },
    ),
    "welford": (
        "tritonbench.operators.welford.operator",
        "examples.welford",
        "welford",
        {
            # Welford autotuning takes ~15+ minutes per shape on MI350.
            "num_inputs": 3,
        },
    ),
    "gather_gemv": (
        "tritonbench.operators.gather_gemv.operator",
        "examples.gather_gemv",
        "gather_gemv_tritonbench",
    ),
    "int4_gemm": (
        "tritonbench.operators.int4_gemm.int4_gemm",
        "examples.int4_gemm",
        "int4_gemm_tritonbench",
        {
            "num_inputs": 10,  # int4_gemm takes long time on Benchmark CI, so use fewer inputs instead.
        },
    ),
    "jagged_layer_norm": (
        "tritonbench.operators.jagged_layer_norm.operator",
        "examples.jagged_layer_norm",
        "jagged_layer_norm_tritonbench",
    ),
    "jagged_sum": (
        "tritonbench.operators.jagged_sum.operator",
        "examples.jagged_sum",
        "jagged_sum_tritonbench",
    ),
    "low_mem_dropout": (
        "tritonbench.operators.low_mem_dropout.operator",
        "examples.low_mem_dropout",
        "low_mem_dropout_tritonbench",
    ),
    "bf16xint16_gemm": (
        "tritonbench.operators.bf16xint16_gemm.bf16xint16_gemm",
        "examples.bf16xint16_gemm",
        "bf16xint16_gemm_tritonbench",
    ),
    "blackwell_attentions": (
        "tritonbench.operators.blackwell_attentions.operator",
        "examples.blackwell_attention",
        "blackwell_attention_tritonbench",
        {
            "d_head": 128,  # Set default head dimension to 128 for TLX attention compatibility
            "num_inputs": 6,  # flash_attention takes long time on Benchmark CI, so use fewer inputs instead.
            # The first input (SeqLen 128) is shorter than the pinned Blackwell
            # forward config's 256-row tile.
            "skip_first_inputs": 1,
            # The kernel uses Blackwell-only PTX (mul.f32x2).
            "min_cuda_capability": (10, 0),
        },
    ),
    "mamba2_chunk_scan": (
        "tritonbench.operators.mamba2_chunk_scan.operator",
        "examples.mamba2_chunk_scan",
        "helion_mamba2_chunk_scan_kernel",
    ),
    "mamba2_chunk_state": (
        "tritonbench.operators.mamba2_chunk_state.operator",
        "examples.mamba2_chunk_state",
        "helion_mamba2_chunk_state_kernel",
    ),
    "gdn_fwd_h": (
        "tritonbench.operators.gdn_fwd_h.operator",
        "examples.gdn_fwd_h",
        "helion_gdn_fwd_h_tb",
        {
            # GDN is dot-heavy; compare all implementations against PyTorch's
            # high-throughput CUDA matmul precision instead of strict fp32 einsums.
            "precision": "tf32",
        },
    ),
    "flex_attention": (
        "tritonbench.operators.flex_attention.operator",
        "examples.flex_attention",
        "flex_attention_tritonbench",
    ),
}


KERNEL_METRIC_MAPPINGS: dict[str, dict[str, str]] = {
    "vector_add": {
        "torch_add": "baseline",
        "triton_add-speedup": "triton_speedup",
        "triton_add-accuracy": "triton_accuracy",
        "torch_compile_add-speedup": "torch_compile_speedup",
        "torch_compile_add-accuracy": "torch_compile_accuracy",
        "helion_add-speedup": "helion_speedup",
        "helion_add-accuracy": "helion_accuracy",
        "helion_add-latency": "helion_latency_ms",
    },
    "vector_exp": {
        "torch_exp": "baseline",
        "triton_exp-speedup": "triton_speedup",
        "triton_exp-accuracy": "triton_accuracy",
        "torch_compile_exp-speedup": "torch_compile_speedup",
        "torch_compile_exp-accuracy": "torch_compile_accuracy",
        "helion_exp_tritonbench-speedup": "helion_speedup",
        "helion_exp_tritonbench-accuracy": "helion_accuracy",
        "helion_exp_tritonbench-latency": "helion_latency_ms",
    },
    "vector_exp-bwd": {
        "torch_exp": "baseline",
        "triton_exp-speedup": "triton_speedup",
        "triton_exp-accuracy": "triton_accuracy",
        "torch_compile_exp-speedup": "torch_compile_speedup",
        "torch_compile_exp-accuracy": "torch_compile_accuracy",
        "helion_exp_tritonbench-speedup": "helion_speedup",
        "helion_exp_tritonbench-accuracy": "helion_accuracy",
        "helion_exp_tritonbench-latency": "helion_latency_ms",
    },
    "sum": {
        "torch_sum": "baseline",
        "triton_sum-speedup": "triton_speedup",
        "triton_sum-accuracy": "triton_accuracy",
        "torch_compile_sum-speedup": "torch_compile_speedup",
        "torch_compile_sum-accuracy": "torch_compile_accuracy",
        "helion_sum_tritonbench-speedup": "helion_speedup",
        "helion_sum_tritonbench-accuracy": "helion_accuracy",
        "helion_sum_tritonbench-latency": "helion_latency_ms",
    },
    "layer_norm": {
        "torch_layer_norm": "baseline",
        "liger_layer_norm-speedup": "triton_speedup",
        "liger_layer_norm-accuracy": "triton_accuracy",
        "torch_compile_layer_norm-speedup": "torch_compile_speedup",
        "torch_compile_layer_norm-accuracy": "torch_compile_accuracy",
        "helion_layer_norm_tritonbench-speedup": "helion_speedup",
        "helion_layer_norm_tritonbench-accuracy": "helion_accuracy",
        "helion_layer_norm_tritonbench-latency": "helion_latency_ms",
    },
    "layer_norm-bwd": {
        "torch_layer_norm": "baseline",
        "liger_layer_norm-speedup": "triton_speedup",
        "liger_layer_norm-accuracy": "triton_accuracy",
        "torch_compile_layer_norm-speedup": "torch_compile_speedup",
        "torch_compile_layer_norm-accuracy": "torch_compile_accuracy",
        "helion_layer_norm_tritonbench-speedup": "helion_speedup",
        "helion_layer_norm_tritonbench-accuracy": "helion_accuracy",
        "helion_layer_norm_tritonbench-latency": "helion_latency_ms",
    },
    "softmax": {
        "naive_softmax": "baseline",
        "triton_softmax-speedup": "triton_speedup",
        "triton_softmax-accuracy": "triton_accuracy",
        "torch_compile_softmax-speedup": "torch_compile_speedup",
        "torch_compile_softmax-accuracy": "torch_compile_accuracy",
        "helion_softmax_tritonbench-speedup": "helion_speedup",
        "helion_softmax_tritonbench-accuracy": "helion_accuracy",
        "helion_softmax_tritonbench-latency": "helion_latency_ms",
    },
    "softmax-bwd": {
        "naive_softmax": "baseline",
        "triton_softmax-speedup": "triton_speedup",
        "triton_softmax-accuracy": "triton_accuracy",
        "torch_compile_softmax-speedup": "torch_compile_speedup",
        "torch_compile_softmax-accuracy": "torch_compile_accuracy",
        "helion_softmax_tritonbench-speedup": "helion_speedup",
        "helion_softmax_tritonbench-accuracy": "helion_accuracy",
        "helion_softmax_tritonbench-latency": "helion_latency_ms",
    },
    "rms_norm": {
        "llama_rms": "baseline",
        "liger_rms-speedup": "triton_speedup",
        "liger_rms-accuracy": "triton_accuracy",
        "torch_compile_rms-speedup": "torch_compile_speedup",
        "torch_compile_rms-accuracy": "torch_compile_accuracy",
        "helion_rms_norm_tritonbench-speedup": "helion_speedup",
        "helion_rms_norm_tritonbench-accuracy": "helion_accuracy",
        "helion_rms_norm_tritonbench-latency": "helion_latency_ms",
    },
    "rms_norm-bwd": {
        "llama_rms": "baseline",
        "liger_rms-speedup": "triton_speedup",
        "liger_rms-accuracy": "triton_accuracy",
        "torch_compile_rms-speedup": "torch_compile_speedup",
        "torch_compile_rms-accuracy": "torch_compile_accuracy",
        "helion_rms_norm_tritonbench-speedup": "helion_speedup",
        "helion_rms_norm_tritonbench-accuracy": "helion_accuracy",
        "helion_rms_norm_tritonbench-latency": "helion_latency_ms",
    },
    "rope": {
        "apply_rotary_pos_emb": "baseline",
        "liger_rotary_pos_emb-speedup": "triton_speedup",
        "liger_rotary_pos_emb-accuracy": "triton_accuracy",
        "torch_compile_rotary_pos_emb_full_op-speedup": "torch_compile_speedup",
        "torch_compile_rotary_pos_emb_full_op-accuracy": "torch_compile_accuracy",
        "helion_rope_tritonbench-speedup": "helion_speedup",
        "helion_rope_tritonbench-accuracy": "helion_accuracy",
        "helion_rope_tritonbench-latency": "helion_latency_ms",
    },
    "rope-bwd": {
        "apply_rotary_pos_emb": "baseline",
        "liger_rotary_pos_emb-speedup": "triton_speedup",
        "liger_rotary_pos_emb-accuracy": "triton_accuracy",
        "torch_compile_rotary_pos_emb_full_op-speedup": "torch_compile_speedup",
        "torch_compile_rotary_pos_emb_full_op-accuracy": "torch_compile_accuracy",
        "helion_rope_tritonbench-speedup": "helion_speedup",
        "helion_rope_tritonbench-accuracy": "helion_accuracy",
        "helion_rope_tritonbench-latency": "helion_latency_ms",
    },
    "cross_entropy": {
        "cross_entropy_loss": "baseline",
        "liger_cross_entropy_loss-speedup": "triton_speedup",
        "liger_cross_entropy_loss-accuracy": "triton_accuracy",
        "torch_compile_cross_entropy_loss-speedup": "torch_compile_speedup",
        "torch_compile_cross_entropy_loss-accuracy": "torch_compile_accuracy",
        "helion_cross_entropy-speedup": "helion_speedup",
        "helion_cross_entropy-accuracy": "helion_accuracy",
        "helion_cross_entropy-latency": "helion_latency_ms",
    },
    "geglu": {
        "torch_geglu": "baseline",
        "liger_geglu-speedup": "triton_speedup",
        "liger_geglu-accuracy": "triton_accuracy",
        "torch_compile_geglu-speedup": "torch_compile_speedup",
        "torch_compile_geglu-accuracy": "torch_compile_accuracy",
        "helion_geglu_tritonbench-speedup": "helion_speedup",
        "helion_geglu_tritonbench-accuracy": "helion_accuracy",
        "helion_geglu_tritonbench-latency": "helion_latency_ms",
    },
    "swiglu": {
        "torch_swiglu": "baseline",
        "liger_swiglu-speedup": "triton_speedup",
        "liger_swiglu-accuracy": "triton_accuracy",
        "torch_compile_swiglu-speedup": "torch_compile_speedup",
        "torch_compile_swiglu-accuracy": "torch_compile_accuracy",
        "helion_swiglu_tritonbench-speedup": "helion_speedup",
        "helion_swiglu_tritonbench-accuracy": "helion_accuracy",
        "helion_swiglu_tritonbench-latency": "helion_latency_ms",
    },
    "swiglu-bwd": {
        "torch_swiglu": "baseline",
        "liger_swiglu-speedup": "triton_speedup",
        "liger_swiglu-accuracy": "triton_accuracy",
        "torch_compile_swiglu-speedup": "torch_compile_speedup",
        "torch_compile_swiglu-accuracy": "torch_compile_accuracy",
        "helion_swiglu_tritonbench-speedup": "helion_speedup",
        "helion_swiglu_tritonbench-accuracy": "helion_accuracy",
        "helion_swiglu_tritonbench-latency": "helion_latency_ms",
    },
    "jsd": {
        "torch_jsd": "baseline",
        "liger_jsd-speedup": "triton_speedup",
        "liger_jsd-accuracy": "triton_accuracy",
        "torch_compile_jsd-speedup": "torch_compile_speedup",
        "torch_compile_jsd-accuracy": "torch_compile_accuracy",
        "helion_jsd_tritonbench-speedup": "helion_speedup",
        "helion_jsd_tritonbench-accuracy": "helion_accuracy",
        "helion_jsd_tritonbench-latency": "helion_latency_ms",
    },
    "welford": {
        "eager_layer_norm": "baseline",
        "triton_welford-speedup": "triton_speedup",
        "triton_welford-accuracy": "triton_accuracy",
        "torch_compile_welford-speedup": "torch_compile_speedup",
        "torch_compile_welford-accuracy": "torch_compile_accuracy",
        "helion_welford-speedup": "helion_speedup",
        "helion_welford-accuracy": "helion_accuracy",
        "helion_welford-latency": "helion_latency_ms",
    },
    "kl_div": {
        "torch_kl_div": "baseline",
        "liger_kl_div-speedup": "triton_speedup",
        "liger_kl_div-accuracy": "triton_accuracy",
        "torch_compile_kl_div-speedup": "torch_compile_speedup",
        "torch_compile_kl_div-accuracy": "torch_compile_accuracy",
        "helion_kl_div_tritonbench-speedup": "helion_speedup",
        "helion_kl_div_tritonbench-accuracy": "helion_accuracy",
        "helion_kl_div_tritonbench-latency": "helion_latency_ms",
    },
    "gather_gemv": {
        "eager_gather_gemv": "baseline",
        "triton_gather_gemv-speedup": "triton_speedup",
        "triton_gather_gemv-accuracy": "triton_accuracy",
        "torch_compile_gather_gemv-speedup": "torch_compile_speedup",
        "torch_compile_gather_gemv-accuracy": "torch_compile_accuracy",
        "helion_gather_gemv_tritonbench-speedup": "helion_speedup",
        "helion_gather_gemv_tritonbench-accuracy": "helion_accuracy",
        "helion_gather_gemv_tritonbench-latency": "helion_latency_ms",
    },
    "int4_gemm": {
        "preprocessed_eager_int4_gemm": "baseline",
        "preprocessed_triton_int4_gemm-speedup": "triton_speedup",
        "preprocessed_triton_int4_gemm-accuracy": "triton_accuracy",
        "preprocessed_torch_compile_int4_gemm-speedup": "torch_compile_speedup",
        "preprocessed_torch_compile_int4_gemm-accuracy": "torch_compile_accuracy",
        "helion_int4_gemm_tritonbench-speedup": "helion_speedup",
        "helion_int4_gemm_tritonbench-accuracy": "helion_accuracy",
        "helion_int4_gemm_tritonbench-latency": "helion_latency_ms",
    },
    "grouped_gemm": {
        "aten_grouped_mm": "baseline",
        "triton_grouped_gemm-speedup": "triton_speedup",
        "triton_grouped_gemm-accuracy": "triton_accuracy",
        "torch_compile_grouped_gemm-speedup": "torch_compile_speedup",
        "torch_compile_grouped_gemm-accuracy": "torch_compile_accuracy",
        "helion_grouped_gemm_jagged_persistent_tritonbench-speedup": "helion_speedup",
        "helion_grouped_gemm_jagged_persistent_tritonbench-accuracy": "helion_accuracy",
        "helion_grouped_gemm_jagged_persistent_tritonbench-latency": "helion_latency_ms",
    },
    "jagged_layer_norm": {
        "torch_compile_nested_tensor_integration-speedup": "torch_compile_speedup",
        "torch_compile_nested_tensor_integration-accuracy": "torch_compile_accuracy",
        "helion_jagged_layer_norm_tritonbench-speedup": "helion_speedup",
        "helion_jagged_layer_norm_tritonbench-accuracy": "helion_accuracy",
        "helion_jagged_layer_norm_tritonbench-latency": "helion_latency_ms",
    },
    "jagged_sum": {
        "triton_jagged_sum_no_pad_simple_fused-speedup": "triton_speedup",
        "triton_jagged_sum_no_pad_simple_fused-accuracy": "triton_accuracy",
        "torch_compile_nested_tensor_integration-speedup": "torch_compile_speedup",
        "torch_compile_nested_tensor_integration-accuracy": "torch_compile_accuracy",
        "helion_jagged_sum_tritonbench-speedup": "helion_speedup",
        "helion_jagged_sum_tritonbench-accuracy": "helion_accuracy",
        "helion_jagged_sum_tritonbench-latency": "helion_latency_ms",
    },
    "addmm": {
        "aten_addmm": "baseline",
        "triton_addmm-speedup": "triton_speedup",
        "triton_addmm-accuracy": "triton_accuracy",
        "pt2_addmm_maxautotune-speedup": "torch_compile_speedup",
        "pt2_addmm_maxautotune-accuracy": "torch_compile_accuracy",
        "helion_addmm_tritonbench-speedup": "helion_speedup",
        "helion_addmm_tritonbench-accuracy": "helion_accuracy",
        "helion_addmm_tritonbench-latency": "helion_latency_ms",
    },
    "addmm-bwd": {
        "aten_addmm": "baseline",
        "triton_addmm-speedup": "triton_speedup",
        "triton_addmm-accuracy": "triton_accuracy",
        "pt2_addmm_maxautotune-speedup": "torch_compile_speedup",
        "pt2_addmm_maxautotune-accuracy": "torch_compile_accuracy",
        "helion_addmm_tritonbench-speedup": "helion_speedup",
        "helion_addmm_tritonbench-accuracy": "helion_accuracy",
        "helion_addmm_tritonbench-latency": "helion_latency_ms",
    },
    # "ragged_attention": {
    #     "triton_ragged_attention-speedup": "triton_speedup",
    #     "triton_ragged_attention-accuracy": "triton_accuracy",
    #     "torch_compile_ragged_attention-speedup": "torch_compile_speedup",
    #     "torch_compile_ragged_attention-accuracy": "torch_compile_accuracy",
    #     "helion_ragged_attention_tritonbench-speedup": "helion_speedup",
    #     "helion_ragged_attention_tritonbench-accuracy": "helion_accuracy",
    # },
    "embedding": {
        "torch_embedding": "baseline",
        "liger_embedding-speedup": "triton_speedup",
        "liger_embedding-accuracy": "triton_accuracy",
        "torch_compile_embedding-speedup": "torch_compile_speedup",
        "torch_compile_embedding-accuracy": "torch_compile_accuracy",
        "helion_embedding_tritonbench-speedup": "helion_speedup",
        "helion_embedding_tritonbench-accuracy": "helion_accuracy",
        "helion_embedding_tritonbench-latency": "helion_latency_ms",
    },
    "jagged_mean": {
        "torch_jagged_mean_torch_sum": "baseline",
        "triton_jagged_mean_variable_length_loop-speedup": "triton_speedup",
        "triton_jagged_mean_variable_length_loop-accuracy": "triton_accuracy",
        "torch_compile_jagged_mean_torch_sum-speedup": "torch_compile_speedup",
        "torch_compile_jagged_mean_torch_sum-accuracy": "torch_compile_accuracy",
        "helion_jagged_mean_tritonbench-speedup": "helion_speedup",
        "helion_jagged_mean_tritonbench-accuracy": "helion_accuracy",
        "helion_jagged_mean_tritonbench-latency": "helion_latency_ms",
    },
    "flash_attention": {
        "sdpa": "baseline",
        "triton_tutorial_flash_v2_tma_ws_persistent-speedup": "triton_speedup",
        "triton_tutorial_flash_v2_tma_ws_persistent-accuracy": "triton_accuracy",
        "flex_attention-speedup": "torch_compile_speedup",
        "flex_attention-accuracy": "torch_compile_accuracy",
        "helion_attention-speedup": "helion_speedup",
        "helion_attention-accuracy": "helion_accuracy",
        "helion_attention-latency": "helion_latency_ms",
    },
    "fp8_attention": {
        "triton_flash_v2": "baseline",
        "triton_flash_v2_ws-speedup": "triton_speedup",
        "triton_flash_v2_ws-accuracy": "triton_accuracy",
        "helion_fp8_attention_tritonbench-speedup": "helion_speedup",
        "helion_fp8_attention_tritonbench-accuracy": "helion_accuracy",
        "helion_fp8_attention_tritonbench-latency": "helion_latency_ms",
    },
    "jagged_softmax": {
        "torch_jagged_softmax_torch_sum": "baseline",
        "triton_jagged_softmax_variable_length_loop-speedup": "triton_speedup",
        "triton_jagged_softmax_variable_length_loop-accuracy": "triton_accuracy",
        "torch_compile_jagged_softmax_torch_sum-speedup": "torch_compile_speedup",
        "torch_compile_jagged_softmax_torch_sum-accuracy": "torch_compile_accuracy",
        "helion_jagged_softmax_tritonbench-speedup": "helion_speedup",
        "helion_jagged_softmax_tritonbench-accuracy": "helion_accuracy",
        "helion_jagged_softmax_tritonbench-latency": "helion_latency_ms",
    },
    "fused_linear_jsd": {
        "torch_lm_head_jsd": "baseline",
        "triton_fused_linear_jsd-speedup": "triton_speedup",
        "triton_fused_linear_jsd-accuracy": "triton_accuracy",
        "torch_compile_fused_linear_jsd-speedup": "torch_compile_speedup",
        "torch_compile_fused_linear_jsd-accuracy": "torch_compile_accuracy",
        "helion_fused_linear_jsd_fwd_tritonbench-speedup": "helion_speedup",
        "helion_fused_linear_jsd_fwd_tritonbench-accuracy": "helion_accuracy",
        "helion_fused_linear_jsd_fwd_tritonbench-latency": "helion_latency_ms",
    },
    "gemm": {
        "aten_matmul": "baseline",
        "triton_tutorial_matmul-speedup": "triton_speedup",
        "triton_tutorial_matmul-accuracy": "triton_accuracy",
        "pt2_triton_matmul-speedup": "torch_compile_speedup",
        "pt2_triton_matmul-accuracy": "torch_compile_accuracy",
        "helion_matmul_tritonbench-speedup": "helion_speedup",
        "helion_matmul_tritonbench-accuracy": "helion_accuracy",
        "helion_matmul_tritonbench-latency": "helion_latency_ms",
    },
    "gemm-bwd": {
        "aten_matmul": "baseline",
        "triton_tutorial_matmul-speedup": "triton_speedup",
        "triton_tutorial_matmul-accuracy": "triton_accuracy",
        "pt2_triton_matmul-speedup": "torch_compile_speedup",
        "pt2_triton_matmul-accuracy": "torch_compile_accuracy",
        "helion_matmul_tritonbench-speedup": "helion_speedup",
        "helion_matmul_tritonbench-accuracy": "helion_accuracy",
        "helion_matmul_tritonbench-latency": "helion_latency_ms",
    },
    "fp8_gemm": {
        "torch_fp8_gemm": "baseline",
        f"{'blackwell_persistent_tma' if IS_B200 else 'triton_tma_persistent'}_fp8_gemm-speedup": "triton_speedup",
        f"{'blackwell_persistent_tma' if IS_B200 else 'triton_tma_persistent'}_fp8_gemm-accuracy": "triton_accuracy",
        f"{'blackwell_pt2' if IS_B200 else 'pt2'}_fp8_gemm-speedup": "torch_compile_speedup",
        f"{'blackwell_pt2' if IS_B200 else 'pt2'}_fp8_gemm-accuracy": "torch_compile_accuracy",
        "helion_fp8_gemm_tritonbench-speedup": "helion_speedup",
        "helion_fp8_gemm_tritonbench-accuracy": "helion_accuracy",
        "helion_fp8_gemm_tritonbench-latency": "helion_latency_ms",
    },
    "low_mem_dropout": {
        "seeded_dropout-accuracy": "triton_accuracy",
        "seeded_dropout-speedup": "triton_speedup",
        "torch_compile_dropout-accuracy": "torch_compile_accuracy",
        "torch_compile_dropout-speedup": "torch_compile_speedup",
        "helion_low_mem_dropout_tritonbench-accuracy": "helion_accuracy",
        "helion_low_mem_dropout_tritonbench-speedup": "helion_speedup",
        "helion_low_mem_dropout_tritonbench-latency": "helion_latency_ms",
    },
    "bf16xint16_gemm": {
        "bf16xbf16": "baseline",
        "bf16xint16-speedup": "triton_speedup",
        "bf16xint16-accuracy": "triton_accuracy",
        "torch_compile_bf16xbf16-speedup": "torch_compile_speedup",
        "torch_compile_bf16xbf16-accuracy": "torch_compile_accuracy",
        "helion_bf16xint16_gemm_tritonbench-speedup": "helion_speedup",
        "helion_bf16xint16_gemm_tritonbench-accuracy": "helion_accuracy",
        "helion_bf16xint16_gemm_tritonbench-latency": "helion_latency_ms",
    },
    "blackwell_attentions": {
        "aten": "baseline",
        "triton_tutorial_flash_v2_tma_ws_persistent-speedup": "triton_speedup",
        "triton_tutorial_flash_v2_tma_ws_persistent-accuracy": "triton_accuracy",
        "flex_attention-speedup": "torch_compile_speedup",
        "flex_attention-accuracy": "torch_compile_accuracy",
        "helion_blackwell_attention_tritonbench-speedup": "helion_speedup",
        "helion_blackwell_attention_tritonbench-accuracy": "helion_accuracy",
        "helion_blackwell_attention_tritonbench-latency": "helion_latency_ms",
    },
    "mamba2_chunk_scan": {
        "eager": "baseline",
        "mamba_ssm-speedup": "triton_speedup",
        "mamba_ssm-accuracy": "triton_accuracy",
        "mamba_ssm-latency": "triton_latency_ms",
        "compile-speedup": "torch_compile_speedup",
        "compile-accuracy": "torch_compile_accuracy",
        "helion_mamba2_chunk_scan_kernel-speedup": "helion_speedup",
        "helion_mamba2_chunk_scan_kernel-accuracy": "helion_accuracy",
        "helion_mamba2_chunk_scan_kernel-latency": "helion_latency_ms",
    },
    "mamba2_chunk_state": {
        "eager": "baseline",
        "mamba_ssm-speedup": "triton_speedup",
        "mamba_ssm-accuracy": "triton_accuracy",
        "mamba_ssm-latency": "triton_latency_ms",
        "compile-speedup": "torch_compile_speedup",
        "compile-accuracy": "torch_compile_accuracy",
        "helion_mamba2_chunk_state_kernel-speedup": "helion_speedup",
        "helion_mamba2_chunk_state_kernel-accuracy": "helion_accuracy",
        "helion_mamba2_chunk_state_kernel-latency": "helion_latency_ms",
    },
    "gdn_fwd_h": {
        "eager": "baseline",
        "fla-speedup": "triton_speedup",
        "fla-accuracy": "triton_accuracy",
        "fla-latency": "triton_latency_ms",
        "helion_gdn_fwd_h_tb-speedup": "helion_speedup",
        "helion_gdn_fwd_h_tb-accuracy": "helion_accuracy",
        "helion_gdn_fwd_h_tb-latency": "helion_latency_ms",
    },
}


def load_kernel_config(
    config_path: str,
) -> tuple[dict[str, tuple[str, ...]], dict[str, dict[str, str]]]:
    """Load kernel configuration from YAML or JSON file.

    Args:
        config_path: Path to configuration file (YAML or JSON)

    Returns:
        Tuple of (kernel_mappings, kernel_metric_mappings)

    Raises:
        ValueError: If configuration is invalid
        FileNotFoundError: If config file doesn't exist
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Load configuration
    with open(config_file) as f:
        if config_file.suffix in [".yaml", ".yml"]:
            try:
                import yaml
            except ImportError as e:
                raise RuntimeError(
                    "YAML configuration requested but PyYAML is not installed."
                ) from e
            config = yaml.safe_load(f)
        elif config_file.suffix == ".json":
            config = json.load(f)
        else:
            raise ValueError(
                f"Unsupported config file format: {config_file.suffix}. Use .yaml, .yml, or .json"
            )

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary")

    kernel_mappings = {}
    kernel_metric_mappings = {}

    if "kernel_mappings" in config:
        raw_mappings = config["kernel_mappings"]
        if not isinstance(raw_mappings, dict):
            raise ValueError("kernel_mappings must be a dictionary")

        for kernel_name, mapping in raw_mappings.items():
            kernel_mappings[kernel_name] = process_single_kernel_mapping(
                kernel_name, mapping
            )

    if "kernel_metric_mappings" in config:
        raw_metrics = config["kernel_metric_mappings"]
        if not isinstance(raw_metrics, dict):
            raise ValueError("kernel_metric_mappings must be a dictionary")

        for kernel_name, metrics in raw_metrics.items():
            if not isinstance(metrics, dict):
                raise ValueError(
                    f"Invalid metrics for kernel '{kernel_name}': must be a dictionary"
                )
            kernel_metric_mappings[kernel_name] = metrics

    # Process hardware-specific overrides if present
    if "hardware_overrides" in config and is_cuda():
        gpu_model = get_nvidia_gpu_model()
        if gpu_model in config["hardware_overrides"]:
            hw_config = config["hardware_overrides"][gpu_model]

            if "kernel_mappings" in hw_config:
                for kernel_name, mapping in hw_config["kernel_mappings"].items():
                    kernel_mappings[kernel_name] = process_single_kernel_mapping(
                        kernel_name, mapping
                    )

            if "kernel_metric_mappings" in hw_config:
                for kernel_name, metrics in hw_config["kernel_metric_mappings"].items():
                    if kernel_name not in kernel_metric_mappings:
                        kernel_metric_mappings[kernel_name] = {}
                    kernel_metric_mappings[kernel_name].update(metrics)

    return kernel_mappings, kernel_metric_mappings


def process_single_kernel_mapping(
    kernel_name: str, mapping: dict[str, Any]
) -> tuple[Any, ...]:
    """Process a single kernel mapping configuration."""
    if not isinstance(mapping, dict):
        raise ValueError(
            f"Invalid mapping for kernel '{kernel_name}': must be a dictionary"
        )

    if "tritonbench_module" not in mapping:
        raise ValueError(f"Missing 'tritonbench_module' for kernel '{kernel_name}'")

    tritonbench_module = mapping["tritonbench_module"]

    if "variants" in mapping:
        variants = []
        for variant in mapping["variants"]:
            if "helion_module" not in variant or "helion_func" not in variant:
                raise ValueError(
                    f"Variant in kernel '{kernel_name}' must have 'helion_module' and 'helion_func'"
                )
            variants.append((variant["helion_module"], variant["helion_func"]))

        if "args" in mapping:
            return (tritonbench_module, variants, mapping["args"])
        return (tritonbench_module, variants)
    if "helion_module" not in mapping or "helion_func" not in mapping:
        raise ValueError(
            f"Kernel '{kernel_name}' must have 'helion_module' and 'helion_func' or 'variants'"
        )

    if "args" in mapping:
        return (
            tritonbench_module,
            mapping["helion_module"],
            mapping["helion_func"],
            mapping["args"],
        )
    return (
        tritonbench_module,
        mapping["helion_module"],
        mapping["helion_func"],
    )


def merge_kernel_configs(
    base_mappings: dict[str, tuple[Any, ...]],
    base_metrics: dict[str, dict[str, str]],
    custom_mappings: dict[str, tuple[Any, ...]],
    custom_metrics: dict[str, dict[str, str]],
) -> tuple[dict[str, tuple[Any, ...]], dict[str, dict[str, str]]]:
    """Merge custom kernel configurations with base configurations.

    Custom configs extend and can override base configs.
    This allows users to:
    - Add new kernels not in the base config
    - Override existing kernel definitions
    - Add or override metric mappings

    Args:
        base_mappings: Base kernel mappings (hardcoded)
        base_metrics: Base metric mappings (hardcoded)
        custom_mappings: Custom kernel mappings from config file
        custom_metrics: Custom metric mappings from config file

    Returns:
        Tuple of merged (kernel_mappings, kernel_metric_mappings)
    """
    merged_mappings = {**base_mappings, **custom_mappings}

    # For metrics, merge at the kernel level
    merged_metrics = dict(base_metrics)
    for kernel, metrics in custom_metrics.items():
        if kernel in merged_metrics:
            merged_metrics[kernel] = {**merged_metrics[kernel], **metrics}
        else:
            merged_metrics[kernel] = metrics

    return merged_mappings, merged_metrics


def check_and_setup_tritonbench() -> None:
    """Ensure a usable tritonbench installation is available."""

    benchmarks_dir = Path(__file__).parent
    tritonbench_path = benchmarks_dir / "tritonbench"
    installing_marker = (benchmarks_dir / ".tritonbench_installing").resolve()

    try:
        # pyrefly: ignore [missing-import]
        import tritonbench

        module_file = getattr(tritonbench, "__file__", None)
        tb_repo_path = tritonbench_path.resolve()

        candidate_paths: list[Path] = []

        def add_candidate_path(entry: object) -> None:
            if not isinstance(entry, (str, os.PathLike)):
                return
            path_entry = cast("StrPath", entry)
            with suppress(TypeError, OSError, RuntimeError):
                candidate_paths.append(Path(path_entry))

        if module_file is not None:
            add_candidate_path(module_file)

        module_paths = getattr(tritonbench, "__path__", None)
        if module_paths is not None:
            for entry in module_paths:
                add_candidate_path(entry)

        def is_local(path: Path) -> bool:
            try:
                resolved_path = path.resolve()
            except (OSError, RuntimeError):
                return False
            return (
                resolved_path == tb_repo_path or tb_repo_path in resolved_path.parents
            )

        has_local_checkout = any(is_local(path) for path in candidate_paths)

        if candidate_paths and not has_local_checkout:
            # If tritonbench is not from local checkout, assume it's a proper installation
            return

        if has_local_checkout:
            if installing_marker.exists():
                print(
                    "Detected partially installed tritonbench; reinstalling local checkout.",
                    file=sys.stderr,
                )
            else:
                return
        else:
            print(
                "Unable to determine tritonbench import path; reinstalling local checkout.",
                file=sys.stderr,
            )

    except ImportError:
        pass

    print(
        "Installing tritonbench from source...",
        file=sys.stderr,
    )
    print(f"Using tritonbench path: {tritonbench_path}")

    if tritonbench_path.exists():
        print("Removing existing tritonbench checkout...", file=sys.stderr)
        if tritonbench_path.is_dir():
            shutil.rmtree(tritonbench_path)
        else:
            tritonbench_path.unlink()

    sys.modules.pop("tritonbench", None)

    installing_marker.touch()

    try:
        print("Cloning tritonbench repository...", file=sys.stderr)
        subprocess.run(
            [
                "git",
                "clone",
                "https://github.com/meta-pytorch/tritonbench.git",
                str(tritonbench_path),
            ],
            cwd=benchmarks_dir,
            check=True,
        )

        print("Initializing tritonbench submodules...", file=sys.stderr)
        subprocess.run(
            ["git", "submodule", "update", "--init", "--recursive"],
            cwd=tritonbench_path,
            check=True,
        )

        print("Running install.py --liger...", file=sys.stderr)
        subprocess.run(
            [sys.executable, "install.py", "--liger"],
            cwd=tritonbench_path,
            check=True,
        )

        print("Installing tritonbench package...", file=sys.stderr)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", "."],
            cwd=tritonbench_path,
            check=True,
        )

        try:
            importlib.invalidate_caches()
            # pyrefly: ignore [missing-import]
            import tritonbench

            print("Tritonbench installed successfully.", file=sys.stderr)
        except ImportError:
            print(
                "Error: Tritonbench package installation failed. The package cannot be imported.",
                file=sys.stderr,
            )
            if installing_marker.exists():
                installing_marker.unlink()
            sys.exit(1)

        if installing_marker.exists():
            installing_marker.unlink()

        # Re-exec so the freshly-installed package (and all its submodules)
        # is discovered cleanly by a new Python process.
        print("Restarting to pick up freshly-installed tritonbench...", file=sys.stderr)
        os.execv(sys.executable, [sys.executable, *sys.argv])

    except subprocess.CalledProcessError as e:
        print(f"Error installing tritonbench: {e}", file=sys.stderr)
        if e.stdout:
            print(f"stdout: {e.stdout}", file=sys.stderr)
        if e.stderr:
            print(f"stderr: {e.stderr}", file=sys.stderr)
        # Clean up the marker so the next run doesn't re-trigger a full
        # clone cycle.  The user can re-run or install manually.
        if installing_marker.exists():
            installing_marker.unlink()
        sys.exit(1)


def run_kernel(
    kernel_name: str,
    tritonbench_args: list[str],
    input_shard_info: tuple[int, int] | None,
    results: list[RunResult],
    kernel_mappings: dict[str, tuple[str, ...]] | None = None,
    kernel_metric_mappings: dict[str, dict[str, str]] | None = None,
    measure_compile_time: bool = False,
    settle_seconds: float = DEFAULT_SETTLE_SECONDS,
    pin_threads: bool = True,
) -> None:
    """Run a kernel benchmark, handling both single and multiple variants."""
    # Use provided mappings or default to global mappings
    active_mappings = (
        kernel_mappings if kernel_mappings is not None else KERNEL_MAPPINGS
    )
    active_metrics = (
        kernel_metric_mappings
        if kernel_metric_mappings is not None
        else KERNEL_METRIC_MAPPINGS
    )

    # Check if kernel is in the mapping table
    if kernel_name not in active_mappings:
        print(f"Error: Unknown kernel '{kernel_name}'", file=sys.stderr)
        print(
            f"Available kernels: {', '.join(active_mappings.keys())}", file=sys.stderr
        )
        sys.exit(1)

    mapping = active_mappings[kernel_name]

    # Extract operator args if present
    operator_args = {}

    # Normalize to list of variants format
    if isinstance(mapping[1], list):
        # Multiple variants format
        tritonbench_module = mapping[0]
        variants = mapping[1]
        # Check if last element is args dict
        if len(mapping) > 2 and isinstance(mapping[2], dict):
            operator_args = mapping[2]
    else:
        # Single kernel format
        if len(mapping) == 4 and isinstance(mapping[3], dict):
            # With args
            tritonbench_module = mapping[0]
            module_path = mapping[1]
            func_name = mapping[2]
            operator_args = mapping[3]
            variants = [(module_path, func_name)]
        else:
            # Without args
            assert len(mapping) == 3
            tritonbench_module, module_path, func_name = mapping
            variants = [(module_path, func_name)]

    unsupported = unsupported_hardware_reason(operator_args)
    if unsupported is not None:
        print(f"Skipping {kernel_name}: {unsupported}", file=sys.stderr)
        return

    # Run all variants in the same benchmark
    run_kernel_variants(
        kernel_name,
        tritonbench_module,
        variants,
        tritonbench_args,
        input_shard_info,
        operator_args,
        results,
        active_metrics,
        measure_compile_time=measure_compile_time,
        settle_seconds=settle_seconds,
        pin_threads=pin_threads,
    )


def run_kernel_variants(
    kernel_name: str,
    tritonbench_module: str,
    variants: list[tuple[str, str]],
    tritonbench_args: list[str],
    input_shard_info: tuple[int, int] | None,
    operator_args: dict[str, Any] | None,
    results: list[RunResult],
    kernel_metric_mappings: dict[str, dict[str, str]] | None = None,
    measure_compile_time: bool = False,
    settle_seconds: float = DEFAULT_SETTLE_SECONDS,
    pin_threads: bool = True,
) -> None:
    """Run kernel variants in the same benchmark run."""

    # Import tritonbench components
    # pyrefly: ignore [missing-import]
    from tritonbench.utils.parser import get_parser

    # pyrefly: ignore [missing-import]
    from tritonbench.utils.triton_op import BenchmarkOperator

    # pyrefly: ignore [missing-import]
    from tritonbench.utils.triton_op import BenchmarkOperatorMetrics

    # Get the tritonbench operator name, stripping -bwd suffix for backward operators
    operator_name = kernel_name.removesuffix("-bwd")

    # Parse tritonbench arguments
    tb_parser = get_parser()

    assert "--op" not in tritonbench_args
    tritonbench_args = ["--op", operator_name, *tritonbench_args]

    # If kernel name ends with `-bwd`, then add --bwd flag
    if kernel_name.endswith("-bwd") and "--bwd" not in tritonbench_args:
        tritonbench_args.append("--bwd")

    # Add operator-specific default args if provided
    if operator_args:
        # Remove flags that are incompatible with this operator
        remove_flags = operator_args.get("remove_flags", [])
        if remove_flags:
            tritonbench_args = [
                arg for arg in tritonbench_args if arg not in remove_flags
            ]

        operator_custom_args_applied = {}
        for arg_name, arg_value in operator_args.items():
            if arg_name in HARNESS_OPERATOR_ARGS:
                continue
            arg_flag = f"--{arg_name.replace('_', '-')}"
            # Only apply if not already specified on command line
            already_specified = any(
                arg == arg_flag or arg.startswith(f"{arg_flag}=")
                for arg in tritonbench_args
            )
            if not already_specified:
                if arg_value == "":
                    # Boolean flag - just add the flag, no value
                    tritonbench_args.append(arg_flag)
                else:
                    # Regular flag with value
                    tritonbench_args.extend([arg_flag, str(arg_value)])
                operator_custom_args_applied[arg_name] = arg_value
        print(
            f"Applying custom args for {operator_name}: {operator_custom_args_applied}",
            file=sys.stderr,
        )

    # Apply num_inputs if not specified in command line
    if "--num-inputs" not in tritonbench_args:
        # Get per-kernel num_inputs or use MAX_NUM_INPUTS as default
        per_kernel_num_inputs = (operator_args or {}).get("num_inputs", MAX_NUM_INPUTS)
        # Use the smaller of per_kernel_num_inputs and MAX_NUM_INPUTS
        num_inputs = min(per_kernel_num_inputs, MAX_NUM_INPUTS)
        tritonbench_args.extend(["--num-inputs", str(num_inputs)])
        print(
            f"Using num_inputs={num_inputs} for {operator_name}",
            file=sys.stderr,
        )

    # Parse known args and collect unknown ones for operator
    tb_args, unknown_args = tb_parser.parse_known_args(tritonbench_args)

    # Decide before any autotuning whether the backward can be graph-timed.
    graph_capture: AbstractContextManager[None] = nullcontext()
    if tb_args.cudagraph and times_backward(tb_args):
        capture_error = backward_graph_capture_error(tb_args.device)
        if capture_error is None:
            graph_capture = override_stale_capture_stream()
        else:
            print(
                f"CUDA graph capture of a backward pass fails here "
                f"({capture_error}); timing {kernel_name} without CUDA graphs.",
                file=sys.stderr,
            )
            tritonbench_args = [arg for arg in tritonbench_args if arg != "--cudagraph"]
            tb_args.cudagraph = False

    # Import and get the operator class
    try:
        operator_module = importlib.import_module(tritonbench_module)
        Operator = operator_module.Operator
        patch_rope_tritonbench_inputs(operator_name, Operator)
        patch_mamba2_tritonbench_inputs(operator_name, Operator)
        patch_gdn_tritonbench(operator_name, Operator)
        skipped_inputs = (operator_args or {}).get("skip_first_inputs", 0)
        if skipped_inputs:
            print(
                f"Skipping the first {skipped_inputs} input(s) of {operator_name}",
                file=sys.stderr,
            )
        skip_first_tritonbench_inputs(Operator, skipped_inputs)
        stabilize_non_graph_timing(Operator, settle_seconds, pin_threads)
    except ImportError as e:
        print(
            f"Error: Could not import operator '{operator_name}' from tritonbench",
            file=sys.stderr,
        )
        print(f"Tried: {tritonbench_module}", file=sys.stderr)
        print(f"Import error: {e}", file=sys.stderr)
        sys.exit(1)

    # Import register_benchmark API
    # pyrefly: ignore [missing-import]
    from tritonbench.utils.triton_op import register_benchmark

    # Compile time tracking per variant
    variant_compile_times: dict[str, list[float]] = {}

    # Register all variants as separate methods
    for module_path, func_name in variants:
        # Import the kernel function
        try:
            if module_path.startswith("examples."):
                # examples/ is a directory of scripts, not a package.
                from helion._testing import import_example

                module = import_example(module_path.removeprefix("examples."))
            else:
                module = importlib.import_module(module_path)
            if not hasattr(module, func_name):
                print(
                    f"Error: Module '{module_path}' does not have a function named '{func_name}'",
                    file=sys.stderr,
                )
                continue
            kernel_func = getattr(module, func_name)
        except ImportError as e:
            print(
                f"Error: Could not import {func_name} from {module_path}",
                file=sys.stderr,
            )
            print(f"Import error: {e}", file=sys.stderr)
            continue

        # Create the benchmark method closure to capture the correct module and function
        def create_helion_method(
            mod: Any,  # noqa: ANN401
            kfunc: Callable[..., Any],
            compile_time_list: list[float] | None = None,
        ) -> Callable[..., Any]:
            def helion_method(
                self: object,
                *args: object,
                **kwargs: object,
            ) -> Callable[..., object]:
                """Helion implementation."""

                log_tensor_metadata(args, kwargs)

                # Reset counters for each new input
                counters.clear()

                # Reset all Helion kernels before creating the benchmark function
                # so that each input size can go through its own autotuning.
                from helion.runtime.kernel import Kernel

                for attr_name in dir(mod):
                    attr = getattr(mod, attr_name)
                    if isinstance(attr, Kernel):
                        attr.reset()
                        if attr.settings.autotune_cache == "AOTAutotuneCache":
                            attr.settings.force_autotune = False
                            continue
                        # Force autotuning unless HELION_AUTOTUNE_EFFORT=none is set
                        # This ensures we run autotuning even if the kernel has pre-specified configs
                        if os.environ.get("HELION_AUTOTUNE_EFFORT", "") != "none":
                            # Only force full autotuning if no configs are provided
                            if not attr.configs:
                                attr.settings.force_autotune = True
                            attr.settings.static_shapes = True

                if isinstance(kfunc, Kernel):
                    # Helion kernel - we call it in a lambda to delay execution until measurement
                    if operator_name == "flash_attention":
                        # examples.attention.attention returns (out, lse); the
                        # tritonbench flash_attention operator only compares the
                        # output tensor, so unwrap it before wrapping in a list.
                        measured_func_callable = lambda: [  # noqa: E731
                            kfunc(*args, **kwargs)[0]
                        ]
                    else:
                        measured_func_callable = lambda: kfunc(*args, **kwargs)  # noqa: E731
                else:
                    # tritonbench integration wrapper - pass tritonbench operator instance as first argument
                    # The wrapper must return a callable that does the actual computation, for delayed execution
                    measured_func_callable = kfunc(self, *args, **kwargs)

                assert callable(measured_func_callable)

                if compile_time_list is not None:
                    original = measured_func_callable
                    first_call = True
                    ct_list = compile_time_list

                    def timed_callable() -> object:
                        nonlocal first_call
                        if first_call:
                            first_call = False
                            # Flush previously-queued work before the
                            # compile-time counter starts (a pre-call counter
                            # flush, not a result sync -- hence
                            # accelerator.synchronize here, not the autotuner's
                            # tensor-level synchronize_device). Bare
                            # torch.cuda.synchronize() raised "Torch not compiled
                            # with CUDA enabled" on TPU (torch_tpu builds against
                            # CPU torch), failing every helion impl under
                            # --measure-compile-time.
                            if torch.accelerator.is_available():
                                torch.accelerator.synchronize()
                            reset_compile_time()
                            try:
                                result = original()
                            except Exception:
                                ct_list.append(get_compile_total_time())
                                raise
                            ct_list.append(get_compile_total_time())
                            return result
                        return original()

                    return timed_callable

                return measured_func_callable

            return helion_method

        # Method name for the benchmark
        helion_method_name = helion_benchmark_method_name(func_name)

        # Set up compile time tracking for this variant
        compile_times: list[float] | None = None
        if measure_compile_time:
            compile_times = []
            variant_compile_times[func_name] = compile_times

        # Use register_benchmark decorator
        decorated_method = register_benchmark(
            operator_name=operator_name,
            func_name=helion_method_name,
            baseline=False,
            enabled=True,
            fwd_only=False,
            label=helion_method_name,
        )(create_helion_method(module, kernel_func, compile_times))

        # Set the decorated method on the Operator class
        setattr(Operator, helion_method_name, decorated_method)

    def accuracy_fail_hook(
        self: BenchmarkOperator, fn_name: str, metrics: BenchmarkOperatorMetrics
    ) -> None:
        """Hook called after each input benchmark to print the kernel config that causes tritonbench accuracy check failure."""
        if hasattr(metrics, "accuracy") and metrics.accuracy is False:
            if fn_name.startswith("helion_"):
                best_config_decorator = next(
                    iter(counters["best_config_decorator"].keys())
                )
                print(
                    f"{'!' * 80}\n"
                    f"TritonBench accuracy check failed with Helion kernel config: {best_config_decorator}\n"
                    f"{'!' * 80}",
                    file=sys.stderr,
                )

    Operator.benchmark_post_hook = accuracy_fail_hook

    if len(variants) == 1:
        print(
            f"Running {operator_name} benchmark with Helion implementation...\n",
            file=sys.stderr,
        )
    else:
        print(
            f"Running {operator_name} benchmark with {len(variants)} Helion implementations...\n",
            file=sys.stderr,
        )

    # Handle input sharding if requested
    if input_shard_info:
        shard_idx, total_shards = input_shard_info

        # Get the actual number of inputs for this operator
        total_inputs = Operator(
            tb_args=tb_args, extra_args=unknown_args
        )._available_num_inputs

        # Calculate shard boundaries
        inputs_per_shard = total_inputs // total_shards
        extra_inputs = total_inputs % total_shards

        if shard_idx <= extra_inputs:
            start_idx = (shard_idx - 1) * (inputs_per_shard + 1)
            shard_size = inputs_per_shard + 1
        else:
            start_idx = (
                extra_inputs * (inputs_per_shard + 1)
                + (shard_idx - 1 - extra_inputs) * inputs_per_shard
            )
            shard_size = inputs_per_shard

        print(
            f"Running input shard {shard_idx}/{total_shards}: inputs {start_idx} to {start_idx + shard_size - 1} (of {total_inputs} total)",
            file=sys.stderr,
        )

        # Add input-id and num-inputs to the tritonbench args before re-parsing
        tritonbench_args.extend(
            ["--input-id", str(start_idx), "--num-inputs", str(shard_size)]
        )

    try:
        # pyrefly: ignore [missing-import]
        from tritonbench.run import run as tritonbench_run
    except ImportError:
        try:
            # pyrefly: ignore [missing-import]
            from tritonbench.utils.run_utils import tritonbench_run
        except ImportError:
            # pyrefly: ignore [missing-import]
            from pytorch.tritonbench.run import run as tritonbench_run

    with tempfile.NamedTemporaryFile(mode="w+t", suffix=".csv") as tmp:
        tritonbench_args.extend(["--output", tmp.name])
        with graph_capture:
            tritonbench_run(tritonbench_args)
        tmp.seek(0)
        try:
            process_result(
                kernel_name, tmp.readlines(), results, kernel_metric_mappings
            )
        except Exception:
            logger.exception("failed to process results")

    # Add compile time metrics (per-shape, same format as speedup)
    if measure_compile_time and variant_compile_times:
        # Get shapes from the most recent result for this kernel
        kernel_results = [r for r in results if r.model == kernel_name]
        shapes = kernel_results[-1].shape if kernel_results else []
        device = get_device_name() or "unknown"
        for func_name, times in variant_compile_times.items():
            if not times:
                continue
            # Align compile times with shapes (both are in input order)
            if len(times) != len(shapes):
                logger.warning(
                    f"Compile time count ({len(times)}) != shape count "
                    f"({len(shapes)}) for {kernel_name}/{func_name}, skipping"
                )
                continue
            # The first variant reports helion_compile_time_s, as a
            # single-variant kernel does, and the others a name of their own,
            # whichever variants a run selects (Benchmark CI runs only
            # grouped_gemm's first).
            metric_name = "helion_compile_time_s"
            if func_name != variants[0][1]:
                metric_name = f"helion_{func_name}_compile_time_s"
            results.append(
                RunResult(
                    model=kernel_name,
                    device=device,
                    shape=shapes,
                    metrics={metric_name: times},
                )
            )
            print(
                f"Compile time for {kernel_name}/{func_name}: "
                f"{', '.join(f'{t:.3f}s' for t in times)} "
                f"({len(times)} shapes)",
                file=sys.stderr,
            )

    # Force garbage collection multiple times to ensure memory is freed
    for _ in range(3):
        gc.collect()


def process_result(
    kernel_name: str,
    lines: list[str],
    results: list[RunResult],
    kernel_metric_mappings: dict[str, dict[str, str]] | None = None,
) -> None:
    # Use provided mappings or default to global KERNEL_METRIC_MAPPINGS
    active_metrics = (
        kernel_metric_mappings
        if kernel_metric_mappings is not None
        else KERNEL_METRIC_MAPPINGS
    )

    if kernel_name not in active_metrics:
        logger.warning(
            f"No metric mappings found for kernel '{kernel_name}', skipping result processing"
        )
        return

    reader = csv.reader(lines, delimiter=";")
    names = next(reader)

    shape = []
    metrics = collections.defaultdict(list)
    for row_data in reader:
        if not row_data or row_data[0].strip() == "average" or len(row_data) == 1:
            continue
        for idx, (name, item) in enumerate(zip(names, row_data, strict=True)):
            if idx == 0:
                shape.append(item)
            else:
                if name not in active_metrics[kernel_name]:
                    logger.info(f"ignoring {name}")
                else:
                    if item == "":
                        # if benchmark failed, tritonbench emits empty string
                        item = 0.0
                    try:
                        metrics[active_metrics[kernel_name][name]].append(float(item))
                    except (ValueError, TypeError):
                        # tritonbench may embed error messages in CSV cells
                        # when a kernel config fails; treat as missing data
                        metrics[active_metrics[kernel_name][name]].append(0.0)

    results.append(
        RunResult(
            model=kernel_name,
            device=get_device_name() or "unknown",
            shape=shape,
            metrics=metrics,
        )
    )


def write_results_to_json(
    output: str, results: list[RunResult], append_to_output: bool = False
) -> None:
    if len(results) == 0:
        return

    records = []
    for result in results:
        for metric_name, values in result.metrics.items():
            if len(values) == 0:
                continue

            records.append(
                {
                    "benchmark": {
                        "name": "Helion Benchmark",
                        "extra_info": {
                            "device": result.device,
                            "backend": _get_backend(),
                        },
                    },
                    "model": {
                        "name": result.model,
                    },
                    "metric": {
                        "name": metric_name,
                        "benchmark_values": values,
                    },
                    "shape": result.shape,
                }
            )

    # If appending and file exists, read existing data first
    if append_to_output and os.path.exists(output):
        try:
            with open(output) as f:
                existing_records = json.load(f)
                if isinstance(existing_records, list):
                    records = existing_records + records
        except (OSError, json.JSONDecodeError):
            # If file is corrupted or can't be read, just overwrite
            pass

    with open(output, "w") as f:
        json.dump(records, f, indent=2)


def print_autotune_metrics(metrics: list[AutotuneMetrics]) -> None:
    if not metrics:
        return

    headers = [
        "Kernel",
        "Input Shapes",
        "Time (s)",
        "Configs",
        "Compile Fail",
        "Worker Fail",
        "Accuracy Fail",
        "Generations",
        "Best Perf (ms)",
        "Configs/s",
    ]

    rows = []
    total_time = 0.0
    total_configs = 0
    total_compile_failures = 0
    total_worker_failures = 0
    total_accuracy_failures = 0
    total_generations = 0
    total_configs_per_second = 0.0
    n = len(metrics)

    for m in metrics:
        cps = m.num_configs_tested / m.autotune_time if m.autotune_time > 0 else 0.0

        total_time += m.autotune_time
        total_configs += m.num_configs_tested
        total_compile_failures += m.num_compile_failures
        total_worker_failures += m.num_worker_failures
        total_accuracy_failures += m.num_accuracy_failures
        total_generations += m.num_generations
        total_configs_per_second += cps

        rows.append(
            [
                m.kernel_name,
                m.input_shapes,
                f"{m.autotune_time:.2f}",
                m.num_configs_tested,
                m.num_compile_failures,
                m.num_worker_failures,
                m.num_accuracy_failures,
                m.num_generations,
                f"{m.best_perf_ms:.4f}",
                f"{cps:.2f}",
            ]
        )

    rows.extend(
        [
            [
                "AVERAGE",
                "",
                f"{total_time / n:.2f}",
                f"{total_configs / n:.1f}",
                f"{total_compile_failures / n:.1f}",
                f"{total_worker_failures / n:.1f}",
                f"{total_accuracy_failures / n:.1f}",
                f"{total_generations / n:.1f}",
                "",
                f"{total_configs_per_second / n:.2f}",
            ],
            [
                "TOTAL",
                "",
                f"{total_time:.2f}",
                total_configs,
                total_compile_failures,
                total_worker_failures,
                total_accuracy_failures,
                total_generations,
                "",
                "",
            ],
        ]
    )

    print("\n" + "=" * 60, file=sys.stderr)
    print("Autotune Metrics", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    print(tabulate(rows, headers=headers, tablefmt="simple"), file=sys.stderr)
    print(file=sys.stderr)


def export_autotune_metrics(metrics: list[AutotuneMetrics], path: str) -> None:
    if not metrics:
        return

    report = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "runs": [m.to_dict() for m in metrics],
    }
    with open(path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Autotune metrics exported to: {path}", file=sys.stderr)


def main() -> None:
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Run Helion kernels with tritonbench",
        allow_abbrev=False,  # Disable prefix matching to prevent --k from matching --kernel
    )
    parser.add_argument(
        "--kernel",
        "--op",
        type=str,
        dest="kernel",
        help="Name(s) of the Helion kernel module(s) to run. Can be a single kernel or comma-separated list (e.g., vector_add or vector_add,rms_norm). If not specified, runs all kernels.",
    )
    parser.add_argument(
        "--helion-backend",
        choices=list_backends(),
        default=None,
        help="Helion code generation backend to benchmark. Defaults to HELION_BACKEND or triton.",
    )
    parser.add_argument(
        "--input-shard",
        type=str,
        help="Run only a subset of inputs for each kernel. Format: M/N where M is the shard number (1-indexed) and N is the total number of shards. For example, --input-shard 1/3 runs the first third of inputs for each kernel.",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="The output filename (json)",
    )
    parser.add_argument(
        "--append-to-output",
        action="store_true",
        help="Append results to existing output file instead of overwriting",
    )
    parser.add_argument(
        "--list-impls-for-benchmark-ci",
        action="store_true",
        help="List implementations to be run on Benchmark CI for specified kernel(s).",
    )
    parser.add_argument(
        "--kernel-config",
        type=str,
        help="Path to YAML or JSON configuration file for additional kernel mappings. "
        "Custom mappings extend and can override base mappings.",
    )
    parser.add_argument(
        "--autotune-metrics",
        action="store_true",
        default=os.environ.get("HELION_AUTOTUNE_METRICS", "0") == "1",
        help="Print autotune metrics after benchmarking. "
        "Also enabled by HELION_AUTOTUNE_METRICS=1.",
    )
    parser.add_argument(
        "--autotune-metrics-json",
        type=str,
        default=os.environ.get("HELION_AUTOTUNE_METRICS_JSON"),
        help="Export autotune metrics to a JSON file at the given path. "
        "Also set via HELION_AUTOTUNE_METRICS_JSON=<path>.",
    )
    parser.add_argument(
        "--measure-compile-time",
        action="store_true",
        help="Measure and report Helion kernel compile time (seconds) for each input shape. "
        "Results are included in JSON output as helion_compile_time_s metric.",
    )
    parser.add_argument(
        "--settle-seconds",
        type=settle_seconds_arg,
        default=DEFAULT_SETTLE_SECONDS,
        help="When a backward is timed without CUDA graphs, call each "
        "implementation untimed for this many seconds after its first call (in "
        "which Helion autotunes) before measuring its latency, unless the first "
        "two of these calls each take a millisecond or more. 0 disables.",
    )
    parser.add_argument(
        "--no-pin-threads",
        action="store_true",
        help="When a backward is timed without CUDA graphs, do not keep the "
        "process's threads in one L3 domain while an implementation is settled "
        "and timed.",
    )

    # Parse known args to get the kernel name, pass rest to tritonbench
    args, tritonbench_args = parser.parse_known_args()

    if args.helion_backend:
        os.environ["HELION_BACKEND"] = args.helion_backend

    # Add default tolerance values if not already specified
    if "--atol" not in tritonbench_args:
        tritonbench_args.extend(["--atol", "1e-2"])
    if "--rtol" not in tritonbench_args:
        tritonbench_args.extend(["--rtol", "1e-2"])

    # A backward runs through its -bwd kernel, whose KERNEL_MAPPINGS entry
    # holds the flags it needs (remove_flags, num_inputs) and whose metric
    # names are its own: ban TritonBench's other routes to one.
    if times_backward(tritonbench_mode_args(tritonbench_args)):
        print(
            "Error: Direct usage of --bwd, --fwd-bwd or a --mode with bwd or fwd_bwd is not allowed. Please use the -bwd suffix in the operator name instead.\n"
            "Example: Instead of 'python benchmarks/run.py --op layer_norm --bwd', use 'python benchmarks/run.py --op layer_norm-bwd'",
            file=sys.stderr,
        )
        sys.exit(1)

    # Load custom kernel configurations if provided
    active_kernel_mappings = KERNEL_MAPPINGS
    active_metric_mappings = KERNEL_METRIC_MAPPINGS

    if args.kernel_config:
        try:
            print(
                f"Loading custom kernel configuration from: {args.kernel_config}",
                file=sys.stderr,
            )
            custom_mappings, custom_metrics = load_kernel_config(args.kernel_config)

            # Report what was loaded
            if custom_mappings:
                print(
                    f"Loaded {len(custom_mappings)} kernel mapping(s): {', '.join(custom_mappings.keys())}",
                    file=sys.stderr,
                )
            if custom_metrics:
                print(
                    f"Loaded metric mappings for {len(custom_metrics)} kernel(s): {', '.join(custom_metrics.keys())}",
                    file=sys.stderr,
                )

            # Merge with base configurations
            active_kernel_mappings, active_metric_mappings = merge_kernel_configs(
                KERNEL_MAPPINGS, KERNEL_METRIC_MAPPINGS, custom_mappings, custom_metrics
            )

            # Report if any kernels were overridden
            overridden = set(custom_mappings.keys()) & set(KERNEL_MAPPINGS.keys())
            if overridden:
                print(
                    f"Overriding base mappings for: {', '.join(overridden)}",
                    file=sys.stderr,
                )

        except (
            FileNotFoundError,
            ValueError,
            RuntimeError,
            json.JSONDecodeError,
        ) as e:
            print(f"Error loading kernel configuration: {e}", file=sys.stderr)
            sys.exit(1)

    # Handle --list-impls-for-benchmark-ci flag
    if args.list_impls_for_benchmark_ci:
        assert args.kernel, (
            "--op or --kernel must be specified with --list-impls-for-benchmark-ci"
        )

        # On TPU only a subset of implementations run: Helion (Pallas), the
        # eager (torch/aten) baseline, and torch.compile. Triton/CUDA-specific
        # kernels (triton_*, liger_*, mamba_ssm, flash-linear-attention,
        # cutlass/quack, ...) do not run on TPU. When --device tpu is requested,
        # filter to the runnable families so Benchmark CI doesn't select impls
        # that would crash. This is a positive allowlist of TPU-capable
        # execution modes -- new GPU-only backends are excluded by default;
        # extend the tuple only when a genuinely new TPU-runnable execution mode
        # is added.
        tpu = "tpu" in {
            tritonbench_args[i + 1]
            for i, tok in enumerate(tritonbench_args)
            if tok == "--device" and i + 1 < len(tritonbench_args)
        } or any(tok == "--device=tpu" for tok in tritonbench_args)
        tpu_runnable_prefixes = (
            "helion",  # Pallas
            "torch",  # torch eager (torch_*) + torch.compile (torch_compile_*)
            "aten",  # aten eager baseline
            "naive",  # naive eager baseline (e.g. naive_softmax)
            "eager",  # eager_* baseline
            "sdpa",  # torch SDPA baseline
            "pt2",  # torch.compile (pt2_*)
            "compile",  # torch.compile variant
            # The entries below are full impl-name prefixes (not execution-mode
            # families) for baselines/refs that don't start with a mode token.
            "llama_rms",  # rms_norm eager baseline
            "cross_entropy_loss",  # cross_entropy eager baseline
            "preprocessed_eager",  # int4_gemm eager baseline
            "preprocessed_torch",  # int4_gemm torch.compile ref (NOT _triton)
        )

        # List implementations for specified kernels to be run on Benchmark CI
        kernel_names = [k.strip() for k in args.kernel.split(",")]
        for kernel in kernel_names:
            assert kernel in active_metric_mappings, (
                f"Unable to find kernel in metric mappings: {kernel}"
            )
            # Benchmark CI skips a kernel whose line lists no implementations.
            # It needs the line: its `grep "^$kernel:"` fails without one, and
            # under `set -e` that ends the whole step.
            unsupported = unsupported_hardware_reason(
                kernel_operator_args(active_kernel_mappings.get(kernel, ({},)))
            )
            if unsupported is not None:
                print(f"Warning: skipping {kernel}: {unsupported}", file=sys.stderr)
                print(f"{kernel}: impls= baseline=")
                continue

            # Extract implementation names that have speedup metrics
            implementations = []
            baseline_impl = ""

            for metric_key, metric_value in active_metric_mappings[kernel].items():
                # Find the baseline implementation
                if metric_value == "baseline":
                    baseline_impl = metric_key
                # Get keys ending with "-speedup"
                elif metric_key.endswith("-speedup"):
                    # Remove the "-speedup" suffix to get implementation name
                    impl_name = metric_key[: -len("-speedup")]
                    implementations.append(impl_name)

            if tpu:
                implementations = [
                    impl
                    for impl in implementations
                    if impl.startswith(tpu_runnable_prefixes)
                ]
                # A GPU-only baseline (e.g. fp8_attention's triton baseline)
                # cannot anchor a TPU run; skip the kernel rather than emit an
                # impl set that would crash.
                if baseline_impl and not baseline_impl.startswith(
                    tpu_runnable_prefixes
                ):
                    print(
                        f"Warning: {kernel} baseline '{baseline_impl}' does not run "
                        f"on TPU; skipping.",
                        file=sys.stderr,
                    )
                    continue

            implementations = sorted(implementations)
            if not implementations:
                msg = f"No implementations found for kernel: {kernel}"
                if tpu:
                    print(f"Warning: {msg} on TPU, skipping...", file=sys.stderr)
                    continue
                raise AssertionError(msg)
            print(
                f"{kernel}: impls={','.join(implementations)} baseline={baseline_impl}"
            )
        sys.exit(0)

    # Check and setup tritonbench if needed
    check_and_setup_tritonbench()
    if torch.version.hip is not None:
        from benchmarks.rocm_utils import do_bench_cudagraph_with_cache_clear
        from tritonbench.components.do_bench import (  # pyrefly: ignore [missing-import]
            run as bench_timers,
        )

        bench_timers._do_bench_cudagraph_with_cache_clear = (
            do_bench_cudagraph_with_cache_clear
        )

    # Store input-shard info for later processing
    input_shard_info = None
    if args.input_shard:
        try:
            shard_idx, total_shards = map(int, args.input_shard.split("/"))
            if shard_idx < 1 or shard_idx > total_shards:
                print(
                    f"Error: Shard number {shard_idx} must be between 1 and {total_shards}",
                    file=sys.stderr,
                )
                sys.exit(1)
            input_shard_info = (shard_idx, total_shards)
        except ValueError:
            print(
                f"Error: Invalid input-shard format '{args.input_shard}'. Expected format: M/N (e.g., 1/3)",
                file=sys.stderr,
            )
            sys.exit(1)

    results: list[RunResult] = []

    if args.measure_compile_time:
        enable_compile_time()

    collected_metrics: list[AutotuneMetrics] = []
    if args.autotune_metrics or args.autotune_metrics_json:
        register_post_autotune_hook(collected_metrics.append)

    if args.kernel:
        # Parse comma-separated kernel names
        kernel_names = [k.strip() for k in args.kernel.split(",")]

        # Validate all kernel names first
        invalid_kernels = [k for k in kernel_names if k not in active_kernel_mappings]
        if invalid_kernels:
            print(
                f"Error: Unknown kernel(s): {', '.join(invalid_kernels)}",
                file=sys.stderr,
            )
            print(
                f"Available kernels: {', '.join(active_kernel_mappings.keys())}",
                file=sys.stderr,
            )
            sys.exit(1)

        # Run specified kernels
        if len(kernel_names) == 1:
            run_kernel(
                kernel_names[0],
                tritonbench_args,
                input_shard_info,
                results,
                active_kernel_mappings,
                active_metric_mappings,
                measure_compile_time=args.measure_compile_time,
                settle_seconds=args.settle_seconds,
                pin_threads=not args.no_pin_threads,
            )
        else:
            print(
                f"Running {len(kernel_names)} kernels: {', '.join(kernel_names)}...\n",
                file=sys.stderr,
            )
            for kernel_name in kernel_names:
                print(f"\n{'=' * 60}", file=sys.stderr)
                print(f"Kernel: {kernel_name}", file=sys.stderr)
                print(f"{'=' * 60}\n", file=sys.stderr)
                run_kernel(
                    kernel_name,
                    tritonbench_args.copy(),
                    input_shard_info,
                    results,
                    active_kernel_mappings,
                    active_metric_mappings,
                    measure_compile_time=args.measure_compile_time,
                    settle_seconds=args.settle_seconds,
                    pin_threads=not args.no_pin_threads,
                )
    else:
        # Run all kernels
        print(
            f"Running all {len(active_kernel_mappings)} kernels...\n", file=sys.stderr
        )
        for kernel_name in active_kernel_mappings:
            print(f"\n{'=' * 60}", file=sys.stderr)
            print(f"Kernel: {kernel_name}", file=sys.stderr)
            print(f"{'=' * 60}\n", file=sys.stderr)
            run_kernel(
                kernel_name,
                tritonbench_args.copy(),
                input_shard_info,
                results,
                active_kernel_mappings,
                active_metric_mappings,
                measure_compile_time=args.measure_compile_time,
                settle_seconds=args.settle_seconds,
                pin_threads=not args.no_pin_threads,
            )

    if args.output:
        write_results_to_json(
            args.output, results, append_to_output=args.append_to_output
        )

    if collected_metrics:
        print_autotune_metrics(collected_metrics)
        if args.autotune_metrics_json:
            export_autotune_metrics(collected_metrics, args.autotune_metrics_json)


if __name__ == "__main__":
    main()
