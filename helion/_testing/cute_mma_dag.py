"""Shared kernels, config helpers and runners for CuTe MMA tests.

``test/test_cute_mma_dag_gpu.py`` (the warp mode) and
``test/test_cute_mma_dag_tcgen05_gpu.py`` (the tensor-memory mode) compile
the same kernels at pinned configs and compare them with the Triton backend.
One runner renders, checks and launches the cute kernel for either mode, and
the Triton reference of a (kernel, inputs, block sizes) is compiled once per
process.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from . import DEVICE
from . import in_ref_eager_mode
from .cute_collective import round_tf32
from .cute_mma_dag_views import seeded_grad_x
import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from helion.runtime.kernel import BoundKernel

LAUNCHES = 2
"""Launches per cute compile whose outputs must agree bitwise: a race or an
uninitialized read shows up as a relaunch that differs."""

DETERMINISM_LAUNCHES = 8
"""The launch count of the rows that keep the long relaunch sweep: the tests
written around races between launches, and one schedule per module with the
most barrier phases per launch."""


def cast_tensor(value: object) -> torch.Tensor:
    assert isinstance(value, torch.Tensor)
    return value


def tensors(result: object) -> tuple[torch.Tensor, ...]:
    """A kernel's outputs as a tuple (a single tensor or a tuple of them)."""
    return result if isinstance(result, tuple) else (cast_tensor(result),)


RUNTIMES = {"warp": "_helion_mma_dag", "tcgen05": "_helion_mma_dag_tc"}
"""The generated module's runtime name for each ``cute_mma_dag`` mode."""


def run_cute(
    fn: Callable[..., object],
    args: tuple[object, ...],
    config: helion.Config,
    *,
    mode: str,
    launches: int = LAUNCHES,
) -> tuple[str, tuple[torch.Tensor, ...]]:
    """Render, check and launch ``fn(*args)`` under the cute backend.

    ``mode`` is the ``cute_mma_dag`` value of the test module (``"warp"`` or
    ``"tcgen05"``): the source must use that mode's runtime MMA
    (``RUNTIMES``) and no fallback lowering, and the tensor-memory mode must
    survive normalization.  ``launches`` launches must agree bitwise; returns
    the source and the first launch's outputs.
    """
    runtime = RUNTIMES[mode]
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    bound = kernel.bind(args)
    with bound.env:
        normalized = bound.config_spec.normalized_config(config)
    if mode == "tcgen05":
        assert normalized.config["cute_mma_dag"] == "tcgen05", normalized
    source = bound.to_code(normalized)
    if mode == "tcgen05":
        assert f"{runtime}.prims.tcgen05_mma(" in source, source
        assert "_helion_mma_dag.mma_" not in source
    else:
        assert f"{runtime}.mma_" in source, source
    assert "_cute_grouped_reduce_shared_two_stage" not in source
    compiled = bound.compile_config(normalized)
    outputs = [tensors(compiled(*args)) for _ in range(launches)]
    torch.cuda.synchronize()
    for other in outputs[1:]:
        for lhs, rhs in zip(outputs[0], other, strict=True):
            assert torch.equal(lhs, rhs)
    return source, outputs[0]


_TRITON_REFERENCES: dict[tuple[object, ...], tuple[torch.Tensor, ...]] = {}


def _argument_key(value: object) -> tuple[object, ...]:
    """A hashable identity of a kernel argument.

    A tensor is its shape, dtype, strides, storage offset and a digest of
    all of its bytes, so two inputs of one shape never share a reference and
    an input the kernel writes in place gets a fresh run once its contents
    changed; other arguments are their type and value.
    """
    if isinstance(value, torch.Tensor):
        raw = value.detach().reshape(-1).contiguous().view(torch.uint8).cpu()
        digest = hashlib.blake2b(raw.numpy().tobytes(), digest_size=16).hexdigest()
        return (
            "tensor",
            tuple(value.shape),
            value.dtype,
            tuple(value.stride()),
            value.storage_offset(),
            digest,
        )
    return ("value", type(value).__name__, repr(value))


_ROUND_TF32 = """
@triton.jit
def _round_tf32(x):
    if x.dtype == tl.float32:
        bits = x.to(tl.int32, bitcast=True)
        finite = (bits & 0x7F800000) != 0x7F800000
        x = tl.where(finite, (bits + 4096) & -8192, bits).to(tl.float32, bitcast=True)
    return x
"""


def _round_tf32_operands(code: str) -> str:
    """Triton code whose TF32 dots read operands rounded to the nearest TF32 number, ties
    away from zero, infinities and NaNs as they are."""
    module = ast.parse(code)
    for node in ast.walk(module):
        if isinstance(node, ast.Call) and "input_precision='tf32'" in map(
            ast.unparse, node.keywords
        ):
            assert ast.unparse(node.func) == "tl.dot"
            node.args[:2] = [
                ast.Call(ast.Name("_round_tf32", ast.Load()), [operand], [])
                for operand in node.args[:2]
            ]
    kernel = next(
        i for i, node in enumerate(module.body) if isinstance(node, ast.FunctionDef)
    )
    module.body[kernel:kernel] = ast.parse(_ROUND_TF32).body
    return ast.unparse(module)


def run_triton(
    fn: Callable[..., object],
    args: tuple[object, ...],
    block_sizes: Sequence[int],
    *,
    cache: bool = True,
    rounded_operands: bool = False,
) -> tuple[torch.Tensor, ...]:
    """The Triton backend's outputs of ``fn(*args)`` at ``block_sizes``.

    With ``rounded_operands`` its TF32 dots read rounded operands, as the warps' MMA
    of the cute backend does with ``cute_mma_dag_loads="lane"`` (TMA rounds ties to
    even, not away from zero). ``tl.dot`` drops the low 13 bits of each.

    With ``cache`` the reference is compiled and launched once per process
    for each (kernel, inputs, block sizes) and kept for the process's life:
    callers compare against the returned tensors and must not write into
    them. Pass ``cache=False`` when the kernel writes an output the caller
    passed in ``args`` and reads afterwards: a cached hit would skip the
    launch that fills it.
    """
    key = None
    if cache:
        values = (_argument_key(value) for value in args)
        key = (fn, tuple(block_sizes), rounded_operands, *values)
    reference = _TRITON_REFERENCES.get(key) if key is not None else None
    if reference is None:
        kernel = helion.kernel(fn, backend="triton", static_shapes=True)
        bound = kernel.bind(args)
        config = helion.Config(block_sizes=list(block_sizes))
        to_code = bound.to_triton_code
        with contextlib.ExitStack() as stack:
            if rounded_operands:
                patched = patch.object(
                    bound,
                    "to_triton_code",
                    lambda *a, **k: _round_tf32_operands(to_code(*a, **k)),
                )
                stack.enter_context(patched)
            compiled = bound.compile_config(config)
        reference = tensors(compiled(*args))
        torch.cuda.synchronize()
        if key is not None:
            # Kept for the worker's life: tens of MB of references at most.
            _TRITON_REFERENCES[key] = reference
    return reference


def assert_close(
    outs: tuple[torch.Tensor, ...],
    refs: tuple[torch.Tensor, ...],
    *,
    scaled: bool = False,
) -> None:
    """``scaled``: the absolute tolerance follows the tensor's magnitude (a
    recurrence of cancelling fp32 sums rounded to bf16 leaves single
    elements a few bf16 ulps of the large terms apart between backends; the
    SIMT cute path shows the same elements against Triton)."""
    for out, ref in zip(outs, refs, strict=True):
        assert out.dtype == ref.dtype and out.shape == ref.shape
        if out.dtype == torch.float32:
            torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
        else:
            atol = 2e-2 * max(1.0, ref.float().abs().max().item()) if scaled else 2e-2
            torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=2e-2)


def assert_tf32_bf16_dot(
    left: torch.Tensor, right: torch.Tensor, *outputs: torch.Tensor
) -> None:
    """Check BF16 dots independently of the FP32 accumulation order.

    Warps round FP32 operands to TF32 in front of ``mma_tf32``. Compute those
    products and their sum in FP64. A chain
    of K FP32 accumulations has forward error at most gamma_K * sum(abs
    products). Use one relative FP32 ulp per step, conservatively allowing
    directed as well as nearest accumulation rounding. The BF16 rounding
    interval of each result must intersect that reference interval; merely
    being one BF16 ulp from another backend is not sufficient.
    """
    assert left.dtype == right.dtype == torch.float32
    assert left.shape[-1] == right.shape[-2]
    assert torch.isfinite(left).all() and torch.isfinite(right).all()
    left64, right64 = (round_tf32(side).double() for side in (left, right))
    reference = left64 @ right64
    magnitude = left64.abs() @ right64.abs()
    steps = left.shape[-1]
    relative_error = steps * torch.finfo(torch.float32).eps
    assert relative_error < 1
    error = relative_error / (1 - relative_error) * magnitude
    for output in outputs:
        assert output.dtype == torch.bfloat16 and output.shape == reference.shape
        assert torch.isfinite(output).all()
        previous = torch.nextafter(output, torch.full_like(output, -torch.inf))
        following = torch.nextafter(output, torch.full_like(output, torch.inf))
        lower = (previous.double() + output.double()) / 2
        upper = (following.double() + output.double()) / 2
        valid = (lower <= reference + error) & (upper >= reference - error)
        assert valid.all(), (
            "BF16 rounding interval misses the TF32 accumulation bound",
            (~valid).nonzero()[:8].tolist(),
        )


CPU_DEVICE = "cpu"


def tf32_se_block_bwd_dw(
    grad_out: torch.Tensor, x: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    """``se_block_bwd_dw`` of the tf32 form that ``seeded_grad_x``
    (``cute_mma_dag_views``) is of ``se_block_bwd_dx``: the widened
    transposed half tile of x as A, the derived chain as B."""
    m, n = x.size()
    grad_w = torch.zeros([n, n], dtype=torch.float32, device=x.device)
    for tile_n1, tile_n2 in hl.tile([n, n]):
        acc_w = hl.zeros([tile_n1, tile_n2], dtype=torch.float32)
        for tile_m in hl.tile(m):
            grad_to_w = (
                2.0
                * grad_out[tile_m, tile_n2].to(torch.float32)
                * x[tile_m, tile_n2].to(torch.float32)
                * s[tile_m, tile_n2].to(torch.float32)
                * (1.0 - s[tile_m, tile_n2].to(torch.float32))
            )
            acc_w += x[tile_m, tile_n1].to(torch.float32).T @ grad_to_w
        grad_w[tile_n1, tile_n2] = acc_w.to(x.dtype)
    return grad_w


TF32_SE_BLOCK: dict[str, Callable[..., torch.Tensor]] = {
    "se_block_bwd_dx": seeded_grad_x,
    "se_block_bwd_dw": tf32_se_block_bwd_dw,
}


def bind_se_block(name: str, *, precision: str | None = None) -> BoundKernel:
    """``TF32_SE_BLOCK[name]`` bound on CPU at (256, 128) fp16 operands,
    under the dot precision ``precision`` where one is given."""
    m, n = 256, 128
    f16 = torch.float16
    x = torch.empty((m, n), dtype=f16, device=CPU_DEVICE)
    w = torch.empty((n, n), dtype=f16, device=CPU_DEVICE)
    args: tuple[object, ...] = (x, x, w, x) if name == "se_block_bwd_dx" else (x, x, x)
    settings = {} if precision is None else {"dot_precision": precision}
    fn = TF32_SE_BLOCK[name]
    return helion.kernel(fn, backend="cute", static_shapes=True, **settings).bind(args)  # type: ignore[arg-type]


def se_block_inputs(m: int = 512, n: int = 256) -> dict[str, torch.Tensor]:
    """Seeded fp16 operands of ``TF32_SE_BLOCK``'s kernels on the test
    device: ``x``, ``w``, the gate ``s = sigmoid(x @ w)`` and the output
    gradient ``grad``."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def randn(*shape: int, scale: float = 1.0) -> torch.Tensor:
        values = torch.randn(
            shape, device=DEVICE, dtype=torch.float32, generator=generator
        )
        return (values * scale).to(torch.float16)

    x = randn(m, n)
    w = randn(n, n, scale=0.05)
    grad = randn(m, n)
    return {"x": x, "w": w, "s": torch.sigmoid(x @ w), "grad": grad}


def compiled_path_mark() -> pytest.MarkDecorator:
    """The mark of the tests that launch pinned compiled configs on a device:
    ref eager mode compiles nothing, and a host without CUDA launches nothing.

    A function, so that importing this module does not ask for CUDA: the test
    module that marks its tests calls it."""
    return pytest.mark.skipif(
        in_ref_eager_mode() or not torch.cuda.is_available(),
        reason="runtime checks require native CUDA and pinned compiled configs",
    )


def _ordinary_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def causal_full_slice_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A GEMM whose K loop's bound follows the row tile (a trip count per
    CTA) and whose output columns are one full slice, the axis a
    thread-block cluster or the fixup grid splits."""
    m, k = a.size()
    n = hl.specialize(b.size(1))
    block_m = hl.register_block_size(m)
    block_k = hl.register_block_size(64, 64)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(m, block_size=block_m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile((tile_m.id + 1) * block_m, block_size=block_k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, :], acc=acc)
        out[tile_m, :] = acc.to(out.dtype)
    return out


def bind_cpu_gemm(shape: tuple[int, int, int], dtype: torch.dtype) -> BoundKernel:
    m, n, k = shape
    args = (
        torch.empty((m, k), dtype=dtype, device=CPU_DEVICE),
        torch.empty((k, n), dtype=dtype, device=CPU_DEVICE),
    )
    return helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True).bind(args)


def normalized_source(bound: BoundKernel, requested: helion.Config) -> str:
    """The source ``bound`` generates for ``requested`` as its spec
    normalizes it."""
    with bound.env:
        config = bound.config_spec.normalized_config(requested)
    return bound.to_code(config)


def persistent_gemm_config(**overrides: object) -> helion.Config:
    """A persistent tcgen05 config of the ``bind_cpu_gemm`` kernel with TMA
    operands and stores, which ``overrides`` extend."""
    values: dict[str, object] = {
        "block_sizes": [128, 128, 64],
        "pid_type": "persistent_blocked",
        "indexing": ["tensor_descriptor"] * 3,
        "tcgen05_ab_stages": 4,
    }
    values.update(overrides)
    return helion.Config(**values)  # pyrefly: ignore[bad-argument-type]


def normalize_config(
    bound: BoundKernel, config: helion.Config, *, fix: bool
) -> dict[str, object]:
    """Normalize a detached config, optionally repairing invalid MMA choices."""
    copied = helion.Config(
        **{k: list(v) if isinstance(v, list) else v for k, v in config.config.items()}  # pyrefly: ignore[bad-argument-type]
    )
    with bound.env:
        bound.config_spec.normalize(copied, _fix_invalid=fix)
    return copied.config


def repaired_config(bound: BoundKernel, config: helion.Config) -> dict[str, object]:
    return normalize_config(bound, config, fix=True)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def flat_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rank-3 batched matmul kernel shared by tcgen05 PDL CPU and GPU tests."""
    batch, m, k = a.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[tile_b.begin, tile_m, tile_k], b[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def residual_gemm(a: torch.Tensor, b: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Rank-2 matmul with exact-shape residual add for tcgen05 epilogue tests."""
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def bias_gemm(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Rank-2 matmul with row-vector bias add for tcgen05 epilogue tests."""
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n].to(torch.float32)).to(out.dtype)
    return out
