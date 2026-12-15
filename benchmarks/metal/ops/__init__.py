"""One module per operator: the dashboard's nightly kernels and the
operators of LLM inference (``manifest.LLM_KERNELS``).

Each module defines the same math four ways, all taking the cell's inputs
positionally in the order ``inputs`` returns them:

- ``inputs(case, generator)``: the host (CPU) input tensors, in the dtype the
  operator runs at.
- ``reference(*inputs)``: the oracle, from the host inputs.  It computes in
  float64 on the CPU unless its docstring says otherwise.
- ``eager(*inputs)``: the PyTorch baseline, for a nightly kernel the one
  its example in ``examples/`` checks Helion against; also what
  ``torch_compile`` compiles.
- ``helion(*inputs)``: for a nightly kernel, the Helion example the
  dashboard runs (int4_gemm's copy of it in ``_int4_gemm_metal.py``); for
  an LLM operator, kernels of ``_llm_kernels.py`` (qmm_affine4's and
  qmv_affine4's of ``_affine_qmm_rounded.py``).
- ``mlx(*inputs)``: the strongest idiomatic MLX formulation; the ``mlx``
  provider runs it uncompiled and ``mlx_compile`` under ``mx.compile``.

A module whose kernel in the manifest sets ``op_tolerance`` also defines
``tolerance(*inputs)``, the (rtol, atol) every provider is checked at for
these inputs, and ``extra_gates(*inputs)``, further references named
providers must match as well (possibly none): its ``reference`` is exact
math and the bound is its contract's (rope, whose table readers also match
the product of their tables).

``MODE`` is ``"fwd"`` or ``"bwd"``.  A backward operator's ``eager``,
``helion`` and ``mlx`` are forwards; the harness differentiates them with
respect to ``GRAD_WRT`` for the cotangent input ``dy``, and its ``reference``
returns the gradients directly.  ``HELION_KERNELS`` lists the Helion kernels
``helion`` runs.

Deliberate differences from the dashboard: forward inputs do not require
grad (TritonBench's do, which adds autograd bookkeeping to eager calls);
``eager`` is the example's baseline rather than TritonBench's (e.g. softmax's
is ``F.softmax`` where TritonBench's ``naive_softmax`` is hand-written); the
``helion`` of gemm, layer_norm, rms_norm, rope and softmax calls the
example's forward kernel itself (``matmul``, ``layer_norm_fwd``,
``rms_norm_fwd``, ``rope_fwd``, ``softmax_two_pass``) rather than its
``torch.autograd.Function`` wrapper, as ``eager`` and ``mlx`` call plain ops,
while layer_norm-bwd and rms_norm-bwd keep the wrapper, which the harness
differentiates; and
every kernel uses the same timing budgets, where ``benchmarks/run.py`` raises
gemm's ``--rep`` to 3000 ms; and grouped_gemm's ``helion`` runs a kernel of
this package (``_grouped_gemm_grid``) rather than the example's, so that its
config chooses the launch, and it reads the groups' row offsets as an
input built outside timing (see ``grouped_gemm.py``); qmm_affine4's runs
``_affine_qmm_rounded`` rather than the LLM study's ``affine_qmm``, so that
its cells of 4 rows or more multiply fp16 operands as MLX's do on an M5 and
its 1-row cells take a mat-vec form as MLX's do (see its docstring);
qmv_affine4's runs that kernel too rather than the LLM study's
``affine_qmv``, so that its 4-row cells leave the mat-vec form as MLX's
dispatch does (see ``qmv_affine4.py``); int4_gemm's runs
``_int4_gemm_metal``, the example's kernel without the zero fill of its
output; and q6k_matmul's ``q6k_qmm`` takes fp32 activations and computes
at the precision of its llama.cpp b13311 baseline for each row count: at
one row each 16-weight group's float32 sum of products scaled once, as
llama.cpp's mat-vec scales partial sums; at 2 to 16 rows the weights exact
in float32, as its few-row MMA kernels; past 16 rows the LLM study's form,
weights rounded to fp16, with the activations rounded to fp16 where
llama.cpp's tensor mat-mat truncates them to TF32, as Helion's MPP matmul
has no relaxed-precision setting (see its docstring); and rope's
``reference`` is RoPE as exact math (float64 angles)
rather than the float64 product of the fp32 tables, with every provider
checked at the contract's bound for fp32 angles, so that MLX's
``mx.fast.rope``, which computes its angles in the kernel, is held to the
same standard as the table readers; those also pass the old check, the
product of their tables at FP32's tolerance (see its docstring).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

# Row chunk for host references, bounding their float64 temporaries.
REFERENCE_ROWS = 1024


def f64(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(t.double() for t in tensors)
