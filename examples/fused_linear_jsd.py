"""
Fused Linear JSD Example
========================

This example computes the Jensen-Shannon divergence (JSD) loss between the
logits of a student and a teacher linear head, as used for knowledge
distillation of language models:

    p = softmax(student_input @ student_weight.T / T)
    q = softmax(teacher_input @ teacher_weight.T / T)
    m = (1 - beta) * p + beta * q
    loss = mean over rows of (1 - beta) * KL(p || m) + beta * KL(q || m)

Two autograd functions compute it with the same two Helion kernels: one takes
each row's loss and softmax statistics in two passes over the vocabulary, the
other turns them into the gradient with respect to one head's logits in one
pass. The functions differ in when they take the gradient:

1. ``fused_linear_jsd_fwd`` (``FusedLinearJSDFunction``) is memory-efficient,
   as in Liger Kernel: the forward walks the batch in chunks of rows, computes
   a chunk's logits, loss and logits gradient and turns the gradient into the
   input and weight gradients at once, so the fp32 [chunk, vocab] tensors it
   materializes stay within ``LOGITS_CHUNK_BYTES`` each (chunks are sized
   for fp32 and hold at least one row; a batch that fits the budget is one
   chunk, its logits [batch, vocab]); the backward only rescales the saved
   gradients. Its forward does the work of a forward and a backward (four
   GEMMs with a frozen teacher).
2. ``linear_jsd_fwd`` (``LinearJSDFunction``) splits the work the way autograd
   does: the forward computes the loss only (two GEMMs and the loss kernel)
   and saves the two [batch, vocab] logits, from which the backward computes
   the gradients. It holds those logits between forward and backward, which
   autograd of the PyTorch reference holds as well.

A training step does the same GEMMs either way. At hidden 4096 and vocab
128256 on MI350 the step of ``linear_jsd_fwd`` took 1-2% less time (259 ms
against 261 ms at batch 8192, frozen teacher); ``fused_linear_jsd_fwd`` needs
memory for its chunks rather than for the whole [batch, vocab] logits.

Both return gradients for whichever inputs require them, the teacher's
included (``fused_linear_jsd_fwd`` only for fp32 and float64 heads' inputs).
TritonBench's ``fused_linear_jsd_fwd_tritonbench`` times ``linear_jsd_fwd``'s
forward: its eager and torch.compile baselines compute the loss only, while
Liger's forward computes the gradients as ``fused_linear_jsd_fwd`` does.
"""

# %%
# Imports
# -------

# %%
from __future__ import annotations

from typing import Any
from typing import Callable

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

import helion
from helion._testing import DEVICE
from helion._testing import run_example
import helion.exc
import helion.language as hl

# Chunking in fused_linear_jsd_fwd bounds the materialized [chunk, vocab] fp32
# logits (the student and teacher logits and the logits gradients of a chunk
# are live at once); it is not meant to make chunks small.  Every chunk runs
# its own GEMMs and kernel launches, narrow chunks make narrow GEMMs, and every
# chunk after the first reads and writes the whole [vocab, hidden] weight
# gradient.  At batch 8192, hidden 4096 and vocab 128256 (MI350, frozen
# teacher) the forward took 339 ms with 64 MiB chunks, 266 ms with 512 MiB,
# 261 ms with 1 GiB (four chunks of 2048 rows) and 259 ms in one chunk, at a
# peak of 2.4, 4.1, 6.1 and 13.9 GiB over its inputs.
LOGITS_CHUNK_BYTES = 2**30

# fast_math's approximate exp and division flush fp32 subnormal probabilities to
# zero, so the kernels clamp the mixture to fp32 tiny before taking its log
# (log 0 = -inf and p * (log p - log m) would be 0 * inf = NaN).
FP32_TINY = torch.finfo(torch.float32).tiny

# %%
# Helion JSD Kernels
# ------------------
# ``jsd_loss_kernel`` computes each row's JSD and the statistics of both
# softmaxes: log_softmax(x / T) = (x / T - row max) - log(row sum of exp).
# ``jsd_grad_kernel`` takes the gradient with respect to one head's logits
# from the logits of both heads and those statistics.


# %%
# fast_math: approximate exp, log and division; see FP32_TINY for the clamp
# on the mixture before its log.
@helion.kernel(fast_math=True)
def jsd_loss_kernel(
    beta: float,
    temperature: float,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Compute the per-row JSD loss and the softmax statistics of both heads.

    Two passes over each row: the first keeps a running max and sum of exp of
    both heads' scaled logits (online softmax), the second sums both KL terms.

    Args:
        beta: Weight of the teacher in the mixture (0 = student only)
        temperature: Softmax temperature
        student_logits: Student logits [rows, vocab]
        teacher_logits: Teacher logits [rows, vocab]

    Returns:
        loss: Per-row JSD [rows]
        student_max, student_log_sum: Per-row max of the student's scaled
            logits and log of the sum of exp(scaled logits - max) [rows]
        teacher_max, teacher_log_sum: The same for the teacher [rows]
        student_kl, teacher_kl: Per-row KL(p || m) and KL(q || m) [rows]
    """
    rows, vocab = student_logits.size()
    # Registered in this order, a config's block_sizes are [rows, vocab].
    block_rows = hl.register_block_size(rows)
    block_v = hl.register_block_size(vocab)
    loss = student_logits.new_empty(rows, dtype=torch.float)
    student_max = torch.empty_like(loss)
    student_log_sum = torch.empty_like(loss)
    teacher_max = torch.empty_like(loss)
    teacher_log_sum = torch.empty_like(loss)
    student_kl = torch.empty_like(loss)
    teacher_kl = torch.empty_like(loss)

    for tile in hl.tile(rows, block_size=block_rows):
        s_max = hl.full([tile], float("-inf"), dtype=torch.float32)
        t_max = hl.full([tile], float("-inf"), dtype=torch.float32)
        s_sum = hl.zeros([tile], dtype=torch.float32)
        t_sum = hl.zeros([tile], dtype=torch.float32)
        for tile_v in hl.tile(vocab, block_size=block_v):
            s = student_logits[tile, tile_v].to(torch.float) / temperature
            t = teacher_logits[tile, tile_v].to(torch.float) / temperature
            s_next = torch.maximum(s_max, torch.amax(s, dim=1))
            t_next = torch.maximum(t_max, torch.amax(t, dim=1))
            s_sum = s_sum * torch.exp(s_max - s_next) + torch.exp(
                s - s_next[:, None]
            ).sum(dim=1)
            t_sum = t_sum * torch.exp(t_max - t_next) + torch.exp(
                t - t_next[:, None]
            ).sum(dim=1)
            s_max = s_next
            t_max = t_next
        s_log_sum = torch.log(s_sum)
        t_log_sum = torch.log(t_sum)

        # JSD = (1-beta) * KL(student || m) + beta * KL(teacher || m)
        # KL(p || q) = sum(p * (log(p) - log(q)))
        s_kl = hl.zeros([tile], dtype=torch.float32)
        t_kl = hl.zeros([tile], dtype=torch.float32)
        for tile_v in hl.tile(vocab, block_size=block_v):
            s_log_prob = (
                student_logits[tile, tile_v].to(torch.float) / temperature
                - s_max[:, None]
            ) - s_log_sum[:, None]
            t_log_prob = (
                teacher_logits[tile, tile_v].to(torch.float) / temperature
                - t_max[:, None]
            ) - t_log_sum[:, None]
            s_prob = torch.exp(s_log_prob)
            t_prob = torch.exp(t_log_prob)
            m = (1 - beta) * s_prob + beta * t_prob
            log_m = torch.log(torch.clamp(m, min=FP32_TINY))
            s_kl = s_kl + (s_prob * (s_log_prob - log_m)).sum(dim=1)
            t_kl = t_kl + (t_prob * (t_log_prob - log_m)).sum(dim=1)

        loss[tile] = (1 - beta) * s_kl + beta * t_kl
        student_max[tile] = s_max
        student_log_sum[tile] = s_log_sum
        teacher_max[tile] = t_max
        teacher_log_sum[tile] = t_log_sum
        student_kl[tile] = s_kl
        teacher_kl[tile] = t_kl

    return (
        loss,
        student_max,
        student_log_sum,
        teacher_max,
        teacher_log_sum,
        student_kl,
        teacher_kl,
    )


# %%
# fast_math: approximate exp, log and division; see FP32_TINY for the clamp
# on the mixture before its log.
@helion.kernel(fast_math=True)
def jsd_grad_kernel(
    weight: float,
    other_weight: float,
    temperature: float,
    logits: torch.Tensor,
    other_logits: torch.Tensor,
    row_max: torch.Tensor,
    row_log_sum: torch.Tensor,
    other_max: torch.Tensor,
    other_log_sum: torch.Tensor,
    kl: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Gradient of the per-row JSD with respect to one head's logits.

    Through the softmax, d(JSD)/d(logits) = weight / T * p * (log(p / m) - KL(p || m)),
    where p is this head's softmax, m = weight * p + other_weight * q the
    mixture and q the other head's softmax.  For the student, weight is
    1 - beta and other_weight beta; for the teacher the other way round.  The
    statistics are those of ``jsd_loss_kernel``.  ``scale``, a 0-d fp32
    tensor, multiplies the gradient in fp32, as autograd of the reference
    applies grad_output and the mean's 1 / rows before any cast to the
    logits' dtype.

    Returns:
        Gradient of the per-row loss (not of its mean), times scale if given,
        w.r.t. logits [rows, vocab]
    """
    rows, vocab = logits.size()
    grad = torch.empty_like(logits, dtype=torch.float)
    for tile, tile_v in hl.tile([rows, vocab]):
        log_p = (
            logits[tile, tile_v].to(torch.float) / temperature - row_max[tile][:, None]
        ) - row_log_sum[tile][:, None]
        log_q = (
            other_logits[tile, tile_v].to(torch.float) / temperature
            - other_max[tile][:, None]
        ) - other_log_sum[tile][:, None]
        p = torch.exp(log_p)
        q = torch.exp(log_q)
        log_m = torch.log(torch.clamp(weight * p + other_weight * q, min=FP32_TINY))
        g = (weight / temperature) * p * ((log_p - log_m) - kl[tile][:, None])
        if scale is not None:
            g = g * scale[()]
        grad[tile, tile_v] = g
    return grad


# %%
# JSD Loss Kernel for Unit Tests
# ------------------------------
# This kernel computes the mean JSD loss from logits (without gradients) with
# torch.softmax and torch.log_softmax.


# %%
# fast_math: approximate exp, log and division; see FP32_TINY for the clamp
# on the mixture before its log.
@helion.kernel(fast_math=True, ignore_warnings=[helion.exc.TensorOperationInWrapper])
def fused_linear_jsd_kernel(
    beta: float,
    ignore_index: int,
    temperature: float,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    """
    Compute JSD loss from pre-computed logits.

    This kernel is kept for unit testing the JSD computation in isolation.
    The autograd functions below use jsd_loss_kernel and jsd_grad_kernel.
    """
    batch_size, _vocab_size = student_logits.size()
    loss = student_logits.new_empty(batch_size, dtype=torch.float)

    for tile in hl.tile(batch_size):
        # Scale by temperature
        student_scaled = student_logits[tile, :] / temperature
        teacher_scaled = teacher_logits[tile, :] / temperature

        # Compute softmax probabilities
        student_prob = torch.softmax(student_scaled.to(torch.float), dim=-1)
        teacher_prob = torch.softmax(teacher_scaled.to(torch.float), dim=-1)

        # Compute log probabilities for KL divergence
        student_log_prob = torch.log_softmax(student_scaled.to(torch.float), dim=-1)
        teacher_log_prob = torch.log_softmax(teacher_scaled.to(torch.float), dim=-1)

        # Compute mixture distribution: m = (1-beta)*student + beta*teacher
        m = (1 - beta) * student_prob + beta * teacher_prob
        log_m = torch.log(torch.clamp(m, min=FP32_TINY))

        # JSD = (1-beta) * KL(student || m) + beta * KL(teacher || m)
        student_kl = (student_prob * (student_log_prob - log_m)).sum(dim=-1)
        teacher_kl = (teacher_prob * (teacher_log_prob - log_m)).sum(dim=-1)
        jsd_loss = (1 - beta) * student_kl + beta * teacher_kl

        loss[tile] = jsd_loss

    return loss.mean()


# %%
# Autograd Functions
# ------------------


# %%
def _chunk_bounds(batch_size: int, vocab_size: int) -> list[tuple[int, int]]:
    """Row ranges of the chunks: the fewest chunks whose [chunk, vocab] fp32
    logits fit LOGITS_CHUNK_BYTES, with row counts that differ by at most one
    (no narrow tail chunk, and at most two chunk shapes for the kernels to
    compile).  An empty batch is one empty chunk."""
    max_rows = max(1, LOGITS_CHUNK_BYTES // (vocab_size * 4))
    num_chunks = max(1, -(-batch_size // max_rows))
    rows, longer = divmod(batch_size, num_chunks)
    bounds = []
    start = 0
    for chunk_id in range(num_chunks):
        end = start + rows + (chunk_id < longer)
        bounds.append((start, end))
        start = end
    return bounds


def _linear_grads_from_chunk(
    grad_logits: Tensor,
    input_chunk: Tensor,
    weight: Tensor,
    grad_input_rows: Tensor | None,
    grad_weight: Tensor | None,
    first_chunk: bool,
) -> None:
    """Add a chunk's contribution to one head's input and weight gradients:
    grad_input = grad_logits @ weight, written straight into the chunk's rows,
    and grad_weight += grad_logits.T @ input, whose first chunk writes the
    buffer so that later chunks accumulate in place (the add rides the GEMM).
    grad_logits is the fp32 gradient of the per-row loss sum: the backward
    applies grad_output, which the forward does not know, and 1 / batch.
    Both gradients land in fp32 buffers: the weight gradient's GEMM runs in
    fp32, the input gradient's in fp32 or, for a float64 head, in float64.
    The input-gradient GEMM takes no bf16 or fp16 weight (torch.mm refuses
    the mixed dtypes and raises): cast to fp16, the gradient of the sum and
    its product can exceed fp16's range where eager's, of grad_output times
    the mean, fit.  linear_jsd_fwd, whose backward knows grad_output, takes
    such heads."""
    if grad_input_rows is not None:
        if weight.dtype == torch.float64:
            grad_input_rows.copy_(grad_logits.to(weight.dtype) @ weight)
        else:
            torch.mm(grad_logits, weight, out=grad_input_rows)
    if grad_weight is not None:
        if first_chunk:
            torch.mm(grad_logits.T, input_chunk.float(), out=grad_weight)
        else:
            grad_weight.addmm_(grad_logits.T, input_chunk.float())


# %%
class FusedLinearJSDFunction(torch.autograd.Function):
    """
    Memory-efficient fused linear + JSD using chunking.

    The forward pass computes the gradients w.r.t. the inputs and weights that
    require them, avoiding the need to store the full [batch, vocab] logits
    tensor for backward.  The input gradients are those of fp32 and float64
    heads only (_linear_grads_from_chunk).
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        student_input: Tensor,
        student_weight: Tensor,
        teacher_input: Tensor,
        teacher_weight: Tensor,
        beta: float,
        ignore_index: int,
        temperature: float,
    ) -> Tensor:
        """
        Forward pass with chunking to reduce memory usage.

        Instead of materializing [batch, vocab] logits beyond the byte budget, we:
        1. Process in chunks along the batch dimension
        2. Compute logits per-chunk: chunk_logits = chunk_input @ weight.T
        3. Compute JSD loss and grad_logits per-chunk
        4. Convert grad_logits to grad_input = grad_logits @ weight and
           accumulate grad_weight += grad_logits.T @ chunk_input

        This way we only ever have [chunk_size, vocab] logits in memory.
        """
        batch_size = student_input.shape[0]
        vocab_size = student_weight.shape[0]
        chunks = _chunk_bounds(batch_size, vocab_size)

        # Gradient buffers for the inputs that require them, written (not
        # accumulated into) by the first chunk: every row of an input
        # gradient belongs to exactly one chunk and a weight gradient starts
        # from the first chunk's GEMM, so neither needs a zero fill.
        # Contiguous so the row slices are plain GEMM outputs.
        def buffer(t: Tensor, needed: bool) -> Tensor | None:
            return t.new_empty(t.shape, dtype=torch.float) if needed else None

        # needs_input_grad follows requires_grad, not the grad mode: under
        # torch.no_grad the gradients of inputs that require them are taken
        # all the same (the CuTe catalogue's forward case relies on this).
        needs = ctx.needs_input_grad
        grad_student_input = buffer(student_input, needs[0])
        grad_student_weight = buffer(student_weight, needs[1])
        grad_teacher_input = buffer(teacher_input, needs[2])
        grad_teacher_weight = buffer(teacher_weight, needs[3])
        loss_chunks: list[Tensor] = []

        for chunk_id, (start_idx, end_idx) in enumerate(chunks):
            first_chunk = chunk_id == 0

            # Get chunk of inputs
            student_input_chunk = student_input[start_idx:end_idx]
            teacher_input_chunk = teacher_input[start_idx:end_idx]

            # Compute logits for this chunk only: [chunk, vocab]
            student_logits_chunk = student_input_chunk @ student_weight.T
            teacher_logits_chunk = teacher_input_chunk @ teacher_weight.T

            # JSD loss of the chunk's rows and the statistics of both softmaxes
            loss_chunk, s_max, s_log_sum, t_max, t_log_sum, s_kl, t_kl = (
                jsd_loss_kernel(
                    beta, temperature, student_logits_chunk, teacher_logits_chunk
                )
            )
            loss_chunks.append(loss_chunk)

            if needs[0] or needs[1]:
                grad_logits = jsd_grad_kernel(
                    1 - beta,
                    beta,
                    temperature,
                    student_logits_chunk,
                    teacher_logits_chunk,
                    s_max,
                    s_log_sum,
                    t_max,
                    t_log_sum,
                    s_kl,
                )
                _linear_grads_from_chunk(
                    grad_logits,
                    student_input_chunk,
                    student_weight,
                    None
                    if grad_student_input is None
                    else grad_student_input[start_idx:end_idx],
                    grad_student_weight,
                    first_chunk,
                )
            if needs[2] or needs[3]:
                grad_logits = jsd_grad_kernel(
                    beta,
                    1 - beta,
                    temperature,
                    teacher_logits_chunk,
                    student_logits_chunk,
                    t_max,
                    t_log_sum,
                    s_max,
                    s_log_sum,
                    t_kl,
                )
                _linear_grads_from_chunk(
                    grad_logits,
                    teacher_input_chunk,
                    teacher_weight,
                    None
                    if grad_teacher_input is None
                    else grad_teacher_input[start_idx:end_idx],
                    grad_teacher_weight,
                    first_chunk,
                )

        # Mean of the per-row losses over the batch: one reduction kernel
        total_loss = (
            loss_chunks[0] if len(loss_chunks) == 1 else torch.cat(loss_chunks)
        ).mean()

        # Save for backward; the gradients are of the per-row loss sum, the
        # backward applies the mean's 1 / batch_size.
        ctx.save_for_backward(
            grad_student_input,
            grad_student_weight,
            grad_teacher_input,
            grad_teacher_weight,
        )
        ctx.batch_size = batch_size

        return total_loss

    @staticmethod
    @once_differentiable
    def backward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        *grad_outputs: Any,  # noqa: ANN401
    ) -> tuple[Tensor | None, ...]:
        """
        Backward pass: rescale the precomputed gradients by grad_output and
        the mean's 1 / batch_size.  Not differentiable again: the gradients
        were taken without autograd.
        """
        (grad_output,) = grad_outputs
        if ctx.batch_size == 0:
            # No rows: the saved weight gradients are zero and the input
            # gradients empty whatever grad_output is, as in autograd of the
            # reference (scaling them by grad_output / 0 would make NaNs).
            grads = list(ctx.saved_tensors)
        else:
            scale = grad_output / ctx.batch_size
            grads = [None if g is None else scale * g for g in ctx.saved_tensors]

        # Return gradients for: student_input, student_weight, teacher_input,
        # teacher_weight, beta, ignore_index, temperature
        return (*grads, None, None, None)


# %%
@torch.compiler.assume_constant_result
def _grad_scale_in_kernel() -> bool:
    """
    Whether ``LinearJSDFunction``'s backward passes its scale to
    ``jsd_grad_kernel``, which applies it on every backend but Pallas. On
    Pallas the backward launches the kernel without it, as
    ``FusedLinearJSDFunction`` does, and multiplies its fp32 result by the
    scale on the host, an fp32 product rounded as the kernel's: Pallas puts
    the 0-d scale in TPU scalar memory, from which Mosaic loads only
    scalars, and renders ``scale[()]`` as a load of the whole one-element
    block, which the TPU lowering rejects ("Can only load scalars from
    SMEM"). The choice reads the kernel's backend when the backward runs,
    which a caller can set after importing this module. Dynamo cannot read
    a kernel's settings; it takes this function's result as a constant of
    the trace, so a compiled backward makes the eager choice of the time it
    was traced (after switching backends, ``torch._dynamo.reset()``).
    """
    return jsd_grad_kernel.settings.backend != "pallas"


# %%
class LinearJSDFunction(torch.autograd.Function):
    """
    Linear + JSD with autograd's split of the work.

    The forward computes the loss only and saves the [batch, vocab] logits of
    both heads; the backward computes the logits gradients from them and the
    gradients w.r.t. the inputs and weights that require them.
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        student_input: Tensor,
        student_weight: Tensor,
        teacher_input: Tensor,
        teacher_weight: Tensor,
        beta: float,
        ignore_index: int,
        temperature: float,
    ) -> Tensor:
        """Two lm-head GEMMs and the loss kernel; returns the mean loss."""
        student_logits = student_input @ student_weight.T
        teacher_logits = teacher_input @ teacher_weight.T
        loss, *stats = jsd_loss_kernel(
            beta, temperature, student_logits, teacher_logits
        )
        # A GEMM operand is kept only when the other operand of its GEMM needs
        # a gradient, so a frozen teacher's input and weight are not (they may
        # be inference tensors, which cannot be saved).
        needs = ctx.needs_input_grad
        ctx.save_for_backward(
            student_input if needs[1] else None,
            student_weight if needs[0] else None,
            teacher_input if needs[3] else None,
            teacher_weight if needs[2] else None,
            student_logits,
            teacher_logits,
            *stats,
        )
        ctx.beta = beta
        ctx.temperature = temperature
        return loss.mean()

    @staticmethod
    @once_differentiable
    def backward(  # pyrefly: ignore [bad-override]
        ctx: Any,  # noqa: ANN401
        *grad_outputs: Any,  # noqa: ANN401
    ) -> tuple[Tensor | None, ...]:
        """
        One pass over the saved logits per head whose input or weight needs a
        gradient, then that head's GEMMs.  As in autograd of the reference,
        the logits gradient is scaled by grad_output / batch_size in fp32 (by
        the pass, or on the host: ``_grad_scale_in_kernel``) before its cast
        to the logits' dtype, in which the GEMMs run (bf16 under autocast).
        Not differentiable again: the logits gradient is taken without
        autograd.
        """
        (grad_output,) = grad_outputs
        (
            student_input,
            student_weight,
            teacher_input,
            teacher_weight,
            student_logits,
            teacher_logits,
            s_max,
            s_log_sum,
            t_max,
            t_log_sum,
            s_kl,
            t_kl,
        ) = ctx.saved_tensors
        beta = ctx.beta
        temperature = ctx.temperature
        needs = ctx.needs_input_grad
        scale = grad_output / student_logits.shape[0]
        # The kernel applies the scale, or on Pallas the host does.
        kernel_scale = scale if _grad_scale_in_kernel() else None
        grads: list[Tensor | None] = [None, None, None, None]
        if needs[0] or needs[1]:
            dtype = student_logits.dtype
            grad_logits = jsd_grad_kernel(
                1 - beta,
                beta,
                temperature,
                student_logits,
                teacher_logits,
                s_max,
                s_log_sum,
                t_max,
                t_log_sum,
                s_kl,
                kernel_scale,
            )
            if kernel_scale is None:
                grad_logits.mul_(scale)
            grad_logits = grad_logits.to(dtype)
            if needs[0]:
                grads[0] = grad_logits @ student_weight.to(dtype)
            if needs[1]:
                grads[1] = grad_logits.T @ student_input.to(dtype)
        if needs[2] or needs[3]:
            dtype = teacher_logits.dtype
            grad_logits = jsd_grad_kernel(
                beta,
                1 - beta,
                temperature,
                teacher_logits,
                student_logits,
                t_max,
                t_log_sum,
                s_max,
                s_log_sum,
                t_kl,
                kernel_scale,
            )
            if kernel_scale is None:
                grad_logits.mul_(scale)
            grad_logits = grad_logits.to(dtype)
            if needs[2]:
                grads[2] = grad_logits @ teacher_weight.to(dtype)
            if needs[3]:
                grads[3] = grad_logits.T @ teacher_input.to(dtype)

        # Gradients for: student_input, student_weight, teacher_input,
        # teacher_weight, beta, ignore_index, temperature
        return (*grads, None, None, None)


# %%
# Forward Functions
# -----------------


# %%
def fused_linear_jsd_fwd(
    beta: float,
    ignore_index: int,
    temperature: float,
    student_weight: torch.Tensor,
    teacher_weight: torch.Tensor,
    student_input: torch.Tensor,
    teacher_input: torch.Tensor,
) -> torch.Tensor:
    """
    Compute fused linear + JSD loss, taking the gradients in the forward.

    This is the memory-efficient entry point (FusedLinearJSDFunction).  It
    takes the input gradients of fp32 and float64 heads only; linear_jsd_fwd
    also takes those of bf16 and fp16 heads.
    """
    return FusedLinearJSDFunction.apply(
        student_input,
        student_weight,
        teacher_input,
        teacher_weight,
        beta,
        ignore_index,
        temperature,
    )


# %%
def linear_jsd_fwd(
    beta: float,
    ignore_index: int,
    temperature: float,
    student_weight: torch.Tensor,
    teacher_weight: torch.Tensor,
    student_input: torch.Tensor,
    teacher_input: torch.Tensor,
) -> torch.Tensor:
    """
    Compute linear + JSD loss with a loss-only forward (LinearJSDFunction);
    the gradients are computed in the backward from the saved logits.
    """
    return LinearJSDFunction.apply(
        student_input,
        student_weight,
        teacher_input,
        teacher_weight,
        beta,
        ignore_index,
        temperature,
    )


# %%
# Benchmark Entry Point Function
# ------------------------------


# %%
def fused_linear_jsd_fwd_tritonbench(
    tb_op: object,
    student_input: torch.Tensor,
    teacher_input: torch.Tensor,
    label: torch.Tensor | None = None,
) -> Callable[[], torch.Tensor]:
    """
    TritonBench entry: times the forward of linear_jsd_fwd, which computes the
    loss only, as the operator's eager and torch.compile baselines do.
    """
    assert label is None
    # pyrefly: ignore [missing-attribute]
    baseline_op = tb_op.baseline_op
    beta = baseline_op.jsd.beta
    ignore_index = baseline_op.jsd.ignore_index
    temperature = baseline_op.temperature
    student_weight = baseline_op.student_lin.weight
    teacher_weight = baseline_op.teacher_lin.weight
    return lambda: linear_jsd_fwd(
        beta,
        ignore_index,
        temperature,
        student_weight,
        teacher_weight,
        student_input,
        teacher_input,
    )


# %%
# Reference Implementation
# ------------------------


# %%
def fused_linear_jsd_pytorch(
    beta: float,
    ignore_index: int,
    temperature: float,
    student_weight: torch.Tensor,
    teacher_weight: torch.Tensor,
    student_input: torch.Tensor,
    teacher_input: torch.Tensor,
) -> torch.Tensor:
    """Reference PyTorch implementation for verification."""
    student_logits = student_input @ student_weight.T
    teacher_logits = teacher_input @ teacher_weight.T

    # Scale by temperature
    student_scaled = student_logits / temperature
    teacher_scaled = teacher_logits / temperature

    # Compute probabilities
    student_prob = torch.softmax(student_scaled.to(torch.float), dim=-1)
    teacher_prob = torch.softmax(teacher_scaled.to(torch.float), dim=-1)

    # Compute log probabilities
    student_log_prob = torch.log_softmax(student_scaled.to(torch.float), dim=-1)
    teacher_log_prob = torch.log_softmax(teacher_scaled.to(torch.float), dim=-1)

    # Mixture distribution, clamped as in the kernels: ROCm's eager softmax
    # flushes fp32 subnormal probabilities to zero as well
    m = (1 - beta) * student_prob + beta * teacher_prob
    log_m = torch.log(torch.clamp(m, min=FP32_TINY))

    # JSD = (1-beta) * KL(student || m) + beta * KL(teacher || m)
    student_kl = (student_prob * (student_log_prob - log_m)).sum(dim=-1)
    teacher_kl = (teacher_prob * (teacher_log_prob - log_m)).sum(dim=-1)
    loss = (1 - beta) * student_kl + beta * teacher_kl

    return loss.mean()


# %%
# Verification Function
# ---------------------


# %%
def check(m: int, n: int, k: int) -> None:
    """fused_linear_jsd_fwd's loss; the student's input and weight require
    gradients, as in training, so the timed forward also takes them."""
    student_input = torch.rand([m, n], device=DEVICE, dtype=torch.float)
    teacher_input = torch.rand([m, n], device=DEVICE, dtype=torch.float)
    student_weight = torch.rand([k, n], device=DEVICE, dtype=torch.float)
    teacher_weight = torch.rand([k, n], device=DEVICE, dtype=torch.float)
    student_input.requires_grad_(True)
    student_weight.requires_grad_(True)
    run_example(
        fused_linear_jsd_fwd,
        fused_linear_jsd_pytorch,
        (0.5, -100, 1.0, student_weight, teacher_weight, student_input, teacher_input),
    )


# %%
def check_loss_only(m: int, n: int, k: int) -> None:
    """linear_jsd_fwd's loss and its gradients against autograd of the reference."""
    student_input = torch.rand([m, n], device=DEVICE, dtype=torch.float)
    teacher_input = torch.rand([m, n], device=DEVICE, dtype=torch.float)
    student_weight = torch.rand([k, n], device=DEVICE, dtype=torch.float)
    teacher_weight = torch.rand([k, n], device=DEVICE, dtype=torch.float)
    student_input.requires_grad_(True)
    student_weight.requires_grad_(True)
    run_example(
        linear_jsd_fwd,
        fused_linear_jsd_pytorch,
        (0.5, -100, 1.0, student_weight, teacher_weight, student_input, teacher_input),
        bwd=True,
    )


# %%
# Main Function
# -------------


# %%
def main() -> None:
    check(1024, 4096, 128256)
    check_loss_only(1024, 4096, 128256)


if __name__ == "__main__":
    main()
