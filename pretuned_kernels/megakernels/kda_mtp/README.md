# Kimi-K3 KDA verify megakernel (Gluon)

One launch for the KDA layer's speculative verification step: the TP8 shard
(12 heads), one request, T = 8 draft tokens, ReplaySSM cache ring. The output
projection's TP all-reduce is left out. The roots and how they are scheduled
are described in the docstring of `kda_mtp_verify.py`.

```
python -m pretuned_kernels.megakernels.kda_mtp.kda_mtp_verify   # check, then time vs SGLang
SGL_NVIDIA_MEGA=/path/to/sgl-nvidia-mega \
    python -m pretuned_kernels.megakernels.kda_mtp.mega_compare  # + sgl-nvidia-mega
```

`correctness_check()` needs neither baseline: it compares the output and every
cache write with the FP32 PyTorch reference (`_reference.py`), for a request and
for a padding slot, and runs the step twice for the same bits. Without SGLang,
`main()` times the kernel alone.

## Numbers (1 x GB300, us)

Cold L2 by a 256 MB *read* flush before each call (no dirty lines to write
back). "Single" is one CUDA-graph replay, event timed, trimmed mean; "steady" is
20 x (flush, call) in one graph minus a graph of the flushes, per call (the
graph launch amortized, as in a whole-model graph). The three run interleaved in
one process (`mega_compare.py`); ranges over 4 processes of 3 rounds.

| | single | steady |
|---|---|---|
| Helion (this kernel) | 33.1-34.0 | 28.6-29.1 |
| sgl-nvidia-mega (3 PDL kernels) | 31.9-33.6 | 28.3-28.6 |
| SGLang AUTO verify path | 37.0-37.9 | 30.9-31.2 |

The projection GEMMs run at HBM speed (about 20 us); the rest is the recurrence
chain after them. Interleave other kernels between calls when you time it (as
the benches do): back to back, the kernel's code stays in the SMs' instruction
caches and it looks faster than it is in a model.

## What matters

- Split-K projections store a partial per split and their readers sum them in
  split order (no atomics: deterministic; FP32 atomic sums were 0.5-1.0 us
  faster in the steady state, not in a single replay). The recurrence sums the
  4 q/k/v partials once and reads the shifted conv taps back through its
  task-private scratch; summing the 4 partials in each of the 4 taps instead
  reads 4x the L2 bytes (+0.3-0.8 us single, +0.2-0.3 us steady on GB300).
- The recurrence waits for f_a first and computes the decay while the q/k/v
  projection finishes; it reads the q/k/v sums only after. The compiler places
  each scoped wait at the first read of what it orders, in source order: the
  read order in the source is the wait order.
- The norm reads the gate (ready early) before the recurrence output.
- f_a runs as 8 K splits of 896 with beta computed in the same tasks by a
  register dot from a plain-load alias of the hidden states (`hidp`): a second
  TMA dot, or `hl.prefetch` calls in those tasks, made the f_a root 2x slower.
- No L2 prefetch at the end of the gate projection: a root's release waits for
  its trailing prefetch issue (it delayed the norm about 3 us); the output
  projection's producer loads `w_out` ahead of its wait anyway.
- Every global load before any layout conversion in the recurrence (a
  conversion is a shared-memory round trip with a CTA barrier, serializing the
  load latencies), per-channel vectors loaded as [8, C] (zero-stride index)
  rather than broadcast, and the conv weight passed contiguous.

## Tried, no gain

Per-head WY chunked delta rule; full-head (128-row) recurrence tasks; the norm
fused into the output projection; the decay as its own root; the gate
projection after the recurrence on its SMs; O-proj self-prefetch of its tail
weights; 6-way K split; K = 128 projection steps; norm by last arriver in the
recurrence. For the deterministic q/k/v sum (GB300): shifting the summed rows
in registers (a select-and-sum: +43%; a 0/1 shift matrix dot: +5%), 32- or
64-row recurrence tasks to share the sums (+7%, +39%), 2 K splits of 64-row
tiles (+5%), 8-token projection tiles (shared memory overflow), and the conv
per token in the delta rule's layout (one scratch round trip fewer, 4.5x
slower).
