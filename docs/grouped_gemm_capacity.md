# Capacity-Dispatched Grouped GEMM (MoE) Recipe

This recipe covers grouped matrix multiplication for the *capacity-dispatched*
regime typical of Mixture-of-Experts (MoE) layers.  It accompanies the
`examples/grouped_gemm_capacity.py` example (kernels + guards +
autograd wiring) and complements the jagged variants in
`examples/grouped_gemm.py`.

## The regime

A router packs `total_M` token rows into `A_packed` sorted by expert, with
boundaries in `group_offsets` (`[E+1]` cumulative counts).  The dispatcher
guarantees every expert gets at most `cap` rows, and `cap` is known on the
host (DeepSpeed-style `group_gemm` / `moe_ep` stacks run this way).  Each
expert `g` has its own weights `W[g]`.  One kernel launch must handle all
experts, with no host synchronization mid-call.

## The formulation

The naive shape — a group loop over `hl.grid(E)` with tile loops nested
inside — **collapses**: a tile loop nested under `hl.grid` lowers to an
in-kernel sequential loop, so the launch grid has only `E` programs and all
tile work runs serially inside each program (pytorch/helion#2148).

Because `cap` is host-known, we can pretend every expert received exactly
`cap` rows.  The row space becomes dense (`E * cap` rows) and one ordinary
2-D tile space covers all experts:

```python
for tile_m, tile_n in hl.tile([E * cap, N], block_size=[block_m, None]):
    g = tile_m.begin // cap                # exact scalar group id (block_m | cap)
    start, end = group_offsets[g], group_offsets[g + 1]
    rows = start + tile_m.index - g * cap  # padded row -> packed row
    m_ok = rows < end                      # mask the padded tail
    ...masked loads, one k-reduction, masked store...
```

`dx` is the same kernel with the transposed weight layout; `dW` mirrors the
trick over a flat `[E * N, K]` output space with the reduction bound by each
group's *real* token count, so padded rows never enter the weight gradient.

Measured on MI350X (gfx950), E=16, K=2048, N=768, bf16, skewed counts
(0.2-1.8x the mean of 48), `cap=128`, CUDA-graph replay timing (CPU dispatch
excluded), best numerically-verified pinned config per formulation:

| kernel | nested-under-grid | flat padded | ratio |
|---|---|---|---|
| fwd | 325 us | 34 us | 9.5x |
| dx  | 376 us | 19 us | 20.3x |
| dW  | 351 us | 28 us | 12.6x |
| fwd+dx+dW | 1051 us | 81 us | 13.0x |

(The nested formulation additionally miscompiled at `num_stages=2` on this
device: every pipelined config produced wrong results.  All nested numbers
above use `num_stages=1`.)

## Correctness preconditions

The padded formulation is fast *and quietly conditional*.  It is correct only
if:

1. **Every group's count is `<= cap`.**  Otherwise the overflow rows are
   silently dropped: their `out` entries keep whatever `torch.empty` left in
   memory, with no error (the `dW` kernel reduces real counts and is
   unaffected).  The example's `validate_capacity()` host guard reads
   the offsets (one device->host sync) and raises instead.  It is on by
   default; skip it with `check_capacity=False` only where the dispatcher
   has already enforced the bound.  A kernel-side assert is the better long
   term fix and does not exist on the Triton backend today; the
   `hl.device_assert` proposal (pytorch/helion#4532) was closed without
   implementation, so a device-visible capacity violation remains an open
   gap.
2. **The M block size divides `cap`** (and for `dW`, the block over the
   weight's row dimension must divide `W.size(1)` — `N` for `[E, N, K]`
   weights, `K` for `[E, K, N]`).  Otherwise `tile.begin // cap` is not
   constant within a
   tile and outputs are garbage — a correctness dependency on which config
   autotuning picks.  The example pins those block sizes on the host, so no
   autotuned configuration can violate them.
3. **`group_offsets` is consistent** (`[0] == 0`, nondecreasing, and
   `[E] == total_M`).  Checked by the same host guard.

Verified-safe edge cases (see `test/test_grouped_gemm_capacity.py`): empty
experts, `E == 1`, all experts empty, counts that are not multiples of 8,
`cap == max_count` exactly, and an over-capacity batch raising.

## Tuning notes

- **Keep `cap` close to the mean.**  Padded rows consume real MMA work: at
  `cap=128` with a mean of 48 rows per expert, roughly 60% of the fwd's
  tensor-core work goes to padding.  Hand-written per-group tiling
  (e.g. DeepSpeed's Triton `group_gemm` op) avoids that waste and measures
  ~1.9x faster than the flat padded fwd in pure GPU time at this shape.
  The padded recipe wins on simplicity (one canonical matmul shape, no tile
  tables); Helion's per-forward CPU submit is also cheaper (37 us vs 59 us
  on this setup), but end-to-end eager fwd+bwd at these small kernel sizes
  is currently dominated by launch dispatch and remains slower than the
  hand-written op — see the timing-basis note below.
- **Pinned configs are load-bearing for perf claims.**  The numbers above
  come from a correctness-gated sweep (`block_m in {64,128}`,
  `block_n in {128,256}`, `num_stages in {2,3}`, `num_warps=8`); Helion's
  quick autotuner can land 1.4-1.9x off the best verified config for these
  kernels, so pin configs in production.
- **State the timing basis.**  Eager wall time and CUDA-graph replay
  ordering can disagree; per-kernel GPU time above excludes CPU dispatch,
  and Helion's eager end-to-end cost at these small per-kernel sizes is
  dominated by launch dispatch, not kernel time.
- If the padding waste dominates, the alternatives are the jagged examples
  in `examples/grouped_gemm.py` (exact per-group tiling via data-dependent
  tile spaces, a persistent variant included) or the OGS formulation in
  `examples/moe_matmul_ogs.py`.
- A **persistent** formulation of the padded space (one program per SM
  looping over tiles instead of one program per tile) was measured here and
  is 2.8-3.6x *slower* than the flat one-tile-per-program shape at these
  sizes: it forfeits the tile-size autotuning (scalar tile-index math pins
  smaller blocks), and because it is a loop nested under the root grid it
  also inherits the `num_stages >= 2` miscompile above, forcing an
  unpipelined inner loop.  Persistence pays when per-program launch
  overhead dominates; at 81 us of real work per fwd+dx+dW on 304 CUs, it
  does not.
