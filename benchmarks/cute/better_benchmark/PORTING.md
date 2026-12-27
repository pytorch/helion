# Porting a better-benchmark repro to Helion

A port is `kernels/<repro_id>.py`: the Helion kernel(s) equivalent to the
Triton kernel(s) TorchInductor generates for the repro, plus a
`forward(inputs)` that takes the repro's `make_inputs()` list and returns what
`Repro.forward` returns. The comparison is only meaningful if the port does
the same work as Inductor's kernels, so follow these rules. Each port is
self-contained: it repeats the kernels it shares with other ports (the online
softmax statistics, the BatchNorm Welford partials), so that a port reads
alone and a change to one port leaves the others' generated code, and the
autotune records pinned to it, alone. A port's own records hold through
edits that change none of its generated statements: a pin compares the
generated code without the lines that quote the port's source (README, What
a pin compares), so a reworded comment or a line added above a kernel
leaves them standing, and any edit that changes the generated code needs a
new autotune. That holds for the records with the digest of the code
without those lines (`code_nosrc_sha256`). A record made before autotune
records held it is compared by the whole text, and goes stale with such an
edit as well until its point is autotuned again.

## Steps

1. Read the repro: `$BB/repros/canonical/<repro_id>/repro.py` (the FX graph
   and the input order), `shapes.json` (the shape points; `["S", [...]]`
   entries are shape-parameter lists passed to `forward`) and `meta.json`.
2. Dump Inductor's code at the shape point you port:
   `python benchmarks/cute/better_benchmark/inductor_code.py <repro_id> --shape <hash> --output /tmp/<repro_id>.py`.
   The header lists the kernel launches; the `call()` function shows the
   buffers each kernel reads and writes.
3. Write the port (template below).
4. Check it on both backends, then shake out the CuTe codegen with random
   configs:
   `python benchmarks/cute/better_benchmark/check_port.py <repro_id> --shape <hash>`
   `python benchmarks/cute/better_benchmark/check_port.py <repro_id> --shape <hash> --backends cute --random-configs 6`
   (`--print-code` shows the generated code.) A port is done when both
   commands print `PASS`: outputs match eager in count, shape, dtype and
   strides, integer outputs exactly, outputs that depend on random numbers
   match Inductor's, and every config passes the anchored gate (a loosened
   variant of better-benchmark's, see `common.AnchoredGate`). An integer or
   boolean output that Inductor's own compiled output does not reproduce
   must equal Inductor's exactly instead, and the check prints it (see
   Outputs below). Every checked call starts from poisoned memory, and a
   port or a config that leaves part of an output unwritten fails
   (`UnwrittenOutput`), whatever values the memory it was given held.
   Random configs the backend declines at compile time are "rejected", which
   is fine; "warn" marks a config the autotuner would skip with a warning (a
   PTXAS failure, an unexpected error inside the CuTe backend): not a
   failure, but possibly a codegen bug to report.

## Rules

- **Same kernels, same traffic.** One `@helion.kernel` per Triton kernel
  Inductor launches, fusing the same ops: read the same input tensors, write
  the same outputs and the same intermediate buffers (a split reduction's
  workspace, for example), and nothing else. Do not merge, split or skip
  kernels, and do not move work to the host. Host code may only allocate
  outputs and take views (`view`, `permute`, `expand`, `as_strided`).
  ATen work that Inductor's generated wrapper does on the host goes into a
  kernel of the port when a kernel can express it: the
  `workspace.sum(dim=0)` after a mix-order reduction
  (`sum_sum_sum_3cac3bbf4e8f`), the `copy_` that fills a complex output
  (`var_mean_d59520e0c4ae`). The one exception is an ATen call that the
  wrapper makes between its kernels and that a Helion kernel cannot express
  on both backends: it stays the same ATen call at the same place in
  `forward()`, and the port's docstring names the call and says why
  (`pointwise_59acdb823e92` sorts 4000 ids with `torch.sort`, as the
  wrapper's `aten.sort.stable` does: Helion's `torch.sort` compares every
  pair of elements, which the Triton backend cannot compile at that length).
  Both implementations then spend the same time in the library, and the
  comparison stays one of the kernels.
  One departure is prescribed: the split statistics of "Counts and
  statistics" pass four workspaces where Inductor passes three, three of
  them in fp64 (28 bytes per block and channel against 12); that traffic is
  part of the port's time. (Their fast-math mode passes Inductor's three.)
  Three ports launch fewer kernels than Inductor, by the user's decision of
  2026-12-26 for them, each in the structure of its repro's oracle:
  `var_mean_0b4143d6fc46` and `pointwise_ba25986618ef` (one kernel for
  four) and `pointwise_dfa214dc993f` (one for two). At each the oracle is
  the fastest baseline, and Inductor's kernel list keeps a port behind it:
  - `var_mean_0b4143d6fc46` (a residual add and a LayerNorm over the outer
    dim of the sum's memory) by its launches. The oracle is one row
    kernel, 4.5 us on a GB300. Four launches of a kernel that does no work
    take 4.8 us there as a port's kernels are launched (programmatic
    dependents; 4.3 to 5.1 us over the timers and launch forms measured),
    so four kernels are at 0.94 of the oracle before they have read an
    element, and the port stood at 0.55. As one kernel (the add, its bf16
    store, the statistics of the stored row and the normalize, for a tile
    of tokens) it takes 4.4 us and is level with the oracle: 1.01 to 1.04
    in four runs of three and of nine bench processes on two cards, whose
    24 processes read 0.95 to 1.07.
  - the two pointwise ports by traffic that the oracle never moves: a
    shuffled temporary and a concatenation, stored and read back. With
    their kernels at that traffic's rate the ports stood at 0.60 and 0.93
    of their oracles on a GB300. Each now stores what the graph returns
    from the kernel that computes it, and they read 1.82 and 1.19.

  The statements are Inductor's, on values that are no longer stored
  between kernels; each docstring names Inductor's kernels and what the
  port leaves out. One thing goes beyond a merge: `var_mean_0b4143d6fc46`
  holds each row whole, and takes its statistics as a kernel that does
  ("Counts and statistics": in fp32, where its split kernels took fp64
  moments).
  Do not merge another port's kernels to move a number.
  `sum_sum_sum_3ff81c8b8d35`, which the decision names too, keeps
  Inductor's kernels: no form of it between them and its oracle's one
  producer reached the oracle, and the CuTe backend has no lowering for
  that producer, a tile that takes its row sums, stores along the dim
  they reduce and accumulates column partials over its rows.
- **Same math.** Load in the input dtype, compute in fp32 like Inductor
  (`.to(torch.float32)` at loads, cast to the output dtype at stores), keep
  the graph's op order and constants, and use the functions the graph names
  (`torch.exp`, `torch.rsqrt`, true division), not approximations of them;
  do not set `fast_math` in a decorator. The setting is the user's
  (`HELION_FAST_MATH`), off in every measurement of a port's default mode,
  and what a port returns with it off may not depend on it. Its own mode
  has its own name in the harness (`cute_fast_math`: README, Fast-math
  mode), and a port says what its kernels do under it only where that is
  another algorithm than Helion's own approximate lowerings, as the five
  BatchNorm-statistics ports do (next rule, "The fast-math mode"). Integer
  index math (iota, fmod, floor-divide)
  uses the same formulas as the graph. The split statistics of the next
  rule, and one port's split sums and the online softmax's running sum
  with its rescale factor in the rule after it, are the exceptions: they
  are taken in fp64 (the factor of two ports as that rule says).
  Keep the fusion of the captured shape point at every shape: which values
  stay in fp32 between the graph's bf16 casts and which pass through a bf16
  store that more math reads back. Where Inductor compiles another shape
  with another fusion, its result follows another rounding there and the
  port's differs from it by that rounding, which is not an approximation
  (`var_mean_mean_e790938418f4`'s pooled mean at 128x32x112x112, where
  Inductor averages the stored bf16 activations in kernels of their own).
  That fusion ends where it gives one graph value two values and the
  kernel that reads them amplifies their difference. Where Inductor's
  kernel stores a value through a narrowing cast and goes on computing
  with the unrounded copy, the two copies differ by up to half a unit of
  the narrow dtype. A reader that joins what it reads back with results
  of the unrounded copy by a subtraction or a sum carries that rounding
  into its result as it is, and the port keeps Inductor's statements
  (`amax_sum_sum_04ddf882ff17` subtracts the row maximum and the log-sum
  of the fp32 logits from the bf16 logits it stored: its
  log-probabilities are off by up to half a bf16 unit at the magnitude of
  the row's largest logits before their bf16 store, which can add one
  step at the output's magnitude; step 4's gate bounds that by Inductor's
  own error).
  A reader that takes `exp` of the join multiplies its result by `exp` of
  the difference, which has no bound: Inductor's kernels for
  `max_amax_sum_66e6dc6d2131` and `max_amax_sum_bbcd2529e855` subtract
  the fp32 row maximum in the statistics and the stored bf16 one in the
  softmax, which scales each row by `exp` of their difference (1.016 on
  the harness's inputs of the first, 2976 at logits of 4e3, an overflow
  from 32768). There the graph value has one value in the port, the
  stored one, on both sides (`v.to(buf.dtype).to(torch.float32)`), and
  the port's docstring says so.
  The order in which a reduction adds its terms is not an algorithm
  difference under this rule, at any length and for any inputs, also where
  one order's rounding error is larger than that of Inductor's order: the
  search picks the order with the config (a looped sum's element block,
  the threads along it), and the repository's numerics rule exempts it
  (`AGENTS.md`, Compatibility guardrails: "Changes that are neutral for
  accuracy are fine, such as another order of the adds in a reduction").
  What bounds an order is step 4: every config the search can pick passes
  the anchored gate on the graph's outputs.
  Where a port's algorithm differs from the one in Inductor's kernel in
  any other way, its results must not be less accurate on average than
  Inductor's, on the inputs a model would feed it and not only on the
  repro's centered `randn` inputs: random differences are fine (FMA
  contraction, for one); a bias or a systematically larger error is not.
  The port's docstring says what differs and why it is not less accurate;
  the next rule says how to check it. This is the repository's numerics
  rule with Inductor's kernel in the place of eager PyTorch, since that is
  what a port is compared with: no approximation algorithm that is less
  accurate.
- **Counts and statistics.** fp32 `/` is not an IEEE division, on either
  backend or in Inductor's Triton: it multiplies by the divisor's correctly
  rounded reciprocal (`div.full`), so a quotient by a count that is not a
  power of two carries the reciprocal's relative error, up to 2**-24 and the
  same for every dividend (-0.34 * 2**-24 for 392 or 6272). A Python number
  or `hl.constexpr` divisor is the same multiply written out (with static
  shapes, `torch.sum(x, -1) / hidden` at `hidden = 192` computes
  `sum * 0.005208333333333333`). Where Inductor's kernel divides a sum by a
  count (a persistent reduction's statistics), write the same division:
  `torch.mean` for a mean, `/` by the count for a
  variance, a literal divisor for a literal in the graph (`div(x, 512)`);
  keep other run-time counts runtime arguments. `torch.mean` (and the mean
  and the variance of `torch.var`, `torch.std` and `torch.var_mean`) is
  correctly rounded without `fast_math` (`div.rn`), except in the staged
  epilogue of a fused GEMM, which divides with `/` where it guards its
  columns (a width the column block does not divide, in most layouts) and
  multiplies by the count's reciprocal where it does not (the same
  `KNOWN_GAPS.md` entry as below). A quotient the kernel
  writes with `/` is not, a mean spelled `torch.sum(x, -1) / n` included:
  ptxas contracts the product inside `div.full` into a subtract that
  reads it, so `x - sum / 768` of a row of one value is `-x * 2**-25` and
  not 0, and a LayerNorm of such a row is off by 0.03 `x` times its weight
  where eager returns the bias (the audit's constant-row inputs, which the
  LayerNorm ports failed while `torch.mean` was a `/`). Stored or
  multiplied before the subtract, the quotient is within 2 ulp, and such a
  row is not centred at 1000 columns (`KNOWN_GAPS.md`,
  `fp32-quotient-within-2-ulp-or-contracted`). Centre on a `torch.mean`,
  taken in the kernel that centres, never on a quotient the kernel writes
  with `/`. Inductor's kernel multiplies by the reciprocal there, so the
  two sides differ by that rounding.
  Where Inductor's kernel runs Welford (`welford_reduce`,
  `welford_combine`: every looped or split `var_mean`), its mean is never
  the quotient of a sum: the recurrences divide only differences, and a mean
  that is not small against the spread stays within about half an ulp for
  any count (on centered data, where it is small, Inductor's batch mean
  measured 2 to 11 ulp).
  Reductions over full slices do not express the recurrence, and the fp32
  statistics they do express (a block's mean, the sum of squared deviations
  from it, an n-way combine of the partials) are less accurate than it in
  ways that the repro's centered inputs hide:
  - the mean is a sum times a rounded reciprocal at every level, a bias
    that every block shares once a channel's mean is a few standard errors
    from zero (1.4 to 3.2 times Inductor's error on ReLU outputs at the
    study's four such points);
  - the squared deviations of bf16 values are exact numbers with biased low
    bits (a square is 0, 1 or 4 modulo 8), so an fp32 accumulator rounds
    them one way, the more the longer the chain a config gives it (rstd 9
    times Inductor's error, 5 ulp, at one tuned config with one accumulator
    per block, where the default config's 32 show nothing);
  - a block's statistics folded chunk by chunk in fp32, where a loop cuts
    the block, depend on the chunk size (rstd up to 56 times Inductor's
    error at chunks of 16).

  So take such statistics in fp64, in one pass, as moments about a pivot:
  with `pivot` the block's first row and `shifted = x.to(torch.float64) -
  pivot`, the block's sum is `pivot * n + torch.sum(shifted)` and its m2 is
  `torch.sum(shifted * shifted) - torch.sum(shifted) ** 2 / n`. For bf16
  values the deviations and their squares are exact in fp64 (up to an
  exponent spread of 17 bits) and their sums are while they fit 53 bits;
  beyond that, and for fp32 values, they round at 2**-53, far below an fp32
  ulp. A loop adds its chunks' sums without a fold or a division, both sums
  share one loop over the rows, and the pivot, one of the block's values,
  keeps the cancellation in m2 harmless for any offset.
  Pass the partials on in fp64 workspaces (the sum, the mean and m2; the
  count fits fp32): partials rounded to fp32 add their roundings to the
  result, several ulps of the mean and of rstd where blocks have few rows
  or the data is centered, at shape points whose Inductor kernel does not
  split. Combine them in fp64: add the block sums and divide once for the
  mean (exact sums give the mean of the data, zero included, rounded once),
  and take the second moment about the first block's mean from the stored
  block means' deviations (the n-way formula about a pivot; an fp64
  division per block is what the stored means save). Take the last level's
  variance and `rstd = torch.rsqrt(var + eps)` in fp64 and round each
  result once (in fp32, `torch.rsqrt` is the GPU's approximate reciprocal
  square root on both backends and in Inductor's kernel, off by more than
  half an ulp in one direction over ranges of its argument, which an exact
  variance no longer offsets; in fp64 it measured within an fp64 ulp on
  both backends). Store a NaN sum for a block that holds an infinity or a
  NaN, so that its channel's statistics are NaN as the recurrence returns
  them, and give a block without elements a zero weight and a guarded
  quotient (`kernels/var_mean_mean_5a1b8c788e4b.py`; with masked loads
  `kernels/var_mean_mean_e790938418f4.py`; with index math
  `kernels/var_mean_var_mean_5cc92f5d49c1.py`;
  `test/test_better_benchmark_statistics.py` holds each kernel to the
  statistics of what it read and each port's `forward()` to the statistics
  of the activation, rounded once).
  The fp64 statistics end at what Inductor's statistics kernels store. Where
  they store the mean and m2 and leave the variance to the kernel that
  normalizes (a split InstanceNorm: `kernels/var_mean_02476d05a5a4.py`,
  `kernels/var_mean_129ad79a9b02.py`), the port's combine stores the fp64
  mean and m2 rounded once to those fp32 buffers, and the normalizing kernel
  is ported like any other of Inductor's kernels: it divides the stored m2
  by the count and takes `torch.rsqrt` in fp32, the same statements on the
  same fp32 inputs as Inductor's, so both sides round alike (the first rule
  of this item). Its rstd feeds bf16 outputs only.
  Two things go with fp64 statements. A Python scalar of the graph is an
  fp32 constant in the graph's fp32 ops (`add(var, 1e-05)` adds fp32's
  1e-05, in eager on CUDA and in Inductor's kernel alike), and in an fp64
  statement the literal is another number, up to half an fp32 ulp away
  (0.4 for 0.9): hand the kernel the fp32 value
  (`torch.tensor(0.9, dtype=torch.float32).item()`, as an `hl.constexpr`
  argument), or eps biases rstd where the variance is small and a momentum
  weight biases the running statistic. And take the momentum updates of the
  running statistics in fp64 as well, rounded once: the variance's from the
  fp64 variance, the mean's from the mean as the kernel stores it (the
  tensor the graph's update reads, and an output the update can be checked
  against). In fp32, `stat * 0.1 + running * 0.9` rounds two or three
  times, depending on which product a compiler contracts into the sum
  (Inductor's kernel contracts the running statistic's; 1.3 times its error
  where the other one is contracted or none).
  Check by measuring the mean ULP error and the bias of every output
  against an exact float64 evaluation of the graph, next to Inductor's, on
  inputs that are not centered as well as on the repro's (ReLU outputs,
  per-channel offsets of 0.01 to 100 standard deviations, a constant
  offset, offsets that differ between images, an infinity), at the tuned
  and at the default config, and at the repro's other shape points, where
  Inductor's kernels differ. What fp32 sums of squares lose shows on a
  coarse grid (`3 + 0.1 * randn`) and on sparse ReLU outputs
  (`relu(randn - 2)`) at a config with one accumulator per block; what
  fp32 partials lose shows on few-valued channels (a constant with one
  element a bf16 step off) at a shape point with few rows per block.
  Two ports are open exceptions to this rule.
  `kernels/var_mean_b19e82f2a47b.py` and `kernels/var_mean_3a2d56cdea00.py`
  (a LayerNorm over the hidden dim) are looped reductions at their ported
  shape point, where Inductor runs Welford, and they still take two-pass
  fp32 statistics over a full slice; their docstrings give the measured
  effect: Inductor's mean error at CuTe's default and campaign configs and
  on Triton, 1.1 to 1.3 times it on near-constant rows at 3 of 6 random
  CuTe configs. Converting them to the fp64 moments above is open.

  Two ports take their statistics in fp32 by the user's decision of
  2026-12-26, which is for these two alone. On a GB300 the fp64 moments
  kept each behind a baseline that takes fp32 statistics, and the decision
  lets each compute its statistics the way the baseline it is timed
  against does. What it holds them to is fp32 statistics of that kind,
  inside the gate on the repro's inputs with the readings their docstrings
  give beside the baselines', and the general case (README, Excluded
  baselines): not Inductor's kernel at every config, which the rule above
  asks of every other port.
  - `kernels/var_mean_0b4143d6fc46.py`, a LayerNorm whose bar is the
    repro's oracle, is split in Inductor's kernels and one kernel in the
    port ("Same kernels, same traffic"; with the fp64 moments kept in
    that kernel a cold search read 10.2 us, 0.44 of the oracle). It holds
    each row whole and takes a persistent reduction's statistics, the
    first rule of this item: the row's mean and the sum of its squared
    deviations, two reductions, as Inductor's persistent LayerNorm
    kernels and the oracle take them. Its mean is the quotient of a
    `torch.mean`, the sum over the count correctly rounded, with both
    scaled by a power of two (2**-9 at 384 channels: the sum of
    `x * 2**-9` over 0.75, stated with `torch.addcdiv`, whose quotient is
    the correctly rounded one). The scaling is exact for bf16 values and
    leaves the quotient what it is; without it the fp32 sum of a finite
    row of values above 8.9e35 overflows and the row is NaN where eager's
    `var_mean` and Inductor's recurrence return finite values (the
    oracle's sum overflows).
  - `kernels/var_mean_bc6c8d6fc71e.py`, a LayerNorm behind a dropout whose
    bar is the repro's oracle (0.93 of it with the fp64 moments, after the
    hillclimb that made the exact sums as cheap as it could), takes the
    two reductions of the graph's `var_mean` in fp32
    on the row its kernel holds (`torch.mean` of the sum, the mean
    of the squared deviations from it, `torch.rsqrt` in fp32) and
    normalizes that row, as the oracle and Inductor's persistent kernels
    do (`welford_reduce_fallback`). Between the two it takes the mean of
    the deviations from the first mean, adds it to that mean and takes it
    from the deviations it squares: the fp32 sum of 2560 equal values is
    no fp32 number in general, and without the correction a row of one
    value is not centered, which eager's and Inductor's recurrences do
    exactly. That is a trade, and the port's own: the correction is an
    fp32 sum of its own, of deviations that are each rounded once, at up
    to half an ulp of the deviation, and on the repro's centered rows the
    mean is 1.0e-8 from the exact one on average where Inductor's compiles
    and the plain two reductions are 2.1e-9 to 2.8e-9 (the gate reads
    3.5e-8 for their 1.5e-8 to 2.1e-8).
    Where the first mean as computed is below a quarter of an ulp of
    every element of a row, the deviations are the elements themselves
    and the correction adds that mean a second time. The first sum is a
    plain fp32 sum, as the oracle's and the persistent kernel's: a finite
    row whose sum overflows (2560 values above 1.3e35) is NaN, where
    eager's and Inductor's recurrences and the fp64 moments keep its
    mean. It is an
    exception to "Same kernels, same traffic" too: Inductor's kernel at
    the ported point is looped, folds a Welford recurrence and normalizes
    the stored sum it reads back, and the port reads nothing back. On the
    CuTe backend a row that holds an `hl.rand` draw takes neither an
    `hl.reduce` combine function nor two reductions with a read-back
    behind them.

  Neither is fp32 moments about a pivot in one pass (`sum_sq -
  sum * sum / n`): in fp32 that cancels by the square of the pivot's
  distance from the mean in standard deviations, which one outlying first
  element makes large, and it would put a port outside the gate on inputs
  that eager and Inductor's kernels pass. Their docstrings give the gate's
  readings, and `test/test_better_benchmark_statistics.py` holds each to
  what its form gives
  (`test_the_fused_layernorm_normalizes_the_sum_it_stored`,
  `FP32_LAYERNORM`).

  **The fast-math mode.** Five ports state a second form of their split
  statistics, for Helion's `fast_math` setting: `var_mean_42fad1ece813`,
  `var_mean_var_mean_mean_0efb69a14422`, `var_mean_mean_5a1b8c788e4b`,
  `var_mean_mean_e790938418f4` and `var_mean_var_mean_5cc92f5d49c1`. On a
  GB300, whose fp64 unit runs at about a seventieth of its fp32 rate, the
  fp64 moments above are where these ports' time goes, and the user's
  decision of 2026-12-09 allows Inductor's recurrence as their first
  statistics level on one condition: where it is less accurate than the
  fp64 moments it goes behind `fast_math`, and what the ports return by
  default stays what it was. It is less accurate (below). So:

  - With the setting off, the default, a port is everything above, and
    every result is bit for bit what it was before the second form
    existed (compared at the 58 shape points at which these ports run, on
    both backends, at the default and the tuned configs).
  - With it on, the first level folds each block with the recurrence of
    Inductor's `welford_combine` in fp32 (as the ports spell it: without
    the helper's zero delta for equal means, and with the weights
    multiplied into the difference of the means before it is squared),
    `hl.reduce` with that combine function over the block's dim (inside
    the loop over the tile's dim where a port loops over a block's rows, a
    masked row with weight 0), and writes Inductor's three fp32
    workspaces: mean, m2, weight. The levels above
    read those partials and are otherwise the default mode's: the n-way
    combine about the first block's mean, the variance, `rsqrt(var + eps)`
    and the momentum updates in fp64, each result rounded once, and a
    channel with an infinity or a NaN still gets NaN statistics. Helion's
    own approximate lowerings come with the setting, in every kernel:
    `div.approx` for fp32 `/` (the recurrence's `weight_2 / new_weight`,
    a pooled mean's quotient, SiLU's division), an approximate `exp`,
    CuTe's fast `rsqrt` on the fp64 variance, no select on the padding of
    a masked sum; on Triton `fast_dividef` and a `maximum` without NaN
    propagation.

  A port states the two forms as two definitions of the same kernels
  under a test of the setting as its decorators take it (`FAST_MATH =
  helion.Settings().fast_math`, then `if not FAST_MATH:` around the
  statistics kernels of the default mode and `else:` around the Welford
  form's), with the same kernel names and launches in both and `forward`
  passing on whatever partials a form stores. A module then holds one
  mode's kernels, every one of them called and pinned, and the harness
  names the mode with the backend (`cute_fast_math`; README, Fast-math
  mode). The two modes are tuned, pinned, timed and recorded apart: a
  number of one is never a number of the other, and a port's ratio is its
  default mode's unless it says `fast_math`.

  Measured on a GB300, as this rule's check prescribes: per-channel errors
  of every statistic against an exact float64 evaluation of the graph, at
  each of the 58 shape points at which these ports run, on the nine input
  families of the check and the repro's own inputs, with Inductor's kernel
  on the same draws. Cells are the mean |error| in fp32 ulps (bias) over
  the seven families that are not centered; the batch mean is shown on the
  centered ones, where it is small against the spread. The default mode is
  the same at every config and on both backends: correctly rounded. The
  mode's cells were measured with the difference of the means squared
  before the weights were multiplied in; with the weights first the same
  three products round in another order, and on the repro's inputs at the
  five selected points the gate reads the mode's largest errors as it did
  (both backends at their default configs and CuTe at the tuned ones; one
  output of `var_mean_var_mean_mean_0efb69a14422` at CuTe's default config
  reads 2.4e-7 for 1.8e-7). At the selected shape points (the tuned config
  is the pick of a cold full autotune of each mode):

  | port (rows a block at its selected point) | statistic | default mode | fast-math, default config | fast-math, tuned config | fast-math, two random configs | fast-math on Triton | Inductor's kernel |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | `var_mean_42fad1ece813` (128) | rstd | 0.239 (-0.01) | 0.244 (-0.05) | 0.284 (-0.09) | 0.308 (-0.05) | 0.242 (-0.04) | 0.457 (-0.23) |
  | | running variance | 0.25 (+0.00) | 0.251 (+0.01) | 0.253 (+0.01) | 0.259 (+0.01) | 0.251 (+0.01) | 0.281 (+0.01) |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.25 (0%) | 0.375 (33%) | 1.45 (76%) | 0.898 (59%) | 0.25 (10%) | 0.75 (59%) |
  | `var_mean_var_mean_mean_0efb69a14422` (128) | rstd | 0.24 (+0.02) | 0.246 (-0.03) | 0.349 (-0.05) | 0.36 (-0.09) | 0.244 (-0.02) | 0.501 (+0.03) |
  | | running variance | 0.251 (+0.00) | 0.251 (+0.01) | 0.258 (+0.01) | 0.259 (+0.01) | 0.251 (+0.01) | 0.287 (-0.04) |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.245 (0%) | 0.367 (38%) | 1.85 (84%) | 1.29 (74%) | 0.265 (10%) | 1.47 (80%) |
  | `var_mean_mean_5a1b8c788e4b` (392) | rstd | 0.263 (-0.02) | 0.272 (-0.10) | 0.275 (-0.09) | 0.275 (-0.09) | 0.265 (-0.04) | 0.536 (-0.03) |
  | | running variance | 0.251 (-0.00) | 0.251 (+0.01) | 0.251 (+0.01) | 0.251 (+0.01) | 0.251 (+0.00) | 0.286 (-0.03) |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.249 (0%) | 1.31 (77%) | 1.76 (82%) | 1.86 (83%) | 1.17 (74%) | 2.27 (86%) |
  | `var_mean_mean_e790938418f4` (680, looped) | rstd | 0.248 (+0.04) | 0.251 (+0.00) | 0.258 (-0.03) | 0.258 (-0.03) | 0.256 (+0.03) | 0.439 (-0.13) |
  | | running variance | 0.25 (+0.00) | 0.25 (+0.01) | 0.25 (+0.01) | 0.25 (+0.01) | 0.251 (+0.00) | 0.283 (-0.01) |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.25 (0%) | 0.722 (62%) | 0.646 (59%) | 0.646 (59%) | 1.48 (79%) | 2.79 (88%) |
  | `var_mean_var_mean_5cc92f5d49c1` (25088, looped) | rstd | 0.266 (-0.04) | 0.315 (-0.12) | 0.311 (-0.11) | 0.318 (-0.13) | 2.45 (+0.40) | 0.465 (+0.02) |
  | | running variance | 0.249 (+0.00) | 0.255 (+0.02) | 0.255 (+0.02) | 0.257 (+0.01) | 0.722 (-0.20) | 0.281 (-0.03) |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.249 (0%) | 1.34 (77%) | 1.28 (77%) | 1.01 (72%) | 7.79 (96%) | 1.8 (83%) |

  Over every shape point of a port, at the default configs (the last
  column counts the (shape point, family) cells of all ten families):

  | port (shape points) | statistic | default mode | fast-math, default config | fast-math, two random configs | Inductor's kernel | cells in which the fast-math mode's mean error is larger / smaller than Inductor's (z > 3) |
  | --- | --- | --- | --- | --- | --- | --- |
  | 42fad (26) | rstd | 0.246 (+0.01) | 0.275 (-0.01) | 0.505 (+0.15) | 0.455 (-0.15) | 24 / 214 of 260 |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.25 (0%) | 2.1 (80%) | 3.75 (88%) | 2.09 (83%) | 22 / 149 of 260 |
  | 0efb6 (1) | rstd | 0.24 (+0.02) | 0.246 (-0.03) | 0.36 (-0.09) | 0.501 (+0.03) | 0 / 10 of 10 |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.245 (0%) | 0.367 (38%) | 1.29 (74%) | 1.47 (80%) | 0 / 8 of 10 |
  | 5a1b8 (2) | rstd | 0.262 (-0.03) | 0.272 (-0.10) | 0.277 (-0.09) | 0.539 (-0.03) | 0 / 20 of 20 |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.249 (0%) | 1.31 (77%) | 2.14 (84%) | 2.26 (86%) | 0 / 13 of 20 |
  | e7909 (10) | rstd | 0.25 (+0.01) | 0.258 (-0.03) | 0.267 (-0.05) | 0.457 (-0.07) | 0 / 99 of 100 |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.245 (0%) | 0.592 (56%) | 0.633 (58%) | 1.84 (83%) | 0 / 77 of 100 |
  | 5cc92 (19) | rstd | 0.257 (-0.01) | 0.319 (-0.07) | 0.336 (-0.10) | 0.516 (-0.05) | 4 / 186 of 190 |
  | | batch mean, centered inputs: median (share above half an ulp) | 0.255 (0%) | 0.776 (64%) | 0.701 (62%) | 1.21 (73%) | 19 / 115 of 190 |

  - Against the default mode the fast-math mode is never the more
    accurate one. In no channel of any statistic was it closer to the
    exact value (2.06 million channel-samples a statistic on inputs that
    are not centered, at the default configs; the same at the tuned ones),
    and its rstd is further from it in 5 to 9% of the channels at the
    three ports whose blocks are a dim and at
    `var_mean_mean_e790938418f4`, and in a sixth of them at
    `var_mean_var_mean_5cc92f5d49c1`. An fp32 Welford accumulator loses
    accuracy with the elements it folds in sequence, and a config decides
    how many accumulators a block gets where the block is a dim: 32 at
    CuTe's default config, fewer where a search prefers it. Where a port
    loops over the block, CuTe folds the loop as one reduction, a tree
    over each thread's elements whatever the tile's size, with the
    threads' partials joined behind the loop (`docs/backends.md`): the
    block size and the thread count change which elements a thread holds
    and how they are grouped, so the bits can differ between configs, and
    no config folds a block in one sequence (CuTe's default
    config and its searches put the warps of a CTA on a long block, each
    thread loading its lanes of a trip as packets). Triton's
    `tl.reduce` is a tree over a tile's chunk; the chunks of a looped
    block are folded in sequence there, which is why the mode is at its
    least accurate on Triton at the looped ports' long blocks.
  - Against Inductor's kernel it is mixed, by the port and by the length
    of a block, so the rule above (not less accurate than Inductor's
    kernel) does not hold for this mode everywhere, which is one more
    reason it is an opt-in. Where a block is a dim and short (the three
    selected points above), its rstd and running variance are more
    accurate than Inductor's at every config measured, and its batch mean
    on centered inputs is worse at two of the three tuned configs. At
    `var_mean_42fad1ece813`'s four shape points with 100,352 rows a block
    its rstd is 0.68 to 0.75 ulp against 0.43 (bias +0.6), and random
    configs of the form read up to 7 ulp from 6,272 rows a block on. The
    two looped ports are more accurate than Inductor's kernel on CuTe in
    rstd and in the running variance: `var_mean_mean_e790938418f4` at
    every one of its ten shape points, in every statistic and at every
    config measured (rstd 0.25 to 0.28 against 0.43 to 0.48),
    `var_mean_var_mean_5cc92f5d49c1` on average, in each of the seven
    families that are not centered, and at 18 of its 19 shape points
    (rstd 0.28 to 0.40 against 0.40 to 0.79 at the default config). At
    that port's shortest block, 98 rows, the mode is behind Inductor's
    kernel (rstd 0.55 at the default config and 0.46 with one thread on
    the block against 0.41, the batch mean on centered inputs 0.63 against
    0.27; at 196 rows rstd is level, 0.40, and the batch mean behind,
    0.63 against 0.29), and no fold of the partials can be ahead there:
    with each block's statistics taken exactly and rounded once into the
    three fp32 workspaces, the mode still reads 0.42 and 0.41 for rstd.
    That port's batch mean is level with Inductor's kernel's on the
    inputs that are not centered (0.95 against 0.84 ulp at the default
    config, 0.81 to 0.89 at the other layouts) and ahead in six of the
    seven families; in the seventh, an offset an image (the mean drifts
    along a block), it reads 4.6 against 3.4 ulp at the default config
    and 3.4 to 4.2 at the other layouts, on 4 to 128 independent draws a
    shape point (the channels of a draw share its offsets), where the
    exact first level in fp32 workspaces reads 1.7: the fold's tree over
    contiguous stretches of a block costs what the four fp32 partials
    leave. On 4,262 independent draws of that family (38 to 256 a shape
    point) the default config reads 5.3 against Inductor's 6.8 (the mean
    over a draw's channels as one sample: z -1.3, behind in 52% of the
    draws) and the other layouts 5.8 to 6.6: level, with a sign that the
    sample decides. On Triton the looped ports stay
    less accurate than Inductor's kernel at long blocks
    (`var_mean_var_mean_5cc92f5d49c1`: rstd 2.45 ulp at the selected
    point, 45 at its largest).
  - Helion's own `fast_math` lowerings change no statistic: with the
    setting on and off the Welford form returned the same mean, rstd and
    running statistics in every channel at the default configs of all 58
    shape points, on CuTe (2.94 million channel-samples a statistic) and
    on Triton (2.68 million), and the same mean error of the activation
    and the pooled output to four digits. What the mode loses, it loses
    to the recurrence.
  - Beyond precision: a finite element whose squared deviation overflows
    fp32 (1e25 among ordinary values, say) leaves its channel without a
    usable rstd, 0 or NaN, where the default mode's fp64 moments give the
    correctly rounded one. Inductor's kernel fails the same way. A partial
    without elements is no such deviation. The fold meets partials of
    mean 0 and weight 0: a padded lane of the Triton backend where a block
    is a dim, and in the two ports that loop over a block's rows the
    fold's start and every masked row, on both backends. Squared first, as
    Inductor's helper has it, the difference between such a zero and a
    mean of 1e25 is infinite, and times the weight 0 it is NaN. The ports'
    `welford_combine` multiplies the difference by the weights before it
    squares it, so such a partial
    adds 0 beside any finite mean, and a channel of one value has no NaN
    and an m2 of 0 in every block, at 1e25 too (on a GB300; the tests
    assert it on every device they run on). Its mean is the value, and
    its rstd that of a zero variance, where the quotient of a weight by
    itself is 1 (the first partial's mean is `delta * w2_over_w`, the value
    times k / k): on a GB300, at both backends' default configs and at
    every CuTe config measured. The Triton backend's fast-math division
    does not return 1 for every k. In `var_mean_mean_e790938418f4` a block of 41,
    47 or 55 rows folded with a row tile of 64 or 128, and one of 107 rows
    with a tile of 128, had a mean one ulp from the value, at 1e25, 2**40,
    1000 and 0.1 alike (blocks of 13, 40, 61, 83 and 97 rows were exact,
    and so was every block at a tile of 16; on CI's Intel XPU device the
    blocks of the port's test are not exact at the default config, by
    how much was not read). The levels above read such a
    block beside an exact one as a spread between the blocks: for 721 rows
    in blocks of 680 and 41, evaluated in float64 on the kernel's
    partials, rstd is 6.6e-5 for a channel of 2**40 and 3.7e-18 for one
    of 1e25 where a zero variance gives 31.6 (channels of 1000 and 0.1
    keep 31.6: the square of their ulp is far below eps). So on Triton, at
    a config that takes such a block in one tile, the mode leaves a
    channel of one large value without a NaN and without a usable rstd.
  - Time, on a GB300 (a cold full CuTe autotune of each mode, both modes
    timed against the same baselines in the same nine bench processes;
    the fastest of the Inductor compiles and the oracle over the port,
    median of the processes; read while the default listing had three
    Inductor compiles, without `inductor_cdmk`, and before an autotune
    ended with the cache-hint polish): the mode reads 1.337 where the
    default mode reads 1.060 at `var_mean_42fad1ece813`, 1.102 for 0.996 at
    `var_mean_var_mean_mean_0efb69a14422`, 1.082 for 1.070 at
    `var_mean_mean_5a1b8c788e4b`, 1.438 for 1.070 at
    `var_mean_mean_e790938418f4` and 1.568 for 1.043 at
    `var_mean_var_mean_5cc92f5d49c1`. It is the faster form at all five:
    by 21, 10 and 1% of the port's time where a block is a dim of a view,
    by 26 and 33% at the two looped ports. (While CuTe folded a looped
    block one element a trip on one thread, the looped ports read 0.92
    and 0.04 in the mode.) These ratios move with Inductor's pick of a
    process: at `var_mean_var_mean_5cc92f5d49c1` the mode's 52.9 us read
    1.32 to 1.75 in the nine. Those searches folded with the difference
    of the means squared first. With the weights multiplied in first, the
    mode pinned to their picks takes what it took, in three bench
    processes of each form: 9.7 us for 9.8, 27.9 for 28.2, 69.7 for 69.7,
    94.8 for 94.8 and 52.6 for 53.2, in the order above.

  Do not give another port a second form to move a number: this one is the
  user's decision for these five, and the rule above (a port is not less
  accurate than Inductor's kernel) is what a port's default mode is held
  to everywhere but in the two ports of the decision of 2026-12-26. Every
  other port that takes split statistics, those ported since among them,
  has the one form above; under a fast-math backend name it is the same
  statements with Helion's own approximate lowerings.
- **Long split sums.** The order of a sum's adds is the search's ("Same
  math"), and step 4's gate bounds it: where an fp32 sum fails the gate at
  a config the search can pick, the port accumulates it in fp64 and rounds
  once. One port's split kernels do, and every port that folds an online
  softmax. `kernels/sum_sum_sum_ca662cf33758.py`'s split
  kernels sum blocks of 55797 elements in Inductor's accumulator structure
  (accumulators with a dim on an `hl.register_block_size`, a lane's term
  added to its accumulator in every step, one `torch.sum` after the loop).
  With fp32 accumulators that structure fails the gate at every config
  that gives a block one accumulator: an element block of one on either
  backend and, on the CuTe backend, which holds such an accumulator as one
  scalar per thread, one thread along the element block, as at its default
  config at the ported shape point (the weight gradient of the repro's own
  inputs is 4.04 to 4.07 off where the gate allows 3.43). So the
  accumulators are fp64: the terms stay Inductor's fp32 terms, widened as
  they are added, and a block's sum is rounded once, where it is stored.
  The fp64 adds round at 2**-53 of the partial sums, far below an fp32
  ulp, so every config stores each block's sum within an fp64 rounding of
  its correctly rounded fp32 value. The fp64 additions are work that
  Inductor's kernels do not do and part of the port's time.
  The online softmax's running sum is such a sum
  (`new_sum = run_sum * run_scale + block_sum * block_scale`, Inductor's
  `online_softmax_combine`, one fold per `hl.tile` block of the row): in
  fp32 it rounds once per block and rounds away every block below half an
  ulp of it, so its error grows with the number of blocks, which the
  config sets. Inductor's kernel folds a row in 31 to 64 blocks; a port at
  its default block of 32 folds a 262144-column row 8192 times, and was 7
  times outside the gate on rows of equal blocks and returned a log-sum of
  0 for a row whose peak comes first (the audit's `two_level_columns`,
  `g_tiny_1e-4`, `logits_peak_first_column`). So the running sum is fp64
  in every port that folds
  (`hl.zeros([tile_r], dtype=torch.float64)`, rounded with
  `.to(torch.float32)` where the log, the division or the store reads
  it). So is the factor that rescales it when the row maximum rises
  (`exp(-|run_max - block_max|)`, the difference and its `exp` taken in
  fp64): an fp32 factor just below 1 is off by up to 2**-25 and
  multiplies the sum once per rise, up to once a block, and a row whose
  maximum rises by 2**-25 in each of its last 512 blocks of 32 was 1.5
  times the gate's floor of 1e-5 from eager with it (`exp(-2**-25)`
  rounds to 1 in fp32).
  Two ports take the factor another way, by the user's decision of
  2026-12-26 for these two: `amax_sum_sum_04ddf882ff17` and
  `amax_sum_sum_1d3ecc85e538`.
  At the configs a hillclimb had tuned for them with an fp32 factor their
  kernels fold a row of 30522 columns 120 times in each of 32 threads,
  and on a GB300 the fp64 `exp` was 3.7 and 4.5 ms of the ports' 5.1 and
  5.3 there; searched with the fp64 `exp` the ports took 2652 and 896
  us, and take 1436 and 676 as they are. They hold the fp64 running sum
  at the row maximum rounded up to an integer, as the sum of
  `exp(x - ceil(max))`. The factor is then the fp32
  `exp(ceil(old_max) - ceil(new_max))`, of
  a difference of two integers, which fp32 holds exactly below 2**24
  (the `exp` of a larger one is 0 as it is): 1 while the integer stays,
  and at most `exp(-1)` when it moves, where the fp32 `exp` (libdevice's,
  within 2 ulp) is that close to its own value and not to 1. A sum takes
  such a factor once per move, and a move divides everything before it
  by at least e, so the factors of a row add up to at most about
  2 ln(columns) fp32 ulps, however many blocks it is folded in. One fp64
  division per row, behind the loop, by the fp32 `exp(max - ceil(max))`
  gives the sum of `exp(x - max)` that the log or the store reads: that
  `exp` is the sum's largest term, so the quotient is at least 1, and 1
  for a row of one term, as a sum that holds `exp(0)` is. Measured at
  30522 columns on rows that rise by 2**-25, a half or 1 per block,
  among others: in reference mode on the CPU at blocks of 1 to 4096
  within 2 fp32 ulps of the exact sum, where the fp64 factor is within
  1.3 (but for a row whose peak comes first, where both are 3 to 5 off
  at blocks of 256 and more, by the block's own fp32 sum); compiled on a
  GB300 at blocks of 32, on both backends, within 1.5 on such rows and
  3.2 on a row whose maximum moves through twelve integers behind 30000
  equal columns, where the fp64 factor is within 0.8 on the same rows.
  The other ports that fold keep the fp64 factor.
  The block's maximum, the `exp` of its elements and its sum stay fp32:
  their rounding is of one block's terms and does not grow with the
  number of blocks. The cost is an fp64 multiply-add per block and row,
  and in the other ports an fp64 `exp`. A port that returns the sum or
  its log returns NaN for a row that is all `-inf`, as eager's
  `exp(x - amax)` is there: the fold's guard for a block that is all
  `-inf` counts its elements, which a later finite block scales to 0 and
  a row without one would return.
- **Let the autotuner tile.** `@helion.kernel(static_shapes=True)` with no
  config. Tile parallel dimensions with `hl.tile`, and express reductions as
  torch reductions over full slices (`x[tile_m, :].sum(-1)`, `torch.amax`,
  `torch.mean`) so the autotuner chooses persistent vs looped reductions.
  Only add an explicit inner `hl.tile` loop when the algorithm needs one
  (e.g. an online softmax over a reduction dim that Inductor also loops).
  A kernel may tile a view with contiguous dims merged where Inductor's
  flat index runs across them (`[N, C, H * W]` of an `[N, C, H, W]`
  buffer, as `pointwise_457ec7dce9c1`'s concatenation does; taking the
  view is host code, and a load that needs the row and the column takes
  them from the tile's index with Inductor's division and remainder). It
  is still one kernel with the same loads and stores. Either form is a
  port: where the search vectorizes one and not the other, report that as
  a compiler gap rather than reshape more ports around it.
- **Stay shape-generic** where it is natural: derive sizes from the input
  tensors and shape-parameter lists rather than hardcoding the captured
  numbers; graph literals (iota lengths, scalar constants, eps) are fine. A
  split reduction whose blocks need not divide the rows evenly loops over a
  block's rows with masked loads (`var_mean_mean_e790938418f4`). A port
  that handles only some layouts of its repro checks the layout in
  `forward()` before its first launch, so it never writes into an input
  (running statistics, say) and then fails.
- **Random numbers.** Inductor's `inductor_random` draws one
  Philox4x32-10 evaluation per element, at the element's row-major flat
  index in the random tensor, from a seed in the repro's seed-table input
  (`inductor_lookup_seed`), keeping word 0 (`tl.rand`). Draw with
  `hl.rand([tile, ...], seed=seeds[i])` over the same logical shape and pin
  `@helion.kernel(static_shapes=True, cute_rng_stream="word0")`: word 0 is
  the Triton backend's only stream, while the CuTe default (`auto`) maps
  offset `i` to `Philox(seed, i // 4)[i % 4]`, which gives other numbers
  for a quarter of Inductor's RNG work. With word0 the masks are
  bit-identical to Inductor's on both backends, so the checks compare the
  outputs that depend on them with Inductor's compiled outputs (eager draws
  from its global generator). A graph that draws its seed table itself
  (`inductor_seeds(n)`) needs the same host draw in `forward()`, as its
  first draw from PyTorch's generators: `n` int64 values of
  `torch.randint(-(2**63), 2**63 - 1, [n])` on the inputs' device, with
  `out=seeds` or with `dtype` and `device` (README, Seeds a graph draws
  itself).
- **Indexing.** Gathers and index math use `tile.index` arithmetic with
  tensor indexing (`x[idx, :]`) or `hl.load(x, [idx0, idx1])`. Strided or
  permuted inputs can be indexed directly; do not copy them to contiguous
  buffers.
- **Outputs.** Return the same number of outputs in the same order with the
  same shapes, dtypes and strides as eager (`check_port.py` reports
  mismatches). An output that is a view of an input or of another output is
  a view in the port too. If the repro writes into an input (`copy_`), the
  port writes into the same input. Where eager leaves an integer result to
  its implementation and Inductor's kernels settle it another way (`topk`
  returns tied values in an implementation-defined order, Inductor's
  decomposition in index order), follow Inductor's kernels: the checks
  compare an integer or boolean output with eager's first, and one that
  Inductor's own default compile does not reproduce either with that
  compile's, which the port must then equal element for element
  (`common.check_outputs`). `check_port.py` prints such an output ("exact
  output vs Inductor") with the number of elements in which Inductor's
  differs from eager's, and the autotune and bench records name it
  (`exact_vs_inductor`); say in the port's docstring what differs and why
  (`pointwise_59acdb823e92`). Where the graph's own op leaves a result
  open, a port returns a result that the op allows, and its docstring says
  where it can differ from Inductor's kernel. `sum_69989b880f6c` is such a
  port: its `aten.sort.default` leaves the order of equal keys open,
  Inductor lowers it to an unstable bitonic network
  (`sort_with_index(stable=False)`) and Helion's `torch.sort` is stable.
  Among the 16 `tl.rand` samples of a seed a tie occurs for about 6.6e-7
  of the seeds, and for about a third of those the two orders differ.
- **Leave the backend alone.** Do not set `backend=` in the decorator
  (`HELION_BACKEND` selects it) and do not edit Helion's compiler while
  porting. If the Triton backend passes but CuTe fails (compile error, crash,
  wrong values, a random config that fails), keep the natural port, save a
  minimal standalone script that reproduces the failure, and report it. The
  one exception: when CuTe declines the natural form at its default config,
  a port may reorder its own statements if that changes no result, saying
  why in a comment (`mean_var_236af0aff0ee` reads both seeds before its first
  draw).
- **Let the harness follow the kernels.** `autotune.py` tunes each kernel the
  way the port runs it: the first one alone, every later one behind the
  kernel calls before it (README, How a port is tuned). It follows the calls
  that `forward` makes through the kernels' module-level names, in the
  order `forward` makes them, and the tensors by their storage. So call
  every kernel by its global name (not through an alias bound at import, a
  default argument or a closure), launch the kernels in Inductor's order,
  and hand a kernel the earlier kernel's output itself or a view of it
  (`view`, `permute`, a slice, `as_strided`), not a copy and not a view as
  another dtype: a kernel that reads an earlier output through a copy is
  tuned behind kernels that wrote another buffer, and one that reads it as
  another dtype is tuned alone, as is every kernel after it (the record's
  `regimes` says so). Host code
  between two kernels is not replayed: what it computes is a constant of
  the later kernels' searches, read flushed (where Inductor's wrapper calls
  ATen between two kernels the port must too, and that kernel is then
  tuned on a colder operand than the port hands it).

## Examples

- `kernels/var_mean_004f9a9ea198.py`: one persistent-reduction kernel (a
  gathered residual add feeding a LayerNorm, its statistics two
  `torch.mean`s) with index math from the graph.
- `kernels/var_mean_42fad1ece813.py`: Inductor's three-kernel BatchNorm
  training forward (split reduction writing each block's sum, mean and
  second moment to fp64 workspaces, a combine kernel that updates the
  running statistics in place, then a pointwise normalize), on
  a channels-last input viewed as `[N*H*W, C]`. `forward()` rejects other
  layouts before its first launch, so an unsupported shape point never
  leaves the running statistics updated.

## Template

```python
"""better-benchmark repro <repro_id> (<suite>/<mode>/<model>).

Inductor emits <N> kernel(s): <names>. <What they compute, in one paragraph.>
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def <descriptive_name>(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        ...
        out[tile_m, :] = result.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1 = inputs[:2]
    out = <descriptive_name>(arg0_1, arg1_1)
    return (out,)
```
