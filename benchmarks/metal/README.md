# Metal benchmarks

Two harnesses time Helion's Metal backend against MLX and PyTorch on Apple GPUs:

- `benchmarks/run_metal.py` takes the dashboard snapshot (wall time around one
  call plus a synchronize, TritonBench style), runs A/B comparisons of two
  commits and calibrates their noise floor. Its docstring is the manual.
- `benchmarks/run_metal_campaign.py` runs the measurement campaign behind the
  published Helion-on-Metal blog numbers, with the protocol in
  `benchmarks/metal/campaign/`. The rest of this file is about it.

Both use the same operators, inputs, references, tolerances and providers
(`benchmarks/metal/manifest.py`, `ops/`, `inputs.py`, `correctness.py`,
`providers.py`).

## Reproducing the blog numbers

### What one run measures

- **Track 1**, the operator suite: the 179 shapes of the 23 operators in
  `manifest.py`, plus an int4_gemm row sweep at fixed (K, N), each timed for
  Helion, MLX (its hand-written kernels where it has one, mx.fast.rope for
  RoPE, composed ops otherwise; llama.cpp b13311's kernels for Q6_K), mx.compile,
  torch eager and torch.compile.
- **Track 2**, mlx-lm's model patterns: 24 cells of attention (gpt-oss and
  Gemma 3 sliding windows, Gemma 2 softcapping), Qwen3-Next's short conv +
  SiLU, two gated RMSNorms and RoPE, each a Helion kernel run in MLX's runtime
  against the code mlx-lm runs (`campaign/track2.py`).
- **Track 3**, memory-bound TorchInductor graphs: the 51 points of
  `benchmarks/cute/better_benchmark`, each compiled by helion.inductor (Helion
  kernels on the Metal backend) and by stock torch.compile, gated and timed
  against each other in a fresh process per graph (`campaign/track3/`).
- The DRAM copy roofline the report quotes (`campaign/roofline.py`).

Every timed call of Tracks 1 and 2 yields three times, all in the report and
the CSVs:

- **latency per call**, the headline: from the host call until the GPU
  finishes the last command buffer the call submitted (Python, launch and GPU
  time together, ending at the GPU's own timestamp);
- **GPU time per call**: the span of the call's command buffers on the GPU,
  which separates kernel quality from launch cost;
- **synchronized wall time per call**: latency plus how late the runtime's wait
  returns after the GPU finished. torch.mps.synchronize wakes later than
  MLX's mx.eval, so this metric charges the PyTorch side for a cost no kernel
  controls; the report states the measured wake-up times beside it.

The protocol (`campaign/protocol.py`): one worker process per cell; a tune
phase, then a time phase that replays the tuned configs (a re-tune fails the
cell); two sentinel-poisoned correctness checks per provider; a dispatch-count
pass; a 5 s load streak; paired palindromic blocks over the providers, in two
GPU-clock regimes (a spinner process holds the clock up, or pauses around
each timed call), 3 clean blocks each, each provider reported in its faster
regime per metric; thermal and foreign-CPU gates with retries; A/A arms on
guard cells for the noise floor. GPU timestamps come from Metal's command
buffers through a small hook library (`campaign/cbtrace.m`) that records them
for torch's MPS backend and MLX alike.

### Environment

The published numbers come from a MacBook Pro with an M5 Max (40-core GPU)
and 64 GB, on AC power, macOS 27.2.1, with the versions pinned in
`benchmarks/metal/campaign/pins.json`. Any Apple-silicon Mac runs it; cells
whose tensors do not fit a 64 GB machine are skipped by design (the reasons
are in `campaign/supervisor.py` and in the report). q6k_matmul's MLX column
past 16 rows runs llama.cpp's tensor mat-mat, which needs the Metal 4 tensor
API of macOS 26, as llama.cpp takes it on an M5.

1. Xcode Command Line Tools (`xcode-select --install`): the first worker
   compiles `cbtrace.m` with clang into
   `~/.cache/helion-metal-bench/cbtrace/` (`$HELION_METAL_BENCH_HOME`
   overrides the directory).
2. A Python 3.14.10 environment with the pinned wheels, e.g. with uv:

   ```bash
   uv venv --python 3.14.10 ~/venvs/helion-metal
   source ~/venvs/helion-metal/bin/activate
   curl -LO https://download.pytorch.org/whl/test/cpu/torch-2.16.0-cp314-cp314-macosx_14_0_arm64.whl
   shasum -a 256 torch-2.16.0-cp314-cp314-macosx_14_0_arm64.whl
   # d2187bb66749b9d65c567b829badbd1188ebff1bbecdca4311c783394e765fc6
   uv pip install ./torch-2.16.0-cp314-cp314-macosx_14_0_arm64.whl
   uv pip install mlx==0.32.5 mlx-metal==0.32.5 matplotlib pytest \
     "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@2d4df8d94a80c0f9f8794e54fafee08728b04fc6"
   ```

   (pytest because the operators load Helion's example kernels through
   `helion._testing`.)

3. A clean checkout of the Helion commit to measure (the one the blog names;
   clone the repository that holds it), with its dependencies:

   ```bash
   git clone https://github.com/pytorch/helion && cd helion  # or the fork the blog names
   git checkout <commit>
   uv pip install -e .
   ```

4. For Track 3, better-benchmark at its pinned commit, next to the checkout
   (or anywhere, with `BETTER_BENCHMARK_ROOT` naming it):

   ```bash
   git clone https://github.com/eellison/better-benchmark ../better-benchmark
   git -C ../better-benchmark checkout f65c998a8bcee982ccbf67b52fd9788bbae7b1bb
   ```

### The command

From the checkout, with nothing else using the GPU, and under `caffeinate`
so the Mac does not sleep (a hangup stops the run, so start it under `nohup`,
with its output outside the checkout, or in `tmux`):

```bash
nohup caffeinate -i python benchmarks/run_metal_campaign.py run ~/metal-campaign \
  > ~/metal-campaign.out 2>&1 &
```

It takes about 11 hours on an M5 Max: Track 1's tune phase about 2.5 hours
and its time phase about 6, the rest for the other tracks, the retry pass and
the roofline. The run is resumable: after an interruption, the same command
skips every finished cell. It refuses a checkout with local changes or
untracked files (every record names the commit it measured), so keep the
output directory outside the checkout.

The campaign takes no GPU lock of its own: give it the machine. Quit apps
that draw on the GPU (browsers, video, other PyTorch or MLX jobs), keep
builds, tests and other benchmarks off the machine until the run ends, and
on a shared machine hold your own exclusive lock around the whole command.

A block counts only when no other process passed the foreign-CPU gate,
checked right after the block (`ps`'s decaying CPU average, which covers
the block): more than 80% CPU for one process, or 300% in total. A flagged
block is retried, after waiting for the machine to quiet down, within the
cell's block budget and deadline. In the M5 Max campaign of December 12,
99 of the 860 blocks of the 120 Track 1 cells timed before it was stopped
(11.5%) tripped the gate, nearly all because of a backup service using one
core, and all 120 cells finished ok. Publish with this default.
`--foreign-gate PROC,TOTAL` raises the gate on a machine whose background
services pass it all the time (each record keeps the values used, and the
report's method section states them).

### Outputs

In the output directory:

- `report/report.md` with its charts: the TL;DR and the four plots
  (`plot1_operators.png`: a scorecard of Helion, torch.compile and MLX, or
  llama.cpp for q6k_matmul, against torch eager per operator, by latency;
  `plot2_fragments.png`: one Helion kernel against mlx-lm's
  code; `plot3_inductor.png`: Helion as torch.compile's backend against stock
  Inductor; `plot4_transformers.png`: Transformers + Helion against llama.cpp
  and mlx-lm, from Track 4's `t4_summary.json` when that track ran), the
  draft's numbers beside the new ones, the findings, and an appendix with the
  metric definitions, the method, shape adaptivity
  (`fig3_shape_adaptivity.png`, `int4_fixed_kn_sweep.png`), the operators
  against MLX (`operators_vs_mlx.png`,
  `operators_vs_mlx_gpu.png`), the per-figure and per-operator tables with
  raw times, the run's
  wake-up times, noise floor and cell statuses;
- `report/t1_cells.csv` (one row per cell: every provider's latency, GPU time,
  synchronized wall time and wake-up, speedups per metric and per regime,
  dispatch counts, kernel names, configs, MSL hashes), `report/columns.md`
  (the columns), `report/t1_operators_<mapping>_<metric>.csv`,
  `report/reduced.json`, `report/pins.json` (pins plus the machine, the
  commit and the versions that ran);
- `report/t2_cells.csv`, the same columns for Track 2's cells;
- `report/t3_summary.json`, `report/t3_graphs.csv` (one row per graph: each
  arm's wall and GPU time per call, speedups, roofline shares),
  `t3_speedup.png` and, with a measured roofline, `t3_roofline.png`;
- `t3/` with the graphs' records (`cases/<id>.<primary|rescue>/raw.jsonl`,
  logs, generated code), `matrix.csv`, `rows.jsonl`, `summary.json` and
  `events.jsonl`;
- `t1/` (and `t2/`) with one JSON record per cell and phase (`tune/`, `time/`, earlier
  attempts in `time/attempts/`), worker logs, the compiled Metal source of
  every Helion kernel (`time/msl/`), the autotune cache and `events.jsonl`;
- `roof.jsonl`, `environment.json` and `campaign.log`.

To redo the reduction and the report from the records, for example with a
narrative or against an earlier snapshot:

```bash
python benchmarks/run_metal_campaign.py report ~/metal-campaign \
  --findings findings.md --previous-t1 <report_tip dir> --previous-t2 <audit dir>
```

To re-time some Track 1 cells and report them with the rest, run them into a
new directory on the same machine and software stack (`run OUT2 --tracks 1
--cells t1=...`), then join it: `report OUT --t1-rerun OUT2` takes OUT2's
cells in place of OUT's same cells (`t1_cells.csv`'s `run_dir` names their
directory), refuses a directory from another machine or other runtime
versions, and names its Helion commit in the report.

### Running part of it

`--tracks 1` runs one track; `--cells t1=softmax:0,gemm:5` times those cells
instead of the suite (`KERNEL:INDEX`, from `run_metal.py --list`;
`--cells t3=ID,...` runs those graphs of Track 3);
`--extra-cells "t1=KERNEL:@P=V,...;KERNEL:@P=V,..."` replaces the int4 sweep
with supplementary shapes outside the manifest (';'-separated, since a shape
holds commas). One phase of one track runs directly with the supervisor:

```bash
python -m benchmarks.metal.campaign.supervisor --track t1 --phase tune \
  --out OUT/t1 --cells softmax:0
python -m benchmarks.metal.campaign.supervisor --track t1 --phase time \
  --out OUT/t1 --cells softmax:0 --aa helion,mlx
```

### Track 2: mlx-lm model patterns and RoPE

Each of the 24 cells (`supervisor.py`'s `t2` entry; about 50 minutes of the
run on an M5 Max) pits a Helion kernel against the code mlx-lm runs for the
same pattern, at the mlx-lm commit `pins.json` names:

- sliding-window attention (gpt-oss, Gemma 3) against
  `mx.fast.scaled_dot_product_attention` with mlx-lm's window mask, and
  softcapped attention (Gemma 2) against mlx-lm's op-by-op body;
- Qwen3-Next's short depthwise conv + SiLU, and the gated RMSNorms of
  Qwen3-Next and Nemotron-H, against mlx-lm's layers;
- RoPE (`examples/rope.py`'s table `rope_fwd`) against `mx.fast.rope` on q and k.

The Helion kernels (`campaign/t2src/`) stay byte for byte as they were
measured: Helion's autotune cache keys a kernel by its source text. Each
kernel's launches are exported into MLX's runtime through
`mx.fast.metal_kernel`, so both arms run in MLX and complete through
`mx.eval`, and the synchronized wall time charges both arms the same
wake-up. Records and metrics are Track 1's; A/A arms run on
`gptoss:2048x2048`, `conv:512`, `gnq:2048` and `rope_fast:8192x4096`. The
campaign's environment also pinned mlx-lm's own dependencies (transformers
5.27.0, tokenizers 0.23.3, safetensors 0.8.0, sentencepiece 0.2.3, protobuf
7.37.0); none of them is on a measured path.

### Track 3: memory-bound TorchInductor graphs

The points of `benchmarks/cute/better_benchmark` (the 51 graphs its
`inductor_pretuned/` holds, at their pinned shapes, sized by
`selection.json`; about 20 minutes of the run on an M5 Max, within a 9000 s
budget). Each graph is compiled twice, both times with
`emulate_precision_casts` and the graph's own Inductor policy:

- by stock `torch.compile`, which generates Inductor's Metal kernels;
- by helion.inductor, which generates Helion kernels on the Metal backend:
  autotuned per kernel (6 s, two generations, seed 73) below 3 GiB, the
  untuned default above.

Gate: the eager MPS output at the dtype's tolerance; on a disagreement, a
float64 CPU run of the graph anchored to eager's own error. The five graphs
too large for an eager reference are checked against streamed CPU references
instead, three more large sums by comparing the Helion arms with stock's own
output, and the three graphs that draw random numbers against a Philox oracle
of each arm's stream. Stock miscompiles three graphs at its default fusion; both
arms rerun those at matched options.

Time per call: wall time over synchronized batches of back-to-back calls,
six per arm, every order of the arms equally often, after a 1 s warm-up (none
for the large graphs). A batch holds as many calls as fit in 8 ms (1 to 32)
by the slowest arm's first call in the timing loop; in the published runs,
and on the M4 Max, every batch held a single call (`t3_summary.json`'s
`numbers.batch_calls` records the range). Both arms run
in torch, so the synchronize costs both the same. GPU time per call comes
from a second pass of the same schedule, warm-up included, with the
command-buffer timer on (it is loaded only after the wall samples, which
therefore run without its hooks): the union of each batch's command buffers
on the GPU clock. A batch that lost a buffer gives no sample, and the record
keeps the pass's own wall time per call of each batch beside it. The report's speedup is
stock / Helion wall time; `numbers.gpu` gives the same ratio for GPU time. Track 3 refuses a better-benchmark checkout at another
commit or with local changes, and a selection whose 51 points (id, shape,
bytes) differ from the published ones. It runs on its own too (resumable;
a finished campaign of the same request is left as it is, another request's
directory refused):

```bash
python -m benchmarks.metal.campaign.track3 run OUT/t3 --expected-head $(git rev-parse HEAD)
python -m benchmarks.metal.campaign.track3 reduce OUT/t3 --to OUT/report
```

(`reduce --roof-gbps G` adds each arm's share of a measured copy roofline.)
