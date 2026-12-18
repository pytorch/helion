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
- **Track 4**, whole models: stock Transformers, Transformers + Helion and
  llama.cpp on llama.cpp's own GGUF files, and the same with mlx-lm on
  mlx-lm's own 4-bit checkpoints (Llama 3.1 8B, Gemma 3 12B, Qwen3.5 27B,
  Muse Glimmer 30B): decode, verify and prefill speedups over stock
  Transformers (`campaign/track4/`).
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

5. For Track 4: the Transformers side and the hub of Helion kernels in the
   same environment, llama.cpp built with Metal next to the checkout (or
   anywhere, with `LLAMA_CPP_BIN` naming its `build/bin`), and the
   checkpoints and stock Transformers' kernels at their pinned revisions
   (about 85 GB):

   ```bash
   uv pip install transformers==5.27.0 kernels==0.19.1 gguf==0.19.0 accelerate==1.16.0 cmake ninja
   git clone https://github.com/aditvenk/transformers-helion-kernels-hub ../transformers-helion-kernels-hub
   git -C ../transformers-helion-kernels-hub checkout 8cc724e196e0ef9af81e5c68bb02eb38e352e646
   uv pip install --no-deps -e ../transformers-helion-kernels-hub   # builds its kernels from the clone
   git clone --branch b13311 https://github.com/ggml-org/llama.cpp ../llama.cpp
   (cd ../llama.cpp && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
     -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
     && cmake --build build --target llama-bench llama-perplexity)
   hf download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
     --revision bf5b95e96dac0462e2a09145ec66cae9a3f12067
   hf download mlx-community/Meta-Llama-3.1-8B-Instruct-4bit --include "*.json" --include "*.safetensors" \
     --revision 241a666dad6cb93c8ff213d39a7f34a36bf26db4
   hf download unsloth/gemma-3-12b-it-GGUF gemma-3-12b-it-Q4_K_M.gguf \
     --revision d15e4c7dc21dc55d56bf8549db57a71ad8a2a35d
   hf download unsloth/Qwen3.5-27B-GGUF Qwen3.5-27B-Q4_K_M.gguf \
     --revision 3221f178a6b842d04f1fb42f1c413534adcc0a6a
   hf download mlx-community/Qwen3.5-27B-4bit --include "*.json" --include "*.safetensors" \
     --revision 45797d2985a12c55e6473686e9ea91b95e959553
   hf download mlx-community/Muse-Glimmer-30B-4bit --include "*.json" --include "*.safetensors" \
     --revision 3e7677d7a40d348a3daba263a2b1c0aa41910710
   hf download ggml-org/ggml-quantization --repo-type kernel \
     --include "build/torch216-metal-aarch64-darwin/*" --revision bc0a1c082807d92f5f0b072ed0ff537acbca6024
   hf download kernels-community/mlx-quantization-metal-kernels --repo-type kernel \
     --include "build/torch216-metal-aarch64-darwin/*" --revision 6a1607f5d73fb8da4fd2ac50bf2d4c4fc47d21eb
   hf download ggml-org/ggml-attn --repo-type kernel \
     --include "build/torch216-metal-aarch64-darwin/*" --revision 139a01c28791b90686ba5feab20a2d8daa70b2ab
   hf download ggml-org/ggml-norm --repo-type kernel \
     --include "build/torch216-metal-aarch64-darwin/*" --revision af4cb250b80a5d63254ed5f4b2fb4960f276b69a
   hf download ggml-org/ggml-gated-delta-net --repo-type kernel \
     --include "build/torch216-metal-aarch64-darwin/*" --revision d2da90d838048adff6989477fe6810cb3e9ca75f
   ```

### The command

From the checkout, with nothing else using the GPU, and under `caffeinate`
so the Mac does not sleep (a hangup stops the run, so start it under `nohup`,
with its output outside the checkout, or in `tmux`):

```bash
nohup caffeinate -i python benchmarks/run_metal_campaign.py run ~/metal-campaign \
  > ~/metal-campaign.out 2>&1 &
```

Without Track 4 it takes about 11 hours on an M5 Max: Track 1's tune phase
about 2.5 hours and its time phase about 6, the rest for the other tracks,
the retry pass and the roofline. Track 4 adds its own tune phases and cooled
timing rounds (Track 4, below), with a 24-hour wall budget past which it
stops after the unit in progress. The run is resumable: after an
interruption, the same command skips every finished cell. It refuses a
checkout with local changes or untracked files (every record names the
commit it measured), so keep the output directory outside the checkout.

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
- `report/t4_summary.json` and `report/t4_cells.csv` (one row per
  checkpoint, measurement and system, Transformers + Helion or the format's
  engine: its and stock Transformers' tokens per second with their ranges
  and per-round values, its speedup over stock, whose range the summary
  holds, the decode modes, the status, and Transformers + Helion's speedup
  over the engine with its range);
- `t4/` with one JSON record and log per checkpoint and unit
  (`<checkpoint>/<tune|reference|dense|check>-<engine>.json`, and
  `time-r<round><slot>-<engine>.json` for the timing units, slots `a`-`c`
  in the round's order), the hub's tuned configs (`hub-cache/`) and their
  keys after the latest attempt (`hub-cache-keys.json`), `settings.json` and
  `events.jsonl`;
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

Plot 4 can come from Track 4 run directories measured apart from the campaign
(each made by Track 4's own driver, as under "Track 4" below, for instance at
a later Helion commit): `report --t4-run DIR` (repeatable) makes the report
step reduce them into one summary instead of OUT/t4, with
`--t4-msl-identity JSON` for a join of runs at different Helion heads (the
record the join cites). Each directory must have run on the campaign's
machine with its Python and torch; its Helion commit may differ, and the
report names each directory's (one directory alone must be at the
campaign's commit). `--t4-verify-run DIR` (repeatable) adds a verify-only
run (`track4 run --verify-only`, under "Track 4" below) whose verify rows
replace those of its checkpoints, and `--t4-prefill-run DIR` (repeatable) a
prefill-only run (`track4 run --prefill-only`) whose prefill rows do,
checked the same way:

```bash
python benchmarks/run_metal_campaign.py report ~/metal-campaign \
  --findings findings.md --t4-run runA/t4 --t4-run runB/t4 \
  --t4-msl-identity msl_identity.json
```

### Running part of it

`--tracks 1` runs one track; `--cells t1=softmax:0,gemm:5` times those cells
instead of the suite (`KERNEL:INDEX`, from `run_metal.py --list`;
`--cells t3=ID,...` runs those graphs of Track 3, `--cells t4=NAME,...` those
checkpoints of Track 4);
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

### Track 4: Transformers on Metal, by checkpoint format

Each checkpoint runs three ways on the same bytes: stock Transformers (the
baseline, 1x), Transformers + Helion, and the engine whose format it is
(llama.cpp for GGUF files, mlx-lm for mlx 4-bit checkpoints). Stock
Transformers is Transformers 5.27 as it loads the checkpoint (below), nothing
helionized, its packed linears computed by transformers' own integration with
the stock Hub kernels, and Transformers' default cache. Transformers + Helion
runs the checkpoint in Transformers 5.27 with the Helion kernels of
[transformers-helion-kernels-hub](https://github.com/aditvenk/transformers-helion-kernels-hub)
(Hugging Face Kernels Hub packages; `helionize()` with its defaults: Helion's
linears, gated MLPs, RMSNorms, RoPE, attention and gated delta net, an
in-place KV cache, float16 for the GGUF checkpoints and in the model's dtype
for the mlx ones, and the last layer's prefill work for the kept positions
only, below), and in the engine whose format it is, reading the same bytes.
Transformers computes a GGUF model in float32 (as it loads one; the cache
keeps keys and values in float16, as llama.cpp's does), its linears at
llama.cpp's operand precision per row count (the hub's default: float32 up to
16 rows, as llama.cpp's matrix-vector kernels; past 16 rows float16
activations times float16 weights, accumulated in float32, where llama.cpp's
matrix kernels hold activations to a 10-bit mantissa: the hub rounds them to
nearest within float16's range, llama.cpp's M5 kernel truncates them within
float32's range and its M1-M4 kernel rounds them to float16), with what its GGUF
loading drops added back as llama.cpp computes it
(the hub's `gguf_archs.complete`: the file's RoPE frequency factors, Llama
3.1's scaling, and its linear RoPE scaling, Gemma 3's global layers), and an
mlx 4-bit model in the dtype its scales are stored in (the hub's `load_mlx`
default), which is the dtype mlx-lm computes it in (float16 for Llama 3.1,
bfloat16 for Qwen3.5):

| checkpoint | file | reference |
|---|---|---|
| Llama 3.1 8B Instruct | bartowski Q4_K_M GGUF | llama.cpp b13311 (Metal) |
| Llama 3.1 8B Instruct | mlx-community 4-bit | mlx-lm at Track 2's pin |
| Gemma 3 12B it | unsloth Q4_K_M GGUF | llama.cpp |
| Qwen3.5 27B | unsloth Q4_K_M GGUF | llama.cpp |
| Qwen3.5 27B | mlx-community 4-bit | mlx-lm |
| Muse Glimmer 30B | mlx-community 4-bit | mlx-lm |

`campaign/track4/pins.py` pins each by repository, revision and SHA-256, and
the driver refuses a file whose hash differs, a llama.cpp build of another
commit, another hub commit or other versions of transformers, kernels, gguf
and accelerate; it runs the engines without ggml's `GGML_*`, llama.cpp's
`LLAMA_ARG_*` and the hub's `HELION_HUB_*` variables, so llama.cpp takes its
defaults for the chip with the flags Track 4 passes and the hub its pinned
defaults with Track 4's settings (`GGML_METAL_TENSOR_DISABLE` and `_ENABLE`
would choose llama.cpp's matrix kernels, `LLAMA_ARG_*` its KV cache type or
device, `HELION_HUB_*` the hub's GGUF linears' precision). Stock Transformers' kernels are pinned by revision too (pins.json's
install_track4.stock_kernels) and load from their snapshots through kernels'
`LOCAL_KERNELS` override, whatever version transformers asks for, with no
transformers patch: for a packed GGUF model, ggml-org/ggml-quantization (its
linears), ggml-attn (the attention transformers sets unless the caller names
one), ggml-norm and ggml-gated-delta-net (the layers transformers'
`kernelize_ggml_layers` grafts); for an mlx 4-bit model,
kernels-community/mlx-quantization-metal-kernels version 2 (MetalConfig's
linears), because transformers 5.27 asks for version 1, whose builds stop at
torch 2.14 (version 2 keeps its API and has torch 2.16 builds). Both
Transformers arms run on the campaign's torch 2.16, as Tracks 1-3 do. Stock
Transformers keeps Qwen3.5's own gated delta net: the pinned
ggml-gated-delta-net reads its cache from `cache_params`, which transformers
5.27 passes as `cache`, so the grafted layer would run without its
convolution and recurrent state (Transformers + Helion runs Helion's).
transformers also looks up transformers-community/topk for
mixture-of-experts routers, which has no torch 2.16 build, so no layer takes
it. A stock run records the Hub kernels it loaded and its attention, and
fails when the GGUF stand-in stood in for ggml-quantization, the format's
linear kernel did not load, a Hub kernel module loaded from outside its
pinned snapshot, a GGUF model's attention is not ggml-attn, or the cache
layer transformers registers is not its default. Transformers + Helion
replaces the layers the hub covers and keeps transformers' other ggml layers
(the hub's `keep_ggml`), with Helion's attention; the dense reference runs
transformers' own PyTorch attention and layers. Every linear of Transformers
+ Helion runs Helion's kernels: a run fails when a packed linear's forward
is not the hub's, when packed linears hold less than 95 % of the linear
parameters (a dense load), or when the stock kernel's matmul or
dequantization runs during a forward (the hub's PyTorch stand-in takes the
kernel's place where no build exists).
What is measured, batch 1, as llama-bench defines it, in this order for
every engine (the report's figure):

- decode of 128 one-token steps from an empty cache (llama-bench's `tg128`,
  which feeds a random token each step; the others feed their greedy token), in
  two modes. *Synced*: one token per step, each step synchronized before the
  next, as llama-bench's `tg` test does. *Own loop*: the engine's own
  generation loop over 128 steps from the same token, so that every timed
  step is a one-token forward: Transformers' `generate`, mlx-lm's
  `stream_generate` (end-of-sequence tokens ignored, as `mlx_lm.benchmark`
  does), llama-bench's `tg` (llama.cpp's own loop is the synced one). An own
  loop can overlap a step with the next step's host work: mlx-lm evaluates
  lazily and its loop queues the next step before reading a token;
  Transformers' `generate` reads its stop condition a step late. The report
  takes each engine in its faster mode (the higher median over the rounds)
  and gives both;
- verify: one synchronized forward over 1, 4 and 16 new tokens against a
  cache of 1024 tokens, filled untimed (llama-bench's `pp` at `-d 1024`: `-p
  1,4,16 -n 0 -d 1024`), the shape of a speculative decoder's verify step
  (which would keep every new position's logits; here, as llama-bench's
  `pp`, the last one's), timed warm, as a speculative decoder's back-to-back
  verify steps run: Transformers and mlx-lm run the same forward once
  untimed first and roll the cache back (Transformers times a copy of the
  filled cache; mlx-lm trims its KV cache, as its speculative decoding does,
  or restores a gated delta net's saved state). Each engine's cache then
  does what it does in a real step: mlx-lm's KV cache grows in 256-token
  steps and keeps the buffer the warm-up grew, and the hub's in-place cache
  keeps at least 256 tokens of room, so neither grows in the timed forward;
  stock Transformers' DynamicCache, and mlx-lm's sliding-window layers (Muse
  Glimmer's RotatingKVCache) on a multi-token update, concatenate on every
  update, as in every real step; llama.cpp preallocates its context.
  llama-bench warms up once per test on an empty cache, fills the prefix at
  its first repetition at a depth and saves the state, and restores it for
  every later repetition and test at that depth (b13311's llama-bench.cpp);
  on the M5 Max its first repetition at depth read up to about 80 ms
  slower, which the median of the default three repetitions mostly leaves
  out. Timed warm, a Transformers or mlx-lm verify forward follows its own
  cache fill and untimed forward, whose heat can leave it partly under the
  thermal cap, unevenly across engines (stock Transformers' fill took 1-2 s
  on the M5 Max, about 5 s on Qwen3.5-27B GGUF; mlx-lm's verify 4 ran
  nearly all capped on the 4-bit checkpoints), and the long-forward rule
  paces only fills longer than its seconds: the appendix lists each engine's
  verify capped share. A verify-only run (`track4 run --verify-only`) times
  verify without that heat: every engine but llama.cpp fills the cache
  once, runs each size's forward once untimed, waits for the GPU cooldown,
  runs one untimed forward of verify 1 (it brings the GPU's clock up from
  idle), then times every size's forwards back to back in the same order,
  each on a fresh copy of the filled cache (mlx-lm: the cache rolled back
  after each); llama.cpp runs its verify tests after the cooldown, as
  before, so its first verify 1 repetition still follows its fill. It
  runs no checks: `track4 reduce DIR... --verify-run VDIR` takes its verify
  rows over those of the same checkpoints in the run directories, which
  keep their decode and prefill rows and checks (the appendix says which
  rows came from where);
- prefill of a 2048-token prompt into an empty cache, taken at each unit's
  first timed repetition (after the cooldown and the untimed repetition: the
  same position for every engine, llama-bench's first timed sample
  included). The repetitions after it run back to back on a GPU the
  forwards before them heat, a slow engine's 2-4 s forwards into the
  thermal cap, so their median would count that heat against the slower
  engine; an engine whose first repetitions ran at least 5 % capped (the
  median over the rounds with a cap reading) is listed in the report's
  appendix: a capped stock repetition raises the engines' speedups over
  stock, a capped engine repetition lowers its own. A prefill-only run
  (`track4 run --prefill-only --prefill-depth 1024 --prefill-cool-s 120
  --reps 1`) measures a different prompt instead, a 2048-token prompt after
  a 1024-token context (verify's), timed on a cooled GPU with its clock up:
  once per unit, Transformers and mlx-lm run the whole of it untimed, fill
  the context into a cache untimed, wait for a 120 s GPU cooldown, run 1 s
  of dense float16 matmuls (the GPU probe's 4096 x 4096; the same shape,
  dtype and length for every one of them, which brings the GPU's clock up
  from idle), and time the
  prompt on that cache right after; llama.cpp runs one llama-bench
  invocation of the prompt test at depths 0 and 1024 (`-d 0,1024 -r 1
  --no-warmup --delay 120`), the depth-0 test being the warm-up, and keeps
  the second, whose own untimed fill of the context is its work right
  before its timed prompt. Timed straight after a cooldown, a prefill starts
  at the idle clocks and ramps up within the forward, which costs each
  engine differently (on the M5 Max, 18 % for Transformers + Helion on
  Gemma 3 12B GGUF, 2 % for llama.cpp); a unit whose clock-up ends more
  than 0.15 P-states below the probe's full-clock level (its burst's last
  half second) is redone: the burst's last quarter second for Transformers
  and mlx-lm (read by the engine around that part alone), the prompt's
  first second for llama.cpp (its clock-up is its own fill, too short for a
  window at its end). The prompt's own first second is the workload's (a
  mixture-of-experts prefill runs below the top P-state even warm), so the
  appendix compares it with the same engine's first second on the run
  directories' empty-cache prompt instead of judging it, and names any
  engine more than 0.15 P-states below, with its burst's end, the gap to
  its prompt and its prompt's seconds (where an engine's clock fell, its
  prompt ran slower and its own speedup over stock reads lower; where
  stock's fell, the engines' read higher). The context's own heat
  stays out of the timed prompt (it runs before the cooldown): stock
  Transformers' context on Qwen3.5-27B GGUF takes 4 s, and run right
  before its prompt it capped most of it. It runs no checks:
  `track4 reduce DIR... --prefill-run PDIR` takes its prefill rows over
  those of the same checkpoints in the run directories, whose other rows
  and checks stay theirs (the appendix names the run and the definition).

Above 8 rows (transformers' GgufLinear, `MAX_GEMV_ROWS`) stock Transformers
unpacks every GGUF linear's weight but the head's (which sees one row) to
float32 on each forward, so its GGUF verify 16 and prefill times include
that unpacking.

Decode is measured after about 640 tokens of continuous generation: after
the cooldown, five untimed 128-token repetitions run back to back, then the
timed ones (llama.cpp: one llama-bench invocation with `-r 8` after its own
warm-up run, keeping repetitions 6-8), so an engine whose GPU clock sags
under sustained load is measured sagged. Verify and prefill keep the cooled
start: one prompt, or one verify forward between drafts, is a short burst.
A forward longer than 5 s (`pins.LONG_FORWARD_S`), untimed or timed, a
prefill's or a verify's, its cache fill included, heats the GPU by itself:
in any engine but llama.cpp the next timed prefill or verify forward then
waits for the cooldown again (`engines.Pacing`; a verify's cooldown comes
after its fill and before its untimed forward, so its timed forward still
follows that one warm; a second comes before the timed forward only when the
untimed one was long itself), and the prefill post-check judges each such
repetition's first second too, so a slow engine's timed prefill does not
start on a GPU its own untimed one throttled (stock Transformers on
Qwen3.5-27B GGUF runs one 2048-token forward in about 10 s). A forward made
long by compiling (a shape's first use) triggers it too; that cooldown costs
time only. llama-bench runs its repetitions back to back, so a llama.cpp
prefill or verify forward over 5 s fails the checkpoint's rows (every unit
of a round must count). A unit's record names the measurements the rule
acted on (`long_forward`), and the appendix lists them. A timing unit that
ends with the thermal state not nominal still counts when every timed
prefill repetition started within the post-check's margin of the probe (its
own first second each: `campaign.post_checked`), at full clocks, or, in a
prefill-only run, when every clock-up ended no more than 0.15 P-states below
the probe's full-clock level: a slow engine's own load leaves that end state
after a user's single cold prompt too. The next unit's start gate still
waits for nominal, and the appendix lists every counted unit that ended so,
those of verify-only and prefill-only runs included. A run from before these rules joins
a run with them in one report only when its records show nothing they would
have changed: none of its recorded prefill or verify forwards in counted
rounds (the timed ones; its untimed forwards were not recorded) was longer
than the rule's seconds, and none of its counted units ended with the
thermal state not nominal (such a unit was spoiled then), which the appendix
states per run directory. On the M5 Max (Llama 3.1 8B mlx 4-bit),
Transformers + Helion's decode cooled against sustained: synced 113.8
against 110.3 tok/s, own loop 118.5 against 114.8; mlx-lm's does not move
(own loop 114.1 against 113.6). mlx-lm decodes at about P9 and 23 W, in its
own benchmark tool (`python -m mlx_lm.benchmark -p 16 -g 128`: 116 tok/s at
P9.5 and 24 W) as in this harness, whatever the warm-up; Transformers +
Helion runs at P13 and 50 W cooled and sags under sustained load
(P11.4-12.3). The report's appendix gives each engine's decode clock from
each run's diagnostics. Each timed decode keeps its first 32 greedy tokens
(the Transformers engines and mlx-lm; llama-bench feeds random tokens, so
llama.cpp has none), read back after the timed repetitions, and the report
compares Transformers + Helion's decodes, in both modes, and mlx-lm's synced
decodes with stock Transformers' first timed decode for the same prompt, in
every counted round and repetition, as the tokens they share before they
first part (decode steps 0-31 from an empty cache; the appendix counts apart
the timed decodes that part within steps 0-2, the first calls, over a cache
of only 1 to 3 keys): a check that catches a timed decode whose numbers
changed its kept greedy tokens (not an error that leaves every argmax as it
was, or one that shows only past the kept tokens). mlx-lm's own loop is left
out of it: stream_generate may pick an end-of-sequence token that generate,
with min_new_tokens, never does.

Verify and prefill compute the logits of the last position only, as a
llama-bench `pp` test does (a batch that asks for no other output):
Transformers' forward with `logits_to_keep=1` (as `generate` runs it; a bare
forward would compute the full-vocabulary LM head at every position);
mlx-lm's model call evaluated for the last position (for verify its head
runs over all 1-16 rows, memory-bound at these sizes, about the cost of one;
for prefill its own prompt loop: chunks of 2048 tokens that only fill the
cache, then the last token).

What each engine leaves out of a prefill, for the positions whose logits it
drops (all but the last): llama.cpp keeps only the output rows after the last
layer's attention (`ggml_get_rows`), so the last layer's work after its
attention (its residual add, norms and FFN), the output norm and the LM head
run on the last position alone (for Qwen3.5, the last layer's attention
output gate and projection too);
mlx-lm's prompt loop evaluates only the KV cache of the positions it caches,
so the last layer's queries, attention, output projection and MLP, the final
norm and the LM head never run for them (lazy evaluation); Transformers +
Helion computes the LM head for the kept position alone (`logits_to_keep`),
and the hub (008b96b) runs the last decoder layer's work past its attention
(the residual add, the post-attention norm, the MLP and the second residual
add, then the final norm) for the kept position alone in Llama-family layers
(Llama 3.1 here); its attention and output projection run on every position,
and Gemma 3's and Qwen3.5's layers run in full.

The protocol: every checkpoint's tune phase first (the hub's runtime
autotune at quick effort over every shape the measurements reach, into the
run's own cache, without the hub's shipped tables:
`HELION_HUB_SHIPPED_CONFIGS=0`, so every shape tunes on the Mac being
measured; an attention config is keyed by the bucket of its cached length
too, so each bucket tunes at its first use; a run may start from a hub cache
an earlier Track 4 run on the same Mac tuned, named by `hub-cache-seed.json`
beside it with its source, Helion tree, hub commit and torch version (and a
`hub_note` saying why its configs hold when the hub commit is not the pinned
one), which the driver refuses unless the Helion tree and torch are this
run's, and the settings and the report record; the shapes it lacks tune in
the run), then 3 rounds of timing over every checkpoint, then the
correctness checks. The autotune's accuracy check compares each candidate
with another config of the same kernel (normally its execution default) and
skips a candidate that differs from it past its tolerance: in Plot 4's
Qwen3.5 mlx 4-bit attention tunes it skipped 23 candidates that differed at
a single bfloat16 element just past the tolerance. A skipped candidate
narrows the search, so a given tune can end on a faster config or a slower
one; the effect on Plot 4 is not measured. A shape whose search accepts no
candidate gets no cache entry, so each Transformers + Helion timing unit
searches it again until one succeeds. A timing unit that starts a search
does not count, whether the search caches a config (it tuned during timing;
later units run that config) or accepts nothing (the hub then runs its
default config after the search, which for a decode or verify shape falls in
the warm-up after the cooldown): the engine records every search the hub
starts (`engines.count_tunes`), and a record from before that is read from
the hub's lines in its log. A shape whose search never accepts a candidate
therefore fails every later Transformers + Helion timing unit until the hub
cache holds a config for it, and the tune unit's log names it ("autotune of
... failed"). The driver reads the hub cache before and after each attempt,
so a key an attempt added before it was killed counts against the attempt
that finds it cached.
The correctness check scores the same token ids in every engine:
positions 256-510 of 4 chunks of 512 tokens of WikiText-2's test split (BOS
first when the model adds one), as llama-perplexity scores them, with the
tokens llama-perplexity ran (GGUF) or mlx-lm's tokens (mlx 4-bit). Every
engine computes them on two paths, which run different kernels at different
precisions (matrix-matrix kernels for a window, matrix-vector ones for one
token), so each is compared only with the same path of another engine:
- *prefill*: one forward over each window, keeping the logits of the scored
  positions: llama-perplexity with a batch and micro-batch of one window
  (`-b 512 -ub 512`), mlx-lm's model called on the window, Transformers'
  forward with `logits_to_keep`;
- *decode*: every token of each window one per step through the KV cache:
  llama-perplexity with one-token micro-batches (`-b 512 -ub 1`), checked
  against its run of one-token batches (`-b 1 -ub 1`) over the first window
  (they may differ by at most 1e-3 nats), mlx-lm's and Transformers'
  forwards of one token.

On each path the check compares Transformers + Helion's log probabilities
with the reference engine's (top-1 agreement: at least 95 %;
llama-perplexity's `--kl-divergence-base` files hold llama.cpp's) and both
with a dense fp32 reference's (top-1 agreement and KL divergence): the
checkpoint in Transformers with every quantized weight unpacked to float32
when its linear or embedding runs (transformers' GGUF unpacking; mlx's
affine formula) and everything in float32, one batched forward per window,
so even Qwen3.5 27B fits a 64 GB Mac. Top-1 agreement compares the full
rows; every KL divergence sums over the tokens within 16 nats of the largest
log probability on both sides, each side renormalized over them:
llama-perplexity's file resolves no other tokens, and renormalizing makes
its rounding (16 / 65535-nat steps) a second-order term, about 1e-9. The
report gives, for the comparisons of two float32 distributions, how far that
lies from the KL over every token. The comparison of the engines' precision
is the prefill path's, which is each engine's on that GPU: llama.cpp's
matrix kernels stage activations as half on M1-M4; on the M5, b13311 passes
them to matmul2d as float with relaxed precision (`mul_mm_tensor.metal`),
which the hardware truncates to a 10-bit mantissa, rounding toward zero and
keeping float32's exponent range (a probe of that kernel shape on an M5 Max
matches such a reference to 1e-6 relative); Transformers + Helion's is the
pinned hub's default. Both engines compute an mlx 4-bit checkpoint in the
dtype its scales are stored in: float16 for Llama 3.1, bfloat16 for Qwen3.5,
which leaves both near 4e-4 from the dense reference there (bfloat16 stores
7 mantissa bits to float16's 10). A further comparison checks the model's
definition apart from any engine's precision: the reference engine at
float32 precision against the dense reference, that is llama.cpp's decode
path (its one-token kernels compute in float32; its KV cache is float16) and
mlx-lm with its model cast to float32 (every floating parameter, the
quantized layers' scales and biases included, so its weights dequantize to
the dense reference's), one token per call (an M5's float32 products over a
window run at reduced precision: 3.8e-6 from the dense reference on Llama
3.1 4-bit, 8e-11 stepped); a definition check only, neither timed nor an
accuracy row. A checkpoint fails when that mean KL exceeds 1e-4 nats
(mlx-lm's over every token, both sides being float32), or when either side
puts more than 1e-4 of its probability, on average, on tokens outside the
ones both resolve, which the window's KL cannot see: a model Transformers
builds differently from the engine's: with the definitions matching, an M5
Max measured 4e-8 to 9e-7 (llama.cpp) and 8e-11 (mlx-lm); transformers
dropping a GGUF file's RoPE scaling gave 1.7e-3 on Llama 3.1 and 3e-2 on
Gemma 3. The check also records the largest input of every packed linear in
its calls of more than 16 rows (the prefill path's forward and the decode
parts' fills) and fails when one is not finite, when a packed linear did not
run through its module in the prefill path's forward, or, where the operands
are float16 (a model computed in float16, or GGUF linears on a hub that
rounds their activations to float16 there), when one reaches 3e4, about half
of float16's range. Helion runs without tuning. Two parts also run the
timing's paths after an untimed fill, against the dense reference's forward
over the same tokens, with at least 95 % top-1 agreement too: 128 tokens
decoded one per step after one cached token, and, after filling 1024, the
verify forwards over 1, 4 and 16 new tokens, each once keeping every new
position's logits and once keeping the last position's, as the timed verify
does.
In each round every engine runs once, in a fresh process, in an order that
rotates by one place each round (Transformers + Helion, stock Transformers,
the format's engine in round 1; then stock Transformers, the engine,
Transformers + Helion; then the engine, Transformers + Helion, stock
Transformers), so that in 3 rounds every engine takes every place once and a
drift within a round weighs on every engine alike; each measurement is
repeated 3 times after one untimed run (llama-bench's own warm-up run, for
llama.cpp), decode after five back to back (above), and each unit keeps the
median. A Helion run that tunes a shape the tune phase missed fails its
cells. Before each run the driver waits for a nominal thermal state and a
quiet CPU (the campaign's gates), and in a timing run every engine waits,
before each decode mode, before the three verify sizes together and before
prefill (in that order for every engine; llama-bench one invocation for each
of decode, verify and prefill), until the GPU has been idle for 45 seconds
in a row (IOReport's GPU performance states, read every second from the
start of the wait; on the M5 Max a float16 matmul probe is within 0.15 of
its cool P-state 30 s after a 30 s load and back to it 60 s after). The
thermal state reads nominal long before a hot GPU is back to its clocks, and
an engine that measures seconds after it starts (llama-bench, mlx-lm) would
otherwise measure on the heat the previous measurement left, where
Transformers + Helion, which loads for half a minute first, would not.
Before the gates of the run's first timing unit a probe (a fixed float16
matmul burst after the same cooldown) gives the P-state a cool GPU reaches;
a probe whose cooldown gave up, that ran under a thermal cap or after which
the thermal state was not nominal is taken again before the next unit. The
cooldowns cost time: on the M5 Max a round of Llama 3.1 8B takes an
estimated 11 minutes per format (three runs of three or four cooldowns
each), and the six checkpoints' 3 rounds an estimated 4.5 hours, so the
default wall budget is 24 hours. While the engine runs, the driver reads the
CPU use of every process outside the run every 2 seconds (`ps`'s decaying
average, as the campaign's gate reads it; the driver and the engine's
process group, llama-bench and llama-perplexity included, are the run's own)
and the GPU's time in each performance state and thermal cap and the energy
it used every half second (IOReport's "GPU Stats" and "Energy Model"
channels, no root needed). A timing run counts only if no foreign process
passed 80 % CPU, nor all of them together 300 % (the limits in force, which
the run's settings keep), in any reading during one of its timed
repetitions, in the first reading after each, or right after the run; what
it does outside them (loading the model, compiling, warming up, filling a
cache before a timed decode) is not timed. A run may raise the per-process
limit (`METAL_CAMPAIGN_FOREIGN_PROC_PCT`, which its settings record) for a
background agent it cannot stop: on an M5 Max two attempts of the same
Transformers + Helion unit, spoiled by a backup agent at 146 % and 200 %
CPU, matched (tg128 99/103, verify 97/299/754, pp2048 3668 tok/s, every
block starting at P12.7-13.0), and on an M4 Max up to 8 busy loops moved no
engine by more than about 3 %; this was the evidence for running Plot 4's M5
Max run at 250 %. The report compares, per engine and measurement, the
rounds whose timed window (prefill's: its first timed repetition, the one it
is taken at) saw a foreign process above 80 % (the whole unit's peak, for a
measurement without spans) with the rest, and flags a difference
larger than the round-to-round range of the side with two or more rounds
(the rounds without, when both have). Each run's diagnostics give each
foreign process name's peak CPU use among the readings' top five. Each
engine records its timed repetitions' wall-clock spans: the Python engines
from each repetition's own time, llama-bench from its `--progress` lines,
which mark each timed repetition's start. A run that did not pass; whose
cooldown gave up after 300 seconds (the engine then stops) or one of whose
prefill measurements averaged, over its first second of timed repetitions,
more than one P-state below the probe (a decode's P-state also follows its
load, a host sync every step, so decode is not judged by it; a prefill-only
run's are judged by their clock-up's end instead, above); that started
before both gates cleared; or that ended with the thermal state not nominal
(unless every timed prefill repetition started within a P-state of the
probe, or a prefill-only run's clock-up ended at full clocks: below), is
redone (up to four times) and never counts, and a round
counts only with all three of its runs clean. Each run's record keeps those
readings and its diagnostics: its place in the round, the run before it and
the seconds since that run ended, the thermal state at its start and end,
the GPU's time off and active and its mean power since the previous run, the
paging from its first prefill repetition to its last (`vm_stat`'s counters,
read with the CPU), and per measurement its cooldown, the GPU's P-state and
power over its first second, and its mean performance state, mean power,
time under a thermal cap, and the largest foreign CPU use over its timed
repetitions. The report gives each engine's median over rounds with its
range, its value in every round, and every run's diagnostics; each speedup
is the median over rounds of each round's ratio of tokens per second to
stock Transformers', with its range, and Transformers + Helion over the
format's engine is the appendix's table. A unit that failed is not run again
(delete its record under `t4/` to run it again). Track 4 runs on its own too
(resumable; `--budget-seconds` ends it after the unit running when the
budget runs out, exit status 3, to be resumed):

```bash
python -m benchmarks.metal.campaign.track4 run OUT/t4 --expected-head $(git rev-parse HEAD)
python -m benchmarks.metal.campaign.track4 reduce OUT/t4 --to OUT/report
```

`reduce` also takes several run directories, as one report: their checkpoints
must differ, and each must record the same protocol, machine and Python side
(rounds, repetitions, warm-ups, the foreign-CPU limits, machine, Python and
torch) and the same pins but its Helion head (hub, llama.cpp, versions, stock
kernels, text). The appendix gives each directory's checkpoints, Helion head,
hub cache seed and GPU probe. Directories at different Helion heads join only
with a record that the earlier directories' tuned kernels render the same MSL
at every head (`--msl-identity FILE`, a JSON object with `heads` covering every
directory's, `kernels` at least the configs, seeded or tuned, in the hub caches
of the directories, verify-only ones included, whose `helion/` tree differs
from the last directory's, the same config under the same key counted once
across directories and another config under that key apart, an empty
`differing`, `how` and `file`), which the appendix cites; such a directory
is refused when its hub cache is missing, holds no config, has a file that
is not a JSON object, or lacks keys that its run's `hub-cache-keys.json`
records, and a head whose tree git cannot read counts as another compiler. A
record given is checked whatever the heads. `run_metal_campaign.py report` keeps a summary
that joins directories, never reducing over it, when OUT/t4 is among them and
matches the run's environment, and otherwise leaves Plot 4 out (the report
module itself takes any summary: `--t4 OUT/report/t4_summary.json`);
`report OUT --t4-run DIR ...` reduces the directories it is given itself (see
"To redo the reduction and the report"):

```bash
python -m benchmarks.metal.campaign.track4 reduce OUT/t4 B/t4 --to OUT/report \
  --msl-identity OUT/msl_identity.json
```
