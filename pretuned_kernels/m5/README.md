# Apple M5 Max · pretuned Metal kernels

Run from a Helion source checkout on a physical Apple M5 Max with MPS PyTorch
2.15.0 or newer (for GPU event timestamps) and Helion's standard dependencies.
The suite generates synthetic inputs and uses the kernels and fixed configurations
in this directory. Use an idle GPU and an exclusive machine lock when sharing the Mac.

The worker entry point is `python -m pretuned_kernels.m5 --out DIR` with
optional `--baseline FILE` after calibration. Use an isolated environment for
nightly builds. Never run an unreviewed checkout outside the sandbox. This
worker does not fetch, install, or publish anything, and is not itself a
security boundary.

### Confined nightly on macOS

The nightly requires **macOS 27 or newer** for the MPP int4b/uint4b tests.
From a **trusted** checkout, use a dedicated venv provisioned in advance with
Helion's test dependencies (`dev`) and `mlx` for the two Metal export tests.
The benchmark itself does not import those test dependencies. The nightly
never installs packages. Run these commands separately on an idle, exclusively
reserved GPU. The host is responsible for scheduling and for holding its GPU
lock around the invocation.
Use fresh output paths outside the checkout for each run.

```sh
python -I -S -B scripts/m5/run.py --check
python -I -S -B scripts/m5/run.py --out "$HOME/m5-first"
python -I -S -B scripts/m5/run.py --out "$HOME/m5-next" --baseline "$HOME/m5-first/report.json"
```

The launcher downloads just Helion main from the fixed public Git remote.
First it runs the revision's `pytest.mark.m5` tests serially on the Metal
backend, including slow tests. Use `@pytest.mark.m5` on an M5-specific test
or class, or `pytest.mark.m5` in `pytestmark` for a module, in a
`test/test_*.py` file. Keep the normal backend and device guards. To avoid
importing unrelated backends, discovery collects only test modules containing
the literal word `m5`, then selects with `-m m5`. Keep that name visible in
the test file; do not hide it behind a differently named decorator or a
collection hook. This mark does not change other CI lanes.

A missing test selection, no native tests, a collection error, a skip, an
expected failure or any non-passing test blocks timing. Inspect `unit-tests.log`
in the private output directory. On success the launcher adds the number of
passed tests to `report.json` for the dashboard. No test names or logs are
included in the aggregate. Only after success does the launcher run the
trusted suite against the same compiler in a new offline macOS sandbox with
fresh caches. No credentials, inherited Python paths, user home,
or network are needed by the worker. The sandbox requires Apple Xcode or
Command Line Tools and `sandbox-exec`. The check mode tests policy enforcement
in the worker and a child and reads the macOS thermal state without a fetch or
GPU measurement. There is no unconfined fallback. The launcher also pins the
shared Metal timer and thermal reader from the trusted checkout. Only the test
sandbox permits signals within that same sandbox, to test process-group cleanup.
Both workers check that they cannot signal the host supervisor.
The trusted launcher uses the repository's process supervisor and checks that
its group has drained before reading results. On exit 3, retain the GPU lock
for inspection. The launcher preserves the temporary directory and prints its
path. macOS process groups do not account for detached descendants;
the offline sandbox still applies to children. After confirmed cleanup, a
failure to delete temporary files prints a warning with their path without
changing the worker's result. No schedule or upload is created.
Keep `worker.log`, the raw reports and per-case samples private.

`--out` must be new. The runner checks which Helion package is imported and
records its actual Git revision. This is a separate entry point, not a new job in
the Linux pretuned matrix. It runs the kernels directly via Helion on MPS, not
via previously generated shader captures. The report identifies the local
kernel and recipe sources by their SHA-256 digest, separately from the Helion
compiler revision and the full measurement protocol.

## What runs

- **202 BF16 attention cases.** 90 full-context and 112 sliding-window
  dispatches on the original tuning grid: query rows 1–6, 8, 10, 12, 16, 24,
  32, 48, 64; live contexts 512 through 131072 by powers of two. For each of
  the 16 pinned bands use only matching `(rows, start=live-rows)` pairs. Both
  BF16 and INT4 use 1/√128, checked independently against SDPA's default scale.
  The 2048-token window is timed at 2559 physical slots. Twelve extra checks
  use the minimum ring size (`window + rows_hi - 1`) at the first and last
  start of every SWA band, including starts near the signed 32-bit limit.
- **27 INT4 global attention cases.** All ten live-length bands for 1, 8 and 16
  query rows. K/V use low-nibble-first unsigned codes with FP16 `(scale, zero)`
  per 32 values. Queries, QK and PV operands are BF16 with FP32 accumulation.
  The second combine kernel is exercised by this path. Windowed layers remain
  BF16; there is no fictitious INT4 SWA kernel.
- **61 packed 8da4w linears.** QKV, output, gate/up, down and output head, M=2–8,
  12, 16, 24, 32 and 48, plus the head at M=1. Group size 256. Each row
  measures the whole selected launch sequence, including activation quantization.
  M=12/24/32/48 use `w4a8_quant_i8_g256` and the stepped `w4a8_i8_centered`
  NAX kernel. Six extra checks cover codes, row scales, group sums, a subnormal
  offset, a zero-weight group and exact cancellation. M=16 keeps the original
  split or whole GEMM. M≤8 uses the Helion quantizer to produce FP16 codes.

For attention the baseline is PyTorch SDPA with an explicit bottom-right
causal or physical ring mask, including eager unpack/dequantization on every
INT4 call. For linear it is PyTorch activation quantize/dequantize and BF16
matmul against predequantized dense weights. These are **not** serving, MLX,
or hand-written packed Metal baselines. Do not compare the dashboard ratios
with those from a serving runtime. This is a synthetic compiler test.

## Correctness, timing and decisions

Full tensors are checked on the first, middle and last rotation (distinct
indices) of every shape. Check device, shape and dtype, finite error, relative
RMS ≤2% for attention or ≤1% for linear, plus peak error ≤12× the RMS tolerance
times the reference RMS. The FP32 reductions run on CPU outside timing.

A seed derived from the shape ID generates independent inputs. There is at
least 384 MiB of distinct active K/V or packed weight payload between reuses;
this reduces immediate reuse but does not measure cache misses. After warmup,
seven alternating pairs of `torch.mps.Event` intervals each cover complete
rotations. The [shared Metal timer](../../benchmarks/metal/timing.py) measures
both device and host enqueue time. Times are medians in microseconds per
invocation. They include MPS stream gaps and dispatch costs, not just shader
execution. Setup, reference weight unpacking, input creation and compilation
are outside measurement.

Use the [shared Metal thermal helper](../../benchmarks/metal/thermal.py) to
check `NSProcessInfo.thermalState` before and after each timed pair. Keep only nominal pairs; discard both sides together and
prime both after a cooldown. Stop with an error after two retries per shape
or a 240 s cooldown that never reaches nominal. This needs no trace library,
process listing or additional sandbox permissions. It measures thermal
pressure, not GPU frequency.

Estimate each shape's noise using the Metal harness's symmetric ratio spread
and 2× multiplier. Here the ratios are the middle five of seven same-workload
timings divided by their median, not an autotune campaign. Reject a sweep if
the median noise floor exceeds 10% on either side, or if the median ratio of
PyTorch times to their prior values differs from parity by a factor above 1.10
in either direction. These are controls, not corrections to the timings.

The dashboard compares the reference median to the Helion median. The local
gate instead compares **absolute Helion latency for the same shape** with a
fixed known-good report. No baseline → `baseline`, not a claim of no regression.
A median >10% slower triggers one fresh remeasurement. A regression requires at
least 5 of 7 samples in **both** measurements to exceed the 10% threshold,
the calibrated Helion noise floor for the shape, and the baseline's
second-slowest sample. A slow but ambiguous repeat is
`inconclusive` (nonzero); a fast repeat is `recovered` and logged. A run with
recovered rows can pass but cannot become a baseline: the slow first timings
are retained for diagnosis. The sweep stability checks use the validated repeat
for both sides of a recovered row. Source protocol, device, core count, macOS, torch
and shape set must match. The protocol hashes the shared timer, thermal helper
and every Python file in this directory, including the entry point. Use a new baseline intentionally
when any of these change. Error and partial results must not be published.
Exit codes: 0 baseline/pass, 1 error/inconclusive,
2 confirmed regression. Inspect `report.json` and `measurements.jsonl`.

## Kernel sources and license

The attention kernels and dispatch bands live in [attention_kernels.py](attention_kernels.py)
and [attention_configs.py](attention_configs.py). The packed linear kernels and
recipes live in [linear_kernels.py](linear_kernels.py) and [linear.py](linear.py).
The BSD copyright notices, conditions and disclaimer are in
[linear_kernels.py](linear_kernels.py).
