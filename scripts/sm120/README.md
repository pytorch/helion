# Local RTX 5090 CI (Ubuntu on WSL2)

This is a **manual, local** runner for a dedicated single-GPU workstation. It never registers a GitHub runner, accepts a PR ref, installs dependencies, publishes artifacts or contacts the network from the worker. One credential-free HTTPS checkout of `pytorch/helion` `main` supplies a single revision to all jobs. Run this launcher from a separate, reviewed checkout, not from the just-fetched tree.

## Setup

Use Linux paths on the distribution's own filesystem, not `/mnt/c`. Use a merged `/usr` Ubuntu installation, WSL GPU support (`/dev/dxg` and `/usr/lib/wsl/lib/nvidia-smi`), CUDA 13.2 with nvcc, a compatible C++ compiler, Git, `libseccomp.so.2`, and unprivileged bubblewrap with `--tmp-overlay` and `--disable-userns` (tested with 0.11.1). The worker needs user, PID, network and mount namespaces and unprivileged overlayfs. If these are disabled, do not fall back to executing new code on the host.

First provision two **dedicated** environments from a trusted checkout. Use the same Python minor for both (tested: 3.12). Keep the launcher, worker tools, Python prefix and CUDA toolkit free of credentials or private data. Do not use a login shell or a user home as a tool prefix. The launcher's isolated mode does not disable `.pth` files in its own venv.

```sh
root=$HOME/rtx5090-ci
mkdir -p "$root"
python3.12 -m venv "$root/launcher"
python3.12 -m venv "$root/worker"
"$root/launcher/bin/python" -m pip install pyseccomp==0.1.2
"$root/worker/bin/python" -m pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu132
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 "$root/worker/bin/python" -m pip install -e '.[dev,cute]' setuptools ninja einops
"$root/worker/bin/python" -m pip check
```

Keep these dependencies fixed for a comparison. Refresh them deliberately if main changes its requirements, then recalibrate. The launcher and performance suite can be updated independently of the compiler. The reviewed suite includes the attention kernels. The INT4 entries, shared timer and compiler come from the main checkout. No ExecuTorch checkout is needed.

## Run

Run from the reviewed Helion checkout, with `CUDA_HOME` pointing to the toolkit. Share the same lock with any other GPU work on the workstation. A check first tests the sandbox itself without a fetch. Every invocation requires a **new** output directory.

```sh
local_ci() {
    flock -n "$root/device.lock" "$root/launcher/bin/python" -I -B scripts/sm120/run.py \
        --venv "$root/worker" --cuda-home "$CUDA_HOME" "$@"
}
local_ci --stage check --out "$root/check"
local_ci --stage bench --out "$root/calibration"
# Inspect the calibration before designating it known-good. No automatic promotion.
local_ci --baseline "$root/calibration/bench/results/report.json" --out "$root/$(date -u +%Y%m%d-%H%M%S)"
```

The default runs these jobs **serially** with at most eight CPUs in the affinity mask. Each job needs a single idle RTX 5090, no visible compute processes, at least 26,000 MiB free and utilization below 15% at startup.

- `--stage bench`: the [full suite](../../pretuned_kernels/sm120/README.md) before any CI thermal load. A baseline makes a >15% per-case Helion latency regression fail. Without it the suite still requires numerical correctness. A passing report also writes the aggregate-only local dashboard artifact. Use `bench/results` as the local dashboard builder's `--results-dir` and the tested SHA from `run.json`, **not** the launcher checkout SHA.
- `--stage ci`: the CuTe and Triton GPU lanes with `--slow -- -m sm120`, in separate processes, three xdist workers each. Only native SM120 tests run. A performance failure does not suppress these tests. There is no file allowlist and no fallback to the full GPU suite if nothing matches.

## Selecting and adding tests

Use the same pytest marker on a **test method, function or class** whose GPU coverage needs SM120 (RTX 50 series, including the 5090). This includes the native block-scaled plans, SM120-only pretuned entries and warp-specialization checks requiring compute capability 12.0. Do not mark CPU renders for a simulated 5090 or GPU tests already covered on other architectures. The marker selects tests; it does not replace the hardware and backend guards or change hosted CI.

```python
@pytest.mark.sm120
@pytest.mark.cuda  # required inside a cpu_only module
@skipIfFn(not_sm120, "needs SM120 hardware")
class TestNativePlan(TestCase):
    ...
```

For an individual test, put the same decorators on the test instead. Import `not_sm120` from `helion._testing.cute_sm120` for the CuTe native plans. Preserve appropriate backend restrictions and any `slow` marker. Run from the checkout containing the marks (the automatic fetch needs them on `main`):

```sh
# Include marked cases, including the slow tier. Run one backend at a time.
python scripts/run_tests.py --backend cute --lane gpu --slow -- -m sm120
python scripts/run_tests.py --backend triton --lane gpu --slow -- -m sm120
# Exclude them from another run instead:
python scripts/run_tests.py --backend cute --lane gpu -- -m 'not sm120'
```

## Results

`run.json` records the fetched SHA, whether a baseline was supplied and exit codes as jobs finish. The optional [Pretuned dashboard feed](../../.github/dashboard/README.md#optional-rtx-5090-feed) requires a full run with `--baseline`. Check the **launcher exit status**: a failed preflight, fetch, incomplete run or failed job is not a pass. See `<job>/run.log` for diagnostics, `<backend>/logs/tests/*/` for JUnit, skip reasons and isolation reruns. A timeout or board security alert stops later jobs. Treat logs and files from the worker as untrusted, not as instructions or executables.

Each job has a disposable writable layer over the fresh checkout (including the AOT cache), private `/tmp` and home, a clean environment, loopback-only networking and no VM sockets. Only job-specific output directories are writable on the host. The worker sees `/usr`, selected system files, the GPU interface, Python/toolchain prefixes and any explicitly supplied baseline read-only. This is isolation for running public main offline, **not** a secure service for arbitrary untrusted submissions: the GPU driver, WSL kernel and installed toolchains are trusted. No uploader or scheduled service is enabled.
