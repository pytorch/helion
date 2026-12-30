# Helion Benchmark Dashboard

Interactive dashboard for visualizing Helion benchmark results across GPU platforms (H100, B200, B200 CuTe, MI325X, MI350X). Tracks kernel latency, speedup against each benchmark's baseline, compile time, and accuracy over time.

Deployed at https://helionlang.com/dashboard/ alongside the main docs. The docs-deploy workflow runs `build_dashboard_data.py` after each docs push or Benchmark Dispatch completion, generating `dashboard-data.json` that `index.html` fetches at runtime.

The **Pretuned** tab is fed by a separate pipeline: the nightly **Benchmark Pretuned Dispatch** workflow runs each registered kernel in `pretuned_kernels/run.py` with its checked-in heuristic and named reference baselines, then uploads aggregate metrics or an error for each kernel. `build_pretuned_dashboard_data.py` aggregates those into `pretuned-dashboard-data.json`, which `index.html` lazily fetches when the Pretuned tab is opened. It tracks the latest CI status plus geomean speedup, win counts, and best speedup per kernel/platform over time; the headline compares with the fastest available baseline and the per-kernel dropdown shows each baseline separately.

## Optional Apple M5 Max feed

The [standalone Metal suite](../../pretuned_kernels/m5/README.md) runs outside
GitHub Actions. It never gets a GitHub token. From a trusted checkout, prepare
and inspect the small aggregate on the Mac, separate from the worker:

```sh
python -I -S -B .github/dashboard/publish_m5.py --project-from /path/to/report.json /path/to/payload.json
python -I -S -B .github/dashboard/publish_m5.py /path/to/payload.json
```

Both commands are offline. Only the reviewed `payload.json` is a candidate for
publication. The projector checks the digest of the checked-in Helion kernels
and recipes and the local measurement protocol hash, including the shared Metal
timer and thermal reader. It rejects unstable sweeps;
noise, drift, enqueue times and cooldown diagnostics stay on the Mac.
For a recovered row, both timings come from the validated repeat, just as
in the sweep stability checks.
The projection retains eight rounded geometric mean and best
speedup values, win counts, the Helion revision, kernel digest, UTC measurement
time and status. For confined runs the launcher also records one positive count
of passed M5 tests, only after the entire selection passed (wire schema 4).
No test names, shape IDs, per-case latencies, numerical diagnostics or logs are
sent. A partial or inconclusive measurement cannot be projected.

On **Pretuned → Apple M5 Max**, **M5 unit tests** describes the published
measurement, not a later unpublished attempt. A failed or incomplete local gate
still blocks benchmarking and publication. Older and standalone reports (schema
3) show **Not reported** rather than inferring success.

The feed is disabled until maintainers configure a dedicated publisher's
numeric GitHub actor ID in `M5_PUBLISHER_ID` and restrict the `m5-intake`
environment to protected main. Only an authorized separate publisher with
`M5_DASHBOARD_TOKEN` should use `--dispatch` with the reviewed SHA-256 from
the dry run. It issues one POST to the fixed intake workflow, not a GET or a
redirect. Never put this credential on the benchmark worker. Dispatch acceptance
is not proof of deployment. The workflow checks the measured revision against
main at dispatch time; if main moved, remeasure rather than relabel results.

The docs builder revalidates the intake, retains one independent M5 measurement
per UTC day, and uses the same history as other platforms. It does not expect
M5 on a regular GPU dispatch. A missing Mac report leaves the prior measurement
visible, so check the date. The intake archive lifetime is 90 days; the prior
published site is needed for longer history.

## Optional RTX 5090 feed

Run the [offline SM120 launcher](../../scripts/sm120/README.md) with the
full benchmark, `--baseline` and both marked GPU lanes. A calibration or a
legacy run without `baseline_supplied` cannot replace a checked nightly.
In a separate trusted checkout
with the matching suite, point the projector at that run's output directory:

```sh
python -I -S -B .github/dashboard/publish_rtx5090.py --project-from /path/to/run /path/to/payload.json
python -I -S -B .github/dashboard/publish_rtx5090.py /path/to/payload.json
```

Both steps are offline. Inspect the payload before dispatch. It contains the
measured main SHA and UTC start, a digest of the benchmark protocol and each
case's recorded `config` (including BF16 attention presets and `null` for
static cases that use defaults), pass or regression status, nine rounded
speedup groups and pass/fail/skip counts for
CuTe and Triton. No test names, logs, environment details or individual
measurements are uploaded. Speedups compare to PyTorch on predecoded data;
a regression means the worker reported a slowdown against its saved Helion
baseline. Both lanes must have executed tests. Counts are per backend, not
unique tests. Failures on the initial run count even if they pass in isolation.

This is opt-in. Configure the dedicated publisher's numeric GitHub ID in
`RTX5090_PUBLISHER_ID` and restrict the `rtx5090-intake` environment to
protected main. Only on a separate authorized publisher with
`RTX5090_DASHBOARD_TOKEN`, repeat the second command with
`--dispatch REVIEWED_SHA256`. Do not give the worker credentials. As for M5,
intake requires the measured SHA to match main at dispatch; never relabel a
measurement. The latest accepted report per UTC day is kept. Incomplete jobs
cannot replace a measurement. Check its date: after 36 hours a previously
passing result is marked stale. These reports do not affect hosted CI status.

## Local development

```bash
# Generate data (requires gh CLI authenticated with pytorch/helion access)
python .github/dashboard/build_dashboard_data.py \
    --repo pytorch/helion \
    --existing-url https://helionlang.com/dashboard/dashboard-data.json \
    --output .github/dashboard/dashboard-data.json

# Pretuned-kernel data (Pretuned tab)
python .github/dashboard/build_pretuned_dashboard_data.py \
    --repo pytorch/helion \
    --existing-url https://helionlang.com/dashboard/pretuned-dashboard-data.json \
    --output .github/dashboard/pretuned-dashboard-data.json

# Serve
cd .github/dashboard
python -m http.server 8899
# Open http://localhost:8899/index.html
```
