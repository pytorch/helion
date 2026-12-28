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
time and status. No shape IDs, per-case latencies, numerical diagnostics or logs are
sent. A partial or inconclusive measurement cannot be projected.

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
