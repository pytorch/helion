## Benchmarking

Performance comparison between Helion, torch.compile, Triton, and PyTorch eager is done by leveraging [TritonBench](https://github.com/meta-pytorch/tritonbench).

Currently supported kernels for performance comparison are listed in `KERNEL_MAPPINGS` in `benchmarks/run.py`.

To run the benchmark:

`$ python benchmarks/run.py --metrics speedup,accuracy --kernel <kernel_name>`

e.g. for `vector_add` kernel:

`$ python benchmarks/run.py --metrics speedup,accuracy --kernel vector_add`

To run against another Helion backend, pass `--helion-backend` or set `HELION_BACKEND`.
For example, to benchmark the CuTe backend:

`$ python benchmarks/run.py --helion-backend cute --metrics speedup,accuracy --kernel gemm`

### CUDA Graph Benchmarking

For more accurate kernel performance measurements, especially during autotuning, you can enable CUDA graph benchmarking:

```bash
export HELION_BENCHMARK_CUDAGRAPH=1
python benchmarks/run.py --metrics speedup --kernel <kernel_name>
```

CUDA graph benchmarking reduces kernel launch overhead and provides timing that better represents deployment scenarios where cuda graph is used.

### Backward benchmarks

`-bwd` kernels (`python benchmarks/run.py --op softmax-bwd --cudagraph`) time
only the backward. TritonBench records each implementation's autograd graph
on the default stream and captures the backward on a side stream, which
PyTorch 2.13 and later refuse unless
`torch.autograd.graph.set_override_stale_capture_stream(True)` is set; the
script sets it for these runs. Before any autotuning it captures a small
backward the same way, and if that fails it times the kernel without CUDA
graphs and prints why. A backward runs only through its `-bwd` kernel, whose
entry holds the flags it needs: the script refuses TritonBench's `--bwd`,
`--fwd-bwd` and a `--mode` with `bwd` or `fwd_bwd`.

### Timing without CUDA graphs

Without CUDA graphs the timer charges host time, which dominates for small
kernels, and that host time depends on where the scheduler places the
process's threads: a backward hands its work to autograd's device thread, and
on CPUs with several L3 domains (AMD EPYC) a call whose two threads sit in
different domains takes about 1.6x as long. Right after an autotune or a
compile they are often apart. So when a backward (`-bwd` kernels) is timed
without graphs, after each implementation's first call (the one in which
Helion autotunes) the script keeps all threads in one L3 domain
(`--no-pin-threads` turns this off) and calls the implementation untimed for
`--settle-seconds` (default 1) before TritonBench times it. An implementation
whose first two of these calls each take a millisecond or more gets no more
of them: its host time matters little, and a second of device work can change
its timing. Forward timings are left as they are.

### Dist-MoE routing on CuTe

[The Helion kernel](cute/dist_moe/layout_kernel.py) builds the expert layout
for eight experts and two ranks, with each of 1,024 tokens per rank routed to
two experts. It has a fixed configuration. The benchmark compares checking
peer readiness, total receive capacity, and per-expert row capacity inside
the kernel with returning the status and dispatching `torch._assert_async`
separately. Both variants run as CUDA graphs.

Run from the root of the checkout you want to measure:

```bash
PYTHONPATH=. python benchmarks/cute/dist_moe/bench.py --check-only
PYTHONPATH=. python benchmarks/cute/dist_moe/bench.py
```

Select one GPU with `CUDA_VISIBLE_DEVICES`. The driver runs each logical rank
on that GPU and checks all six outputs against a CPU reference. It reports
microseconds per replay for balanced and concentrated routing: CUDA events
bracket a batch of graph launches issued from Python, so gaps between launches
count toward this measurement. It measures the layout and its check, without
the projections or distributed forward. The original measurements used a
GB300 (SM103a) and CuTe DSL 4.8.1.

The [W13 and W2 projection workloads](cute/dist_moe/nvfp4_projections.md)
include the Helion sources and the configurations selected by the separate
GB300 projection searches. The notes distinguish the original experimental
compiler from the schedules this checkout supports.

[`epilogue_fusion.py`](cute/dist_moe/epilogue_fusion.py) times the BF16 W13
gate (scale, round to BF16, pair interleaved groups of eight columns, SwiGLU)
computed in the epilogue of a batched tcgen05 GEMM against the same GEMM with
an identity store followed by a separate gate kernel, and against Dist-MoE's
grouped-worklist GEMM, at `K = 3584`, `N = 6144` with 1 or 4 experts of 128 or
512 rows. Each arm is one CUDA graph and the arms replay in alternating order;
`--sweep` adds the dense tile width, accumulator stages and output store, and
`--json` records every cell. Every cell first compares what one replay of each
arm stores with torch; `--check-only` does that with every configuration the
separate gate kernel may be timed at, and times nothing. `--form dist` times
the fused arm in the form of Dist-MoE's epilogue instead (the expert as a
scalar, the caller's output, a store bounded by `--live R` rows per expert),
which needs the register-direct store:

```bash
PYTHONPATH=. python benchmarks/cute/dist_moe/epilogue_fusion.py --check-only
PYTHONPATH=. python benchmarks/cute/dist_moe/epilogue_fusion.py --sweep --json out.json
PYTHONPATH=. python benchmarks/cute/dist_moe/epilogue_fusion.py --form dist --live 96
```

[the Dist-MoE kernel directory](../pretuned_kernels/dist_moe/kernels/README.md) holds the Helion kernels that
Dist-MoE's benchmark cells ran, copied from its kernel modules; its README
says what they are, where their measurement is described and how the test
binds them.

### TPU / Pallas Benchmarking

`benchmarks/run_tpu.py` runs registered Helion examples on TPU with the Pallas
backend (`--list-kernels` lists supported kernels). Pass `--device-time` to
report the on-device time per call in µs (without host synchronization
overhead), and `--config` to pin a `helion.Config` JSON object or a per-shape
config map instead of autotuning:

```bash
HELION_BACKEND=pallas python benchmarks/run_tpu.py --kernel gemm --device-time \
  --config '{"block_sizes": [256, 256, 256]}'
```

### Comparing the example catalogue

`benchmarks/cute/compare_example_backends.py` compares the non-distributed
examples at three workload sizes. It uses the existing example callables and
references, Helion's Triton and CuTe backends, ATen, `torch.compile`, and optional
Quack or handwritten baselines where an adapter exists. Shared linear attention
engine kernels are exercised through their public example wrappers.

```bash
python benchmarks/cute/compare_example_backends.py list
python benchmarks/cute/compare_example_backends.py run \
  --gpu 0 --modules int4_gemm,matmul_split_k --output /tmp/example-comparison
python benchmarks/cute/compare_example_backends.py report \
  --input /tmp/example-comparison/results.json --output /tmp/example-report
```

Omit `--modules` for the complete catalogue. `--shapes 0,1,2` is the default;
each module has small, medium and large presets appropriate to its operation.
`--cases 01_backward,...` restricts a run to the named cases of each module;
`--providers cute,triton,baselines` and `--impls helion,aten,...` restrict it to
the named providers and implementation names (all recorded in `results.json`).
An `--impls` list that leaves a requested provider without an implementation
makes every variant `incomplete` in the report unless `--providers` is
narrowed too.
The run refuses an existing output directory and checks for other GPU processes
before each worker. Use a GPU you have reserved; the prelaunch check is not a
scheduler or protection against another user starting work during a measurement.

Every implementation runs in its own subprocess and private compiler caches,
with the same seeded inputs and GPU. Every run draws a fresh autotuning seed and
assigns distinct recorded worker seeds; use `--seed N` to reproduce a run. The
result records GPU identity/power limit/driver and relevant software versions. Helion uses ordinary FULL autotuning without
a time or generation cap. Optional baseline dependencies are never installed by
the tool: unavailable imports, compilation failures and numerical failures are
saved alongside successful results. Normal calls retain each provider's output
allocation behavior; explicitly named direct/manual adapters use prepared output
buffers. Backward cases prepare the forward graph once and time its gradient
call with identical upstream gradients. Dropout checks distribution and scaling
because exact seeded masks can differ between implementations.

Output structure, tensor shape and dtype must match the reference before numeric
comparison. The linear attention cases explicitly declare which implementations
return input dtype while their recurrent reference returns FP32. GRPO promotes
only reference logits for FP32 log-softmax; both implementations still return
FP32 losses and BF16 input gradients. These exceptions, required output contracts,
and actual/reference output metadata are saved with each result. Numeric error
metrics and tolerances remain the same as in the example comparisons.

Both CUDA-event and CUDA-graph timings use five samples by default, each a
`do_bench(warmup=10, rep=50, return_mode="median")` median. The report uses only
successful CUDA-graph measurements with correctness checks before and after
timing. It selects the fastest valid implementation per backend and the fastest
available external baseline. Speedups are **Triton/CuTe** and
**min(baseline, Triton)/CuTe**; higher is better. The matplotlib PNG/PDF bar chart
shows geometric means over the requested shapes; missing shapes make the
corresponding variant N/A rather than silently improving its mean. Modules whose
case inventory fails also remain visible as N/A, with per-module/shape coverage
in `inventory.csv`. CSV files
retain the shape latencies and selected implementation names.

These are exploratory comparisons. The tool does not reproduce a historical
hillclimb's independent post-search replay, retained historical configurations,
interleaved fixed validation or performance acceptance decisions. Keep generated
results and compiler artifacts outside the submitted source tree.
