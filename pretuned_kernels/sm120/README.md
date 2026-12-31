# SM120 CUDA prefill benchmarks

Measure the Helion **kernels** used by the [ExecuTorch CUDA prefill swaps](https://github.com/pytorch/executorch/tree/66ce9d4f/backends/cuda/helion), not export, dispatch overhead or a whole model. Run in a Helion source checkout with the development and `cute` dependencies, a CUDA build of PyTorch with `torch.nn.attention.varlen`, and an idle SM120 GPU (e.g. RTX 5090). No ExecuTorch, model files, network access or tuning search are needed.

```sh
# From the checkout root. Use separate, local output files.
python -m pretuned_kernels.sm120 --quick --output smoke.json
# Produce the same local artifact shape as the Pretuned dashboard, without uploading.
mkdir -p reports/pretuned-results-rtx5090
python -m pretuned_kernels.sm120 --output before.json \
    --dashboard reports/pretuned-results-rtx5090/pretuned-bench.json
python .github/dashboard/build_pretuned_dashboard_local.py \
    --results-dir reports --sha "$(git rev-parse HEAD)" --output reports/pretuned-dashboard-data.json
# Switch to the revision being evaluated, keeping the machine and environment fixed.
python -m pretuned_kernels.sm120 --baseline before.json --output after.json

# Dispatch, layout, reference math and gate tests (no GPU)
CUDA_VISIBLE_DEVICES='' python -m pytest -n0 test/test_pretuned_sm120.py
```

## Coverage

`--quick` runs seven cases spanning all five kernel bodies. The full suite runs 23 cases, including 4096-token chunks, longer histories, all four tuned GEMM weight shapes, both gate/up tile orientations and static-M calls. Only a complete passing run can produce `--dashboard` output; each `et_` record aggregates speedups for one family, not raw timings. Use fresh filenames and review the local data before sharing. `environment.protocol` fingerprints the suite, shared timer and imported workload sources. A change to these inputs requires a new baseline, not an automatic reset. [cases.py](cases.py) is the workload list and dispatch policy. The attention sources and FP32 references live in [bf16_kv_attention.py](bf16_kv_attention.py) and [nvfp4_pool_attention.py](nvfp4_pool_attention.py). The suite imports the `int4_int8_{gemm,gate_up}_cute` entries directly. Python selects the configuration that the exported program would launch; Helion compiles the CuTe kernel with runtime T or M and specialized weight/cache layout. Static linears take the default config for their shape.

- **BF16 KV:** 32 query heads, two KV heads, dimension 128. Sliding uses a 2048-key window across a wrapped 6143-row ring (T ≥ 192); global uses a flat history (T ≥ 256). Both use the existing BF16 T ranges, switching at 1024. One-sequence global also represents the BF16 scratch consumed after a packed history has been decoded.
- **Segmented BF16 and NVFP4:** a prompt, a shorter prompt and a decode row share a pool. The runtime pitch is five columns in a 17-column allocation, with poisoned excess storage. The position vectors are strided views of a five-field table. Global BF16 zeros lengths below 17 in a separate vector and must return zeros there; the separate SDPA path is not timed. Sliding BF16 and direct global NVFP4 include the decode row. Only the multi-sequence global route reads packed E2M1 values and E4M3 scales directly, at 32 keys/block and two CTAs/SM.
- **q4_zpf16_a8:** packed INT4 weights with FP16 scales and offsets, per-token INT8 activations and group sums. Dynamic M uses group size 256, `tf32x3` and the swap's finer M ranges, which differ from Helion's standalone entries between 257 and 1024. Fused gate/up uses twice the listed output width in weight rows. The activation quantizer, decode GEMV and non-Helion fallback paths are out of scope.

## What the numbers mean

The timed comparison is a **predecoded BF16** alternative: PyTorch FlashAttention on chronological packed sequences with GQA and the same causal/window mask, or BF16 `linear` plus SiLU and multiplication when gated. Gathering, unpacking and input conversion are free to the comparison; Helion reads its native layout. `speedup = reference_us / helion_us` is context, **not** the regression gate.

We check the captured outputs separately against FP32 math on the logical inputs. Attention uses per-head masked softmax over decoded keys/values, relative L2 ≤ 0.005 and elementwise `atol=rtol=0.02`. Linears dequantize without the supplied group sums and check every output against FP32 matmul: relative L2 ≤ 0.003 (gate/up 0.006) and absolute error ≤ `2^-7 * abs(expected) + 2^-12 * peak`, with four times that elementwise allowance for the fused BF16 roundings. The dense linear comparison rounds both inputs, so its relative L2 limit is 0.02. Nonfinite errors fail.

The shared `_bench` timer warms up and captures each implementation, then alternates graph replays in balanced order with L2 cleared before each start event. Times are median CUDA-event microseconds over 100 samples (32 quick); compilation, checks and cache clearing are excluded.

JSON schema 1 records `quick`, `environment`, `results` (name, config, reference, both times, speedup, relative L2 and maximum absolute error) and `regressions`. A saved run must have the same mode, GPU model/capability, Torch/CUDA build, CuTe DSL version, cases and configs, valid measurements and no regressions. Any Helion median **more than 15% slower** than its saved time fails the run and is recorded in the output. Errors also exit nonzero and may not produce a file; check the exit status. Use the same physical GPU and clock/power settings, and investigate contention or thermal drift before attributing a slowdown to a change.
