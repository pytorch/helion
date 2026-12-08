# Helion-Triton B300 performance: executive summary

## Outcome

The campaign improved the B300 Helion-Triton panel by **1.08x geomean**,
reducing its aggregate gap to Helion-CuTe from **1.28x to 1.18x**. Relative
to the paper's baselines, Helion-Triton moved from **0.95x to 1.03x**.

The gains are concentrated in **K3 MXFP8 GEMM** (20.1 to 12.1 us, **1.65x**)
and **K5 MoE top-k softmax** (4.5 to 3.4 us, **1.34x**).

![Helion-Triton before and after relative to Helion-CuTe](figures/overall_before_after.png)

The line at 1.0 is CuTe parity; lower is better. “Before” uses Triton 3.8 and
saved AOT configs. “After” combines Triton 3.9, the MXFP8 work, B300 seeds,
and per-shape tuning selected under the panel's cold-L2 CUPTI protocol.

## Headline results

| Metric | Before | After | Improvement |
| --- | ---: | ---: | ---: |
| Panel geomean vs CuTe | 1.28x | 1.18x | **1.08x** |
| Geomean vs paper baseline | 0.95x | 1.03x | **1.08x** |
| K3 MXFP8 GEMM | 20.1 us | 12.1 us | **1.65x** |
| K5 MoE top-k softmax | 4.5 us | 3.4 us | **1.34x** |

## Validated attribution

Controlled A/B experiments isolated one factor at a time. Their absolute
latencies differ from the panel and should not be multiplied into it.

![Validated sources of improvement](figures/validated_attribution.png)

| Origin | Workload | Controlled result |
| --- | --- | ---: |
| Helion packed MXFP8 lowering | K3 | 36.52 to 16.98 us, **2.15x** |
| Helion split-K and operand swap | K3 | 16.98 to 11.51 us, **1.48x** incremental |
| Helion B300 matmul heuristic | K2 seed | 129.57 to 14.31 us, **9.05x** |
| Triton 3.9 | K5 | 4.344 to 3.498 us, **1.24x** |
| Per-shape autotuning | K9 | 7.240 to 6.763 us, **1.07x** |

The persistent-pid fold is an enabling Triton 3.8 compatibility fix: K3 case
5 changes from a compiler failure to 16.70 us, but its Triton 3.9 latency is
unchanged. Tuning K5 and K10 improved only 1.5% and 1.3%, within aggregate
noise. All isolated configurations and saved-versus-tuned outputs passed
correctness checks.

## MXFP8 impact

![MXFP8 latency by shape](../artifacts/mxfp8_dense_gemm_repro/mxfp8_latency_by_shape.png)

| Implementation | Six-shape geomean | Speedup over parent |
| --- | ---: | ---: |
| Parent Helion-Triton | 37.69 us | 1.00x |
| Packed lowering | 17.75 us | 2.12x |
| Optimized Helion-Triton | 12.18 us | **3.09x** |
| Helion-CuTe | 7.99 us | 4.72x |

The optimized path remains **1.52x slower than CuTe**. The remaining gap is
primarily compact-M scaled-MMA geometry, materialized split-K reduction, and
pipeline efficiency.

## Priorities

1. Land the packed MXFP8 lowering and scheduling as one compiler change.
2. Land the B300 heuristic as an out-of-box seed improvement.
3. Persist the validated K9 selections and decouple top-k round counts from
   saved tile widths before another broad tuning pass.
4. Target compact scaled-MMA geometry and fused split-K epilogues; K4 remains
   the largest panel gap at 2.01x CuTe and K3 remains 1.53x.

## Method

Measurements use an NVIDIA B300 (SM103), CUDA graphs, cold L2, CUPTI timing,
thermal warmup, and medians of repeated runs. Panel cells are geomeans over
six cases. The paper baseline was not re-run.
