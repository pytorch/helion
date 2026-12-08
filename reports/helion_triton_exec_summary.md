# Helion-Triton B300 performance: executive summary

## Outcome

Latest Helion-Triton is **1.09x faster** than the paper baseline, **1.13x
faster** than paper Triton, and **1.14x faster** than the historical Triton
reproduction. The remaining aggregate latency gap to freshly measured
Helion-CuTe is **1.20x**.

![Historical and latest Helion-Triton relative to a shared best-observed CuTe baseline](figures/overall_before_after.png)

Both Triton series use the same per-workload baseline: the faster CuTe geomean
from the historical or latest run. The parity line is that best-observed CuTe
result. Bar labels show latency relative to CuTe; green percentage labels show
the historical-to-latest Triton runtime reduction. Latest Triton bars show 95%
bootstrap intervals for the Triton numerator; historical and selected CuTe
source data provide only point estimates.
The final pair is the geomean across all 14 kernels.

## Results

Times are six-shape geomeans in microseconds; lower is better.

| Workload | Paper baseline | Paper Triton | Historical Triton | Latest Triton | Latest CuTe |
| --- | ---: | ---: | ---: | ---: | ---: |
| K1 Grouped BF16 GEMM | 113.9 | 144.9 | 158.7 | 142.1 | 108.8 |
| K2 Scaled FP8 GEMM | 9.7 | 12.0 | 12.6 | 11.2 | 8.6 |
| K3 MXFP8 dense GEMM | 8.1 | 20.8 | 20.1 | 13.2 | 6.9 |
| K4 Variable-length top-k | 8.4 | 15.5 | 15.8 | 15.3 | 7.5 |
| K5 MoE softmax top-k | 5.5 | 4.5 | 4.5 | 3.2 | 3.3 |
| K6 Top-k/top-p sampling | 154.5 | 109.6 | 106.4 | 97.4 | 84.3 |
| K9 RMSNorm | 8.0 | 7.9 | 8.1 | 6.8 | 6.6 |
| K10 Fused add + RMSNorm | 9.3 | 10.2 | 10.4 | 8.9 | 7.8 |
| K15 Cross entropy | 53.5 | 60.6 | 63.3 | 60.1 | 62.7 |
| K16 GRPO loss | 77.2 | 92.2 | 96.9 | 94.4 | 73.6 |
| K17 NVFP4 quantization | 8.1 | 6.9 | 6.3 | 6.2 | 6.4 |
| K18 MXFP8 quantization | 7.5 | 6.9 | 7.0 | 5.9 | 5.9 |
| K19 Prerouted BF16 MoE | 71.6 | 69.5 | 69.3 | 61.8 | 57.9 |
| K20 MoE token permutation | 11.4 | 4.1 | 4.0 | 3.9 | 3.3 |

## Kernels benefiting from the enhancements

Relative to the historical Triton reproduction, nine workloads improve by at
least 1.08x—comfortably above normal timing noise:

| Workload | Historical Triton | Latest Triton | Geomean speedup |
| --- | ---: | ---: | ---: |
| K3 MXFP8 dense GEMM | 20.1 | 13.2 | **1.52x** |
| K5 MoE softmax top-k | 4.5 | 3.2 | **1.40x** |
| K18 MXFP8 quantization | 7.0 | 5.9 | **1.19x** |
| K9 RMSNorm | 8.1 | 6.8 | **1.19x** |
| K10 Fused add + RMSNorm | 10.4 | 8.9 | **1.17x** |
| K2 Scaled FP8 GEMM | 12.6 | 11.2 | **1.13x** |
| K19 Prerouted BF16 MoE | 69.3 | 61.8 | **1.12x** |
| K1 Grouped BF16 GEMM | 158.7 | 142.1 | **1.12x** |
| K6 Top-k/top-p sampling | 106.4 | 97.4 | **1.09x** |

K15 improves 1.05x. K4, K16, K17, and K20 move by at most 1.04x and are
treated as noise-scale changes. The full panel improves **1.14x geomean**.

## Method

Measurements use B300 `GPU-36e6d7f3…`, PyTorch 2.15.0+cu132, Triton 3.9.0,
CUDA graphs, cold L2, CUPTI, and five repeats. Latest Triton uses the validated
configuration set from a full 45-second-per-shape search; a full replay passed.
All Triton/CuTe outputs agree under the panel policy; K6 is stochastic. Error
bars are 95% percentile-bootstrap intervals over repeat timings and quantify
repeat noise, not historical uncertainty. Paper values were not re-run.
