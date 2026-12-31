# Helion Pretuned Kernels

This directory contains pretuned Helion kernels, benchmark shape sweeps, and
checked-in AOT heuristic files.  They are meant to be useful copy/paste starting
points for common kernel patterns while also being runnable examples for people
who want to quickly try Helion.

The checked-in heuristics let these kernels run immediately without online
autotuning. Each entry below lists its supported hardware. The
tables cover H100, B200 and GB300, seven SM120 entries target RTX 50xx
and RTX PRO Blackwell GPUs, and one (mxfp4_gemm) targets AMD MI350X. Helion
picks the matching file at runtime.
To use an entry in your own code, copy its local
`_helion_aot_*` heuristic along with the kernel. Example-based wrappers
also import `pretuned_kernels/_example_kernel.py` and load their kernel
from `examples/`. Keep those files available at the paths used by the
wrapper, or import the entry from a Helion checkout. Retune when your
shapes or hardware differ materially from the included sweep.

Each kernel module has a `main()` that benchmarks against one or more named
reference baselines, with these exceptions. The Llama, Qwen3-8B and DeepSeek-V3
speculative-decoding verify megakernels so far have only a
`correctness_check()`. The Muse Spark layer megakernel (`muse_spark/layer.py`),
the GPT-OSS-120B layers (`gpt_oss_120b/`), the Qwen3.5 TP4 MoE
(`qwen3_5_moe_tp4/qwen3_5_moe_tp4.py`) and the GLM-5.3 and GLM-5.3 Flash TP4
kernels (`glm5_3_tp4/`, `glm5_3_flash_tp4/`) run their checks in `main()` and
time the kernel alone (their baseline is the serving engine's layer); the
merged Qwen3.5 layer (`qwen3_5_moe_tp4/qwen3_5_layer_tp4.py`) is timed against
its two standalone kernels. The Inkling-2-Small kernels (`inkling2_small/`) run
inside vLLM and have neither (see their README).

[Apple M5 Max](m5/README.md) has a separate Metal sweep with 290 attention
and packed linear cases, pinned configurations and PyTorch references. It
runs on a physical Mac, not in the CUDA/ROCm dispatch matrix.

## File structure

```
pretuned_kernels/
├── README.md
├── vector_add/
│   ├── vector_add.py                          # the kernel + main()
│   ├── _helion_aot_vector_add_cuda_sm100.py   # B200 heuristic
│   ├── _helion_aot_vector_add_cuda_sm90.py    # H100 heuristic
│   └── vector_add.launches.b200.json          # what main() compiles on a B200
├── softmax/
├── layer_norm/
├── rms_norm/
├── cross_entropy/
├── rope/
├── scaled_mm/
├── scale_mm_cute/                    # B200 CuTe (tcgen05) rowwise FP8 GEMM
├── grouped_gemm/                     # B200 grouped FP16 GEMM vs CuTeDSL
├── grouped_gemm_deepgemm/            # B200 grouped BF16 vs DeepGEMM + cuBLAS
├── nvfp4_gemv/                       # B200 Triton NVFP4 (W4A4 / W4A16) decode GEMV
├── nvfp4_gemv_cute/                  # B200 Helion CuTe NVFP4 decode GEMV
├── mxfp4_gemm/                       # MI350X Triton packed MXFP4 dense GEMM
├── mxfp8_gemm/                       # B200 Triton packed MXFP8 dense GEMM
├── mxfp8_gemm_cute/                  # B200 Helion CuTe packed MXFP8 dense GEMM
├── mxfp8_gemm_sm120/                 # SM120 CuTe MXFP8 GEMM (warp block-scaled MMA)
├── nvfp4_gemm_sm120/                 # SM120 CuTe NVFP4 W4A4 GEMM with row and tensor scales
├── w4a8_gemm_sm120/                  # SM120 CuTe W4A8 GEMM (NVFP4 weight decoded to MXFP8)
├── nvfp4_kv_attention_sm120/         # SM120 CuTe GQA prefill attention over an NVFP4 KV cache
├── int4_int8_gemm_cute/              # RTX 50-series (sm120) CuTe int4 x int8 linear
├── int4_int8_gate_up_cute/           # RTX 50-series (sm120) CuTe int4 x int8 gate/up + SiLU-and-mul
├── bf16_kv_prefill_attention_cute/   # RTX 50-series (sm120) CuTe prefill attention over a BF16 KV pool
├── layer_norm_bwd_cute/              # B200 CuTe layer norm backward: the kernel of examples/layer_norm.py
├── rms_norm_fwd_cute/                # GB300 BF16 RMSNorm forward from examples/rms_norm.py
├── rms_norm_bwd_cute/                # B200 CuTe RMS norm backward: the kernel of examples/rms_norm.py
├── sum_cute/                         # GB300 CuTe FP32 row sum from examples/sum.py
├── row_amax_cute/                    # GB300 CuTe maximum of each FP32 row
├── mask_padded_routes_cute/          # GB300 CuTe route masking and score gradient
├── shared_expert_gate_cute/          # GB300 CuTe shared expert gate and its gradients
├── pointwise_cute/                   # GB300 CuTe pointwise transforms
├── vector_norm_cute/                 # GB300 CuTe Euclidean norm of each FP32 row
├── l2_normalize_cute/                # GB300 CuTe BF16 row normalization with the inverse L2 norm saved in FP32
├── logsumexp_cute/                   # GB300 CuTe log of the sum of exponentials of each FP32 row
├── group_norm_cute/                  # GB300 FP32 group normalization with saved statistics
├── instance_norm_cute/               # GB300 BF16 instance normalization with saved statistics
├── weight_norm_cute/                 # GB300 FP32 weight normalization with saved norms
├── gather_gemv_cute/                 # B200/GB300 CuTe gather + GEMV: the kernel of examples/gather_gemv.py
├── dist_moe/                         # GB300 CuTe: Dist-MoE's kernels of pretuned_kernels/dist_moe/kernels
├── matmul_cute/                      # GB300 BF16 matrix multiplication from examples/matmul.py
├── bmm_cute/                         # GB300 BF16 batch matrix multiplication from examples/bmm.py
├── addmm_cute/                       # GB300 BF16 matrix multiplication with a residual
├── baddbmm_cute/                     # GB300 BF16 batched matrix multiplication with a residual
├── addmv_cute/                       # GB300 FP32 matrix-vector product with a bias
├── chunk_bmm_cute/                   # GB300 BF16 batched products with a sequence mask
├── projection_rotary/                # B200 CuTe projection + rotary fragment epilogue
├── interleaved_swiglu/               # B200 CuTe projection + compact SwiGLU epilogue
├── silu_mul_fp8/                     # ported from vLLM (vllm/kernels/helion/ops)
├── dynamic_per_token_scaled_fp8_quant/
├── per_token_group_fp8_quant/
├── rms_norm_dynamic_per_token_quant/
├── rms_norm_per_block_quant/
├── silu_and_mul_per_block_quant/
├── fused_qk_norm_rope/
├── causal_conv1d/                    # TPU/Pallas fixed-config decode kernel
├── gdn_decode/                       # TPU/Pallas fixed-config recurrent decode
└── megakernels/
    ├── kda_decode/                   # Kimi-K3 KDA decode sublayer
    ├── kda_mtp/                      # Kimi-K3 KDA speculative-decoding verify, TP8
    ├── qwen3_8b/                     # Qwen3-8B FP8 and BF16 decode layers, BF16 verify layer
    ├── qwen3_30b_a3b_moe/            # Qwen3-30B-A3B MoE block
    ├── qwen3_5_moe_tp4/              # Qwen3.5 NVFP4 MoE + all-reduce + RMSNorm, TP4 verify; merged MoE + GDN layer
    ├── qwen3_5_gdn_tp4/              # Qwen3.5 Gated-DeltaNet mixer, TP4 verify
    ├── qwen3_5_attn_tp4/             # Qwen3.5 full-attention mixer, TP4 verify
    ├── glm5_3_tp4/                   # GLM-5.3 NVFP4 TP4 verify (MLA, DSA indexer, MoE) and MTP draft
    ├── glm5_3_flash_tp4/             # GLM-5.3 Flash NVFP4 TP4 verify (KDA, MLA, MoE, mHC boundary) and MTP draft
    ├── llama32_1b_decode_layer_bf16/ # Llama-3.2-1B BF16 decode and verify layers
    ├── gemma4_a4b_moe/               # Gemma 4 26B-A4B MoE
    ├── gpt_oss_moe/                  # gpt-oss MoE
    ├── gpt_oss_120b/                 # GPT-OSS-120B decode and EAGLE3 verify layers
    ├── flash_mla/                    # DeepSeek-V3 MLA decode, one request
    ├── deepseek_v3_moe_nvfp4/        # DeepSeek-V3 NVFP4 MoE, decode and verify
    ├── deepseek_v3_moe_nvfp4_tp/     # DeepSeek-V3 NVFP4 MoE + all-reduce + RMSNorm, TP4, decode and verify
    ├── deepseek_v3_attention_nvfp4_tp/
    ├── muse_spark/                   # Muse Spark verify: decoder layer (TP4, TP8), LM head, EP4 MoE
    ├── inkling2_small/               # Inkling-2-Small TP4 verify layers, served through vLLM
    └── inkling2_mini/                # Inkling-2-Mini TP1 verify: attention blocks + MoE, served through SGLang
```

Each kernel ships with one heuristic file per supported compute capability.
At runtime Helion picks the file matching the current GPU for AOT kernels.
The fixed `flash_mla_cute` presets are declared on the public kernels in
`megakernels/flash_mla/flash_mla.py` (one per GPU: SM100 and SM103); each
heuristic file exposes its GPU's config and input guard to the benchmark
registry. Retune the public presets there rather than replacing the
discovery files.

| Kernel | Shape sweep | Reference baseline |
|---|---|---|
| `vector_add` | `2**i for i in range(19, 29)` | `x + y` |
| `sum_cute` | FP32 row sums for 32768 × 1024, 16384 × 3072, 8192 × 4096 and 8192 × 8192 on GB300 | Eager PyTorch, Inductor and Helion Triton |
| `row_amax_cute` | Maximum of each FP32 row at 16384 × 3072 (GB300) | PyTorch, tuned Inductor and Helion Triton |
| `mask_padded_routes_cute` | Padding mask for expert IDs, FP32 scores and the score gradient at 262144 tokens and 6, 8, 10 or 16 routes per token (GB300) | Eager PyTorch and stock torch.compile with default pointwise autotuning |
| `shared_expert_gate_cute` | BF16 gate and its gradients on 16,384 tokens at widths 2048, 2560, 3072, 4096 and 8192 (GB300) | Eager PyTorch and [TorchTitan's Triton kernel](https://github.com/SherlockNoMad/torchtitan_kernels/tree/d2e40da01c980a82b92371dbfd8122a6963aaba3) when installed |
| `pointwise_cute` | Threshold, hardsigmoid, heaviside, addcdiv, sinc, where, and `cosh_`, `log1p_` and `rsqrt_` in place, on 67,108,864 FP32 or 33,554,432 BF16 values (GB300) | Eager PyTorch and stock torch.compile with default pointwise autotuning |
| `vector_norm_cute` | Euclidean norm of each FP32 row at 8192 × 4096 (GB300) | PyTorch, tuned Inductor and Helion Triton |
| `l2_normalize_cute` | BF16 row normalization with the inverse L2 norm saved in FP32 at 262144 × 128 (GB300) | PyTorch, tuned Inductor and Helion Triton |
| `logsumexp_cute` | Log of the sum of exponentials of each FP32 row at 8192 × 4096 (GB300) | PyTorch, tuned Inductor and Helion Triton |
| `group_norm_cute` | [FP32 group norm](group_norm_cute/group_norm_cute.py) at 128 × 512 × 512 with 128 groups. Computes the variance from centered values and saves the input and statistics (GB300) | PyTorch, default and tuned Inductor |
| `instance_norm_cute` | [BF16 instance norm](instance_norm_cute/instance_norm_cute.py) at 16 × 16 × 1024 with affine parameters and saved FP32 statistics (GB300) | PyTorch, default and tuned Inductor |
| `weight_norm_cute` | [FP32 weight norm](weight_norm_cute/weight_norm_cute.py) at 4096 × 256 with a saved norm per row (GB300) | PyTorch, default and tuned Inductor |
| `rms_norm_fwd_cute` | GB300 BF16 RMSNorm with saved inverse RMS, using the same four input shapes as `sum_cute` | PyTorch, Inductor, Helion Triton and Quack when installed (`quack-kernels==0.6.5` for the measured configs) |
| `softmax` | Triton tutorial `M=4096, N=128*i for i in range(2, 100)` + realistic long-context shapes | `F.softmax` |
| `layer_norm` | Triton tutorial `M=4096, N=512*i for i in range(2, 32)` + realistic hidden-size shapes | `F.layer_norm` |
| `rms_norm` | TritonBench `(M=2048, H)` default + NPOT shapes + realistic LLM hidden-size and production-style shapes | `F.rms_norm` |
| `layer_norm_bwd_cute` | The ten FP32 inputs of TritonBench's layer_norm-bwd that the benchmark runs, `M=4096, N` from 1024 to 15872 (B200 CuTe only) | backward of `F.layer_norm` through autograd |
| `rms_norm_bwd_cute` | The five FP32 inputs of TritonBench's rms_norm-bwd that the benchmark runs, `M=2048, N` from 1024 to 32768 (B200 CuTe only) | backward of `F.rms_norm` through autograd |
| `gather_gemv_cute` | The four inputs of TritonBench's gather_gemv: int8 weights of eight `S x S` matrices, two gathered, a bfloat16 vector, `S` from 2048 to 16384 (B200/GB300 CuTe only) | `torch.compile` of `w[idx].to(x.dtype) @ x`; the example on Helion's Triton backend |
| `cross_entropy` | TritonBench/Liger token-vocab sweep + realistic LLM vocabulary shapes | `F.cross_entropy` |
| `rope` | TritonBench RoPE `(H, T)` defaults with exact shape buckets and `H8192_T2048` fallback | eager RoPE reference |
| `scaled_mm` | vLLM Qwen3 FP8 `(K, N)` weight shapes at small token counts `M in {16, 64}` | `torch._scaled_mm` |
| `scale_mm_cute` | Skinny-M FP8 decode + decoder-layer FP8 W8A8 serving `(M, K, N)` shapes (B200 CuTe backend only) | `torch._scaled_mm` (rowwise) + vLLM CUTLASS |
| `grouped_gemm` | Seven CUTLASS-example-derived heterogeneous FP16 grouped-NT cases (3--4 GEMMs, including M/N tails; B200 CuTe only) | pinned NVIDIA CUTLASS CuTeDSL kernel |
| `grouped_gemm_deepgemm` | Eight official DeepGEMM BF16 grouped-NT shapes with deterministic heterogeneous per-group M (B200 CuTe only) | pinned DeepGEMM `m_grouped_bf16_gemm_nt_contiguous` + CUDA's `cublasGemmGroupedBatchedEx` |
| `dist_moe` | Two-rank BF16 and MXFP8 training and inference, plus NVFP4 inference, with [GB300 presets](dist_moe/_helion_aot_dist_moe_cuda_sm103.py) for CuTe. `main()` reports how many bindings have eager references. | eager PyTorch programs (`_dist_moe_ref_*.py`) |
| `nvfp4_gemv` | Decode (M=1) NVFP4 GEMV `(N, K)` weight shapes (Llama-3 / Qwen projections), W4A4 + W4A16 (B200 Triton backend) | NVFP4 dequant reference + vLLM CUTLASS `cutlass_scaled_fp4_mm` |
| `nvfp4_gemv_cute` | Decode (M=1) NVFP4 GEMV `(N, K)` weight shapes, W4A4 + W4A16, using Helion kernels compiled with the CuTe backend on B200 | NVFP4 dequant reference + vLLM CUTLASS `cutlass_scaled_fp4_mm` |
| `mxfp8_gemm` | Six decode-to-prefill MXFP8 dense GEMM `(M, N, K)` shapes, M from 1 to 1024, E8M0 scales packed four per int32 word in DeepGEMM's MN-major layout (B200 Triton backend) | `torch._scaled_mm` with `BlockWise1x32` scales (cuBLASLt MXFP8) + DeepGEMM `fp8_gemm_nt` when available |
| `mxfp8_gemm_cute` | The same shapes and packed scales, using the same kernel compiled with the CuTe backend on B200 | `torch._scaled_mm` with `BlockWise1x32` scales (cuBLASLt MXFP8) + DeepGEMM `fp8_gemm_nt` when available |
| `mxfp8_gemm_sm120` | An ExecuTorch NVFP4 LLM's attention projections, `(N, K)` = (8704, 6656) and (6656, 4096), at `M` = 16, 512 and 4096 (SM120 CuTe only) | `torch._scaled_mm` with `BlockWise1x32` scales (cuBLASLt MXFP8) |
| `nvfp4_gemm_sm120` | The same model's MLP projections, `(N, K)` = (19968, 6656) and (6656, 19968), at `M` = 16, 512 and 4096 (SM120 CuTe only) | `torch._scaled_mm` (cuBLASLt NVFP4) and an in-place multiply by the row and tensor scales |
| `mxfp4_gemm` | The same MLP projection shapes as `nvfp4_gemm_sm120`, in MXFP4: E2M1 packed two codes per byte with plain row-major E8M0 bytes per 32 codes (MI350X Triton backend, native `v_mfma_scale`) | BF16 `torch.matmul` over the dequantized operands |
| `w4a8_gemm_sm120` | The attention projections of `mxfp8_gemm_sm120`, with the weight in NVFP4 (SM120 CuTe only) | `torch._scaled_mm` (cuBLASLt MXFP8) on the weight decoded to MXFP8 beforehand, and an in-place multiply by the per-column scale |
| `nvfp4_kv_attention_sm120` | The same model's prefill attention, 32 q / 2 kv heads of 128, 4096 queries: sliding (2048-key window, 6143-slot ring) and global (8192-position cache) layers at kv_len 4096 and 8192 (SM120 CuTe only) | `scaled_dot_product_attention` with a boolean mask and compiled `flex_attention` with a block mask, over a BF16 copy of the decoded cache |
| `int4_int8_gemm_cute` | Prefill linears `(M, N, K)` at M 4096 / 1024, 4-bit weights with a scale and an FP16 offset per 256 K values, per-token INT8 activations (RTX 50-series CuTe only) | the same kernel on Helion's Triton backend (fixed config) + BF16 cuBLAS `F.linear` of the dequantized operands |
| `int4_int8_gate_up_cute` | The fused gate/up projection `(M, F, K)` of the same formats, with the SiLU-and-mul epilogue (RTX 50-series CuTe only) | the same kernel on Helion's Triton backend (fixed config) + BF16 cuBLAS `F.linear` then `F.silu(gate) * up` |
| `bf16_kv_prefill_attention_cute` | Prefill chunks of 4096 rows of one sequence over a BF16 KV pool in the batched-sequence layout (32 q / 2 kv heads, D 128): a sliding layer (window 2048 over a 6143-row ring) at kv_end 4096 and 8192, a global layer (a 16384-row history) at kv_end 4096, 8192 and 16384 (RTX 50-series CuTe only) | PyTorch SDPA (flash or memory-efficient with the bottom-right causal mask where the mask is causal only, memory-efficient with a boolean mask built once where the window cuts keys) + compiled flex attention, over the visible keys gathered once outside the timed region, each checked against the fp32 reference |
| `matmul_cute` | Four [GB300 BF16 dense products](matmul_cute/matmul_cute.py), including a transposed right input | PyTorch, Inductor and Quack when installed |
| `bmm_cute` | Four [GB300 BF16 batched products](bmm_cute/bmm_cute.py), including both 16-way layouts | PyTorch, Inductor and Quack when installed |
| `addmm_cute` | [GB300 BF16 addmm](addmm_cute/addmm_cute.py) at 4096 × 4096 × 4096 with a full residual, contiguous or transposed right input | PyTorch, Inductor and Quack when installed |
| `baddbmm_cute` | [GB300 batched addmm](baddbmm_cute/baddbmm_cute.py) with 16 BF16 products at widths 1024 and 2048, rounding once after the residual | PyTorch, Inductor and Quack when installed |
| `addmv_cute` | [FP32 matrix-vector product plus bias](addmv_cute/addmv_cute.py) at 4096 × 4096 and 1024 × 65536 (GB300) | PyTorch, default and tuned Inductor |
| `chunk_bmm_cute` | [BF16 sequence-masked product](chunk_bmm_cute/chunk_bmm_cute.py) over full chunks of 128 and 256 tokens (GB300). Times both the product from `examples/bmm.py` and the mask | PyTorch, default and tuned Inductor |
| `projection_rotary` | BF16 `(M=1024, K=4096, heads=32, D=128)` projection with fused bias and adjacent-pair rotary mixing (B200 CuTe only) | eager BF16 projection + rotary composition |
| `interleaved_swiglu` | BF16 `(M=1024, K=4096, heads=1, packed D=11008)` projection with interleaved gate/value columns (B200 CuTe only) | eager BF16 projection + SwiGLU composition |
| `silu_mul_fp8` | vLLM `(num_tokens, intermediate)` decode shapes | torch-native silu-and-mul + fp8 quant |
| `dynamic_per_token_scaled_fp8_quant` | vLLM `(num_tokens, hidden)` shapes | torch-native per-token fp8 quant |
| `per_token_group_fp8_quant` | vLLM `(num_tokens, hidden, group)` shapes | torch-native per-group fp8 quant |
| `rms_norm_dynamic_per_token_quant` | vLLM `(num_tokens, hidden)` shapes | torch-native RMSNorm + per-token fp8 quant |
| `rms_norm_per_block_quant` | vLLM `(num_tokens, hidden, group)` shapes | torch-native RMSNorm + per-block fp8 quant |
| `silu_and_mul_per_block_quant` | vLLM `(num_tokens, intermediate, group)` shapes | torch-native silu-and-mul + per-block fp8 quant |
| `fused_qk_norm_rope` | vLLM `(num_tokens, q_heads, kv_heads)` shapes | torch-native fused QK-RMSNorm + RoPE |
| `causal_conv1d` | TPU decode `N=512, H=4, D=128, W=4` | tpu-inference `ragged_causal_conv1d` |
| `gdn_decode` | TPU decode `N=512, H=2, K=V=128` | tpu-inference `fused_decoding_gdn` |
| `kda_decode` | Kimi-K3 BF16/FP32-state decode, hidden 7168, B1/B2/B4/B8/B16, TP8/H12 and TP16/H6 | vLLM native fused decode (H12) and Triton fallback (H6), with matched projections |
| `kda_mtp_verify` | Kimi-K3 speculative-decoding verify, TP8/H12, one request of 8 draft tokens, ReplaySSM cache ring (Gluon, GB200/GB300) | SGLang's verify path (`main()`) and sgl-nvidia-mega (`mega_compare.py`, needs `SGL_NVIDIA_MEGA` and SGLang) |
| `qwen3_decode_layer` | Qwen3-8B FP8 batch-1 decode, context 8192, 128 attention splits | compiled vLLM `Qwen3DecoderLayer` with default backends |
| `qwen3_decode_layer_bf16` | Qwen3-8B BF16 batch-1 decode, contexts 576 and 1088 (B2/B4 configs checked, not benchmarked) | compiled vLLM `Qwen3DecoderLayer` with default backends |
| `llama32_1b_decode_layer_bf16` | Llama-3.2-1B BF16 batch-1 decode, contexts 576 and 1088 (B2/B4 configs checked, not benchmarked) | compiled vLLM `LlamaDecoderLayer` with default backends |
| `qwen3_30b_a3b_moe` | Qwen3-30B-A3B BF16 MoE block (RMSNorm, router, top-8 experts, residual), batch 1 | vLLM's compiled RMSNorm + `Qwen3MoeSparseMoeBlock` with default backend selection (its residual add is fused into the next layer) |
| `flash_mla` | DeepSeek-V3 MLA decode, one request, 16 heads (TP8), context 1024 (checked up to 64K); shipped Triton preset | FlashInfer’s default MLA decode dispatcher with vLLM’s CUDA-graph capacity (`max_seq_len` = `max_model_len`) |
| `flash_mla_cute` | Same decode on B200 (1,024 tokens) and GB300 (1,024 and 4,096 tokens with one shared config). One query token, a contiguous (1, 1,024) int32 block table, 16-byte aligned query and KV pointers, int32 indexing (at most 2³¹ − 1 KV elements), and compiler support for CUDA cooperative groups. Materialize lazy negative views first. | Fixed Helion Triton preset for each GPU and FlashInfer’s `trtllm_batch_decode_with_kv_cache_mla` with default backend selection, measured with the same graph timer |
| `deepseek_v3_moe_nvfp4_tp` | DeepSeek-V3 NVFP4 MoE batch-1 decode at TP4, fused all-reduce + residual + RMSNorm | vLLM's router kernel + FlashInfer MoE (PDL) + FlashInfer fused all-reduce/RMSNorm |
| `gpt_oss_decode_layer` | GPT-OSS-120B MXFP4 batch-1 decode layer, positions 1000 and 4000, sliding-window and full attention | FP32 PyTorch reference (check); timed alone (it replaces SGLang's per-layer launches) |
| `gpt_oss_verify_layer` | GPT-OSS-120B EAGLE3 verify layer, 4 tokens, positions 400 and 4000, sliding-window and full attention | FP32 PyTorch reference (check); timed alone |
| `qwen3_5_moe_tp4` | Qwen3.5-397B-A17B NVFP4 MoE (512 experts, top 10, shared expert) + all-reduce + residual + RMSNorm at TP4, 7-token verify window | torch reference on the logical weights (check); timed alone with cold weights |
| `qwen3_5_gdn_mixer_tp4` | Qwen3.5 Gated-DeltaNet mixer (in_proj to the next RMSNorm) at TP4, 7-token verify window | SGLang's target-verify kernels per stage, torch for the projections and the all-reduce + norm (check); SGLang's stock sequence without the all-reduce (timing) |
| `qwen3_5_attn_mixer_tp4` | Qwen3.5 full-attention mixer (FP8 paged KV cache) at TP4, 7-token verify window, committed contexts 2048 and 8192 | SGLang's target-verify kernels per stage (`trtllm_mha`), torch for the FP8 projections and the all-reduce + norm (check); SGLang's stock sequence without the all-reduce (timing) |
| `qwen3_5_layer_tp4` | The Qwen3.5 MoE and the next layer's GDN mixer as one launch | the two standalone kernels (bitwise check and timing) |
| `glm5_3_tp4` | GLM-5.3 NVFP4 at TP4, 6-token verify window: MLA prologue, sparse MLA + o_proj + all-reduce + norm, DSA indexer logits, MoE + all-reduce + norm; MTP draft input and LM head | torch references on synthetic weights (check); timed with cold weights, alone or (draft input, LM head) against the stock chain (README: served in SGLang) |
| `glm5_3_flash_tp4` | GLM-5.3 Flash NVFP4 at TP4, 6-token verify window: KDA, MLA prologue + pooled DSA indexer, sparse MLA + o_proj, MoE and dense MLP, each with the all-reduce and the mHC layer boundary; MTP draft layer and LM head | torch references on synthetic weights (check); timed with cold weights, alone or (LM head) against the stock chain (README: served in SGLang) |
| `inkling2_small` | Inkling-2-Small TP4 / EP4 verify, 8 rows, local / block / global attention layers and NVFP4 / MXFP8 MoE | the stock vLLM Inkling 2 path, end to end in vLLM |
| `inkling2_mini` | Inkling-2-Mini TP1 verify, 8 rows: attention blocks (input glue + attention + MLP input glue) and NVFP4 / MXFP8 MoE | the stock SGLang Inkling 2 path, end to end in SGLang (README) |
| `gemma4_a4b_moe` | Gemma 4 26B-A4B BF16 batch-1 MoE | vLLM Gemma 4 router + fused MoE with default backend selection |
| `gemma4_a4b_moe_cute` | Gemma 4 26B-A4B, batch one, three routes on a 148-SM B200 | Shipped Helion Triton preset, using the same inputs and cold-L2 CUDA graph timer |

The nightly B200 sweep reports both MLA rows. To run just the CuTe comparison, use `python pretuned_kernels/run.py --kernels flash_mla_cute --hardware b200` (use `--hardware gb300` on a GB300 runner). The CuTe B200 pull-request tests separately replay the preset against the FP32 reference with changed lengths and signed page IDs; on GitHub Actions these tests fail if the SM100 NVRTC/cooperative-groups prerequisite is unavailable. They do not require FlashInfer.

Importing the Triton or B200 entry leaves the GB300 structural policy unselected.
An explicit lookup of `flash_mla_cute_gb300` constructs its fixed kernel and
checks the recorded policy against the current settings.

On GB300 the shared CuTe preset writes single-page split products directly
and parallelizes the merge. The length and physical page IDs remain device
inputs. Its Triton comparator uses the independent GB300 full-search winner
from the 4,096-token fixture at both lengths. The benchmark compiles each
fixed config explicitly before capturing its graph.

Most kernels additionally benchmark against `torch.compile` of the listed
PyTorch baseline (a speedup-comparison baseline only -- correctness is checked
against the eager reference). The grouped-GEMM entries instead use the named
CUDA references in the table. The headline speedup is Helion vs the *fastest*
available baseline, and the per-kernel dropdown reports every baseline.

`layer_norm_bwd_cute` and `rms_norm_bwd_cute` do not define a kernel. Each
compiles the backward kernel of its example (`examples/layer_norm.py`,
`examples/rms_norm.py`), which TritonBench runs, for the CuTe backend, so the
repository has one definition of it (`_example_kernel.py` builds such an
entry). Their heuristic files hold the config that a cold search selected for
each of the benchmark's inputs (contiguous FP32 tensors); any other input
searches as the example's kernel does, and so does a call whose tensors the
backend declines the table's config for. Their benchmark times what TritonBench
times, a backward call through autograd without CUDA graphs that clears the
leaves' gradients first, where the host's time in the call counts. (One
difference: for layer norm the benchmark's timer drops the gradient of `x`
before its clock starts, and the entry's call drops it with the others.)
The calls at the small inputs are host-bound and read up to twice their time
for seconds at a stretch, so every call reports the median of seven readings
(`run_sweep(rounds=...)`). At the two smallest RMS norm inputs the backward of
`F.rms_norm`, which runs no Python, is faster than a call of the Helion
kernel through a Python autograd function.

`gather_gemv_cute` is such an entry for the kernel of `examples/gather_gemv.py`:
the config that a cold search selected on a B200, and another that one
selected on a GB300, for each of the four inputs of
TritonBench's gather_gemv (contiguous int8 weights of eight matrices, two 64-bit
indices, a bfloat16 vector, the data of the weights and of the vector at
16-byte boundaries), and a search for any other input. Its benchmark
times the benchmark's own tensors under CUDA graphs. Its baselines are
`torch.compile` of the eager expression, the fastest of the benchmark's
implementations, and the same example on Helion's Triton backend with the
configs of its own cold searches on the GPU that runs the benchmark (the
B200's on a B200, the GB300's on a GB300), which is faster than that at the
three larger inputs on a B200. The eager expression is not timed: it copies
the gathered matrices and converts the copy.

`int4_int8_gemm_cute` and `int4_int8_gate_up_cute` are int4 x int8 prefill
linears for RTX 50-series GPUs (sm120): the CuTe backend lowers their group-size
256 branch to its register-MMA program (INT8 `mma.sync` on TMA-fed tiles, the
nibbles unpacked four at a time in registers, ring slots released through
per-slot mbarriers). The checked-in configs are the fastest of a sweep on an RTX
5090 at M = 4096 and Helion's default at M = 1024. Each smaller group size has
one entry, Helion's default config at one shape: at group size 128, whose
sub-group loop is one trip, that is the register-MMA program; at 32 and 64 it is
Helion's default lowering, which that program does not match and which runs
slowly. Correctness is checked against the exact result, at sampled rows, within
the BF16 bound.

Both entries also have a dynamic-M variant (`int4_int8_gemm_cute_dynamic`,
`int4_int8_gate_up_cute_dynamic`): the same kernel with M a runtime size
(`static_shapes=False`; every other size and every stride specialized), whose
compiled kernel serves every M of an alignment class. At group size 256 each
weight shape has four or seven ranges of M, each with a config
(`_m_ranges_<kernel>_cuda_sm120.py`), picked on an RTX 5090 from a CUDA-graph
sweep of up to twelve configs (at each M, the configs a plan listed): per
range, the smallest worst regret (time over the best timed config's at an M of
the range), then the smallest geometric mean of it, the previous config kept
unless a config is more than 2% better on the worst, no worse on the geometric
mean, and at most 5% slower at every M (where the previous ranges split a
range into different configs, or the previous config has no time at one of
its M, the best-ranked config at most 5% slower than the previous ones takes
it, and a layout where none does is skipped); where both layouts are feasible,
seven ranges where they lower the worst or geometric-mean regret at M >= 128
by more than 5%. An RTX 5080 sweep of all
twelve configs is kept for reference, and each range's comment gives its worst
regret on both GPUs.
`int4_int8_gemm_cute/m_range_sweep.py` measures and picks them, from the sweeps
in `int4_int8_gemm_cute/m_range_sweeps/`; from the repository root,
`python pretuned_kernels/int4_int8_gemm_cute/m_range_sweep.py pick
pretuned_kernels/int4_int8_gemm_cute/m_range_sweeps/rtx5090.json --reference
pretuned_kernels/int4_int8_gemm_cute/m_range_sweeps/rtx5080.json --write`
rewrites the tables (unchanged). An unlisted weight takes the
ranges of the nearest listed one, and smaller group sizes take Helion's default
config. `python <entry>.py --dynamic` benchmarks it at M = 5 to 4096 beside the
static-M kernel (`helion_static`) and the baselines.

`bf16_kv_prefill_attention_cute` is the prefill attention of a BF16 KV cache
in the batched-sequence layout (ExecuTorch's off-graph KV cache) for RTX
50-series GPUs (sm120): a chunk of one sequence attends the keys of its
column of a `[rows, columns, H_kv, D]` pool, a ring on a sliding-window layer
and a flat history on a global one, with the segment read from a device
`seq_info` table, so one compiled kernel serves every chunk. The CuTe backend
lowers it to its whole-root BF16-KV attention plan (bf16 `mma.sync`, K/V
blocks staged through shared memory, the last position groups' keys split
across a CTA's warps). The checked-in configs are the fastest tail split of a
sweep on an RTX 5090, per layer kind, with the plan's other knobs at their
defaults. Correctness is checked against the fp32 reference within 5e-3
relative error.

`bf16_kv_prefill_attention_cute_dynamic` is the same attention with the query
length T a runtime size (`static_shapes=False`; every other size and every
stride the plan's launch bakes in specialized), whose one compiled launch serves
every T of an alignment class. Each layer kind has two ranges of T, each with a
config (`_t_ranges_bf16_kv_prefill_attention_cute_cuda_sm120.py`), picked on an
RTX 5090 (`bf16_kv_prefill_attention_cute/t_range_sweep.py` measures and picks
them from the sweeps in `t_range_sweeps/`, which keep an RTX 5080's for
reference): a range keeps its config unless its worst regret (a config's time
over the best config's at a point of the range) on the RTX 5090 is more than 2%
above another config's whose geometric mean regret there is no larger and which
is at most 5% slower there at every point; a config whose output failed the
check on either GPU is never picked. The regret of each range's config on the
RTX 5090 (worst / geometric mean) and on the RTX 5080 (geometric mean): sliding
layers 1.289 / 1.046 and 1.030 up to T = 1023, 1.050 / 1.021 and 1.004 above;
global layers 1.248 / 1.077 and 1.032, then 1.032 / 1.006 and 1.008.
`python bf16_kv_prefill_attention_cute.py --dynamic` benchmarks it at T = 256 to
4096 beside the static kernel (`helion_static`) and the baselines.

`grouped_gemm` compares Helion with the same pinned CUTLASS kernel. Required
device pointer tables are initialized before graph capture, and both
implementations are checked against the same pointer-target outputs before
timing.

`grouped_gemm_deepgemm` is separate because it follows DeepGEMM's BF16 packed-A
layout and official shape suite rather than the CUTLASS FP16 heterogeneous-M/N/K
suite. Its AOT flow searches only valid 4--7-stage `worklist_nm` schedules and
checks them against a PyTorch reference. It also reports cuBLAS on each logical
group while excluding aligned padding from the common correctness contract.
Both grouped benchmarks replay pre-captured graphs, clear L2 before every
measurement, warm the GPU before each case, and rotate/reverse implementation
order to reduce clock and ordering bias.

The model-region entries are fixed-capacity B200 examples. KDA decode ships ten
Kimi-K3 physical envelopes (B1/B2/B4/B8/B16 by TP8/H12 or TP16/H6). The perf
gate benchmarks H12 against vLLM's production CUDA fusion plus identical
projections; correctness also covers vLLM's H6 fallback. Decode sequence length
is absent from the signature, while mutable convolution/recurrent caches and
state-slot indices remain runtime data. A source-matched seven-launch PDL graph
separately measures the advantage from persistent cross-root scheduling.
Each Helion definition contains the complete computation in one generated
Triton kernel; the checked-in source does not import or assemble code from the
probe directory. Their benchmark baselines require vLLM and correctness is
checked before timing. Qwen executes the compiled `Qwen3DecoderLayer` with
vLLM's `auto` policy for attention and FP8 linears. Gemma likewise leaves MoE
dispatch on `auto`; its printed baseline name records the backend available in
the installed vLLM/FlashInfer build. The Qwen check compares final numerical
results against that production layer. When vLLM selects DeepGEMM, it also
rounds dynamic activation scales to UE8M0; the Helion kernel retains its FP32
activation scales, so the comparison is not instruction-for-instruction.

For batch-one Gemma 4 A4B on a 148-SM B200, the optional [CuTe preset](megakernels/gemma4_a4b_moe/gemma4_a4b_moe_cute.py)
uses one fixed B200 schedule. Its adjacent
[SM100 config](megakernels/gemma4_a4b_moe/_helion_aot_gemma4_a4b_moe_cute_cuda_sm100.py)
contains a single `CONFIG` dictionary that the wrapper passes to
`@helion.kernel`. The preset was measured with aligned, row-major operands,
each in its own storage. Direct calls check that contract. With `torch.compile`, Inductor checks the
preset when binding and then runs its generated wrapper. It does not repeat
the Python storage check on replay. The nine operands are read-only and the
seven results come from fresh allocations.
Its whole-kernel `fast_math=True` setting permits approximate exp, division,
tanh and rsqrt (including flush-to-zero) and relaxed BF16 MMA accumulation.
This also affects FP32 routing weights. Import `gemma4_a4b_moe_cute` directly;
the existing `gemma4_a4b_moe` kernel and its benchmark row still use Triton.

The Gemma CuTe row warms the GPU once per route. It then rotates and reverses
the order of the CuTe and Triton graph replays, clearing L2 before each
timed replay.

The kernels ported from vLLM (`vllm/kernels/helion/ops`) benchmark each fused
Helion kernel under CUDA graphs against a torch-native (unfused, eager)
reference; `silu_mul_fp8` ships an `sm90` heuristic only, the rest ship both
`sm90` and `sm100`.

`causal_conv1d` and `gdn_decode` are Pallas kernels with checked-in fixed
configurations rather than CUDA AOT heuristic files. Their module-level
`main()` functions run real-TPU JAX-export correctness checks. They are not
registered in the CUDA-only aggregate runner. The implementations and
baselines follow the Apache-licensed `vllm-project/tpu-inference` state-cache
contracts; `gdn_decode` currently targets `H=2` because larger recurrent-state
tiles exceed Helion's current aligned indirect-DMA VMEM plan.

The SM120 entries (`mxfp8_gemm_sm120`, `nvfp4_gemm_sm120`, `w4a8_gemm_sm120`,
`nvfp4_kv_attention_sm120`) are the CuTe backend's native SM120 plans for the
GEMMs and the attention of an ExecuTorch NVFP4 LLM's prefill. Each ships a
heuristic for `sm120` alone, so the nightly B200 and H100 sweeps skip them and
their device tests skip on other GPUs; run them on an RTX 50xx or RTX PRO
Blackwell GPU, for instance all four with
`python pretuned_kernels/run.py --kernels mxfp8_gemm_sm120,nvfp4_gemm_sm120,w4a8_gemm_sm120,nvfp4_kv_attention_sm120`.
Their configs come from timing every combination of each plan's knobs at
every shape on an RTX 5080. The plans' defaults were the fastest or within 2%
everywhere, so each table holds one config (the MXFP8 plan has no knob). The
attention kernel is a copy of
`helion._testing.nvfp4_kv_attention.nvfp4_kv_prefill_attention`, the source
that the plan's matcher follows, because the AOT runtime looks a kernel's
heuristic up beside the file that defines it; `test_pretuned_sm120` keeps the
two identical. The W4A8 kernel decodes its weight on every call; the baseline
decodes it once, beforehand, and keeps the decoded copy, twice the size of the
NVFP4 weight. (`helion.experimental.sm120_prepared` gives a Helion kernel the
same one-time decode.)

## Scope

Use this directory as a collection of pretuned kernels and runnable examples.
For production code, copy the relevant kernel pattern into the application.  If
the shapes or target hardware differ from the included sweep, generate and
commit an AOT heuristic for the application's target shapes and hardware.

For AOT pretuned kernels, Helion's runtime looks for
`_helion_aot_<kernel>_cuda_sm<NN>.py` next to the kernel source file (on ROCm
`_helion_aot_<kernel>_rocm_gfx<arch>.py`).  Check ROCm heuristics in under the
base arch, e.g. `rocm_gfx950`: the runtime finds that name on any GPU of the
arch, and `run.py` only counts that form; rename a generated file whose name
carries target features (`rocm_gfx950:sramecc+:xnack-`).  Helion looks for AOT
heuristic files for the current compute capability first, then falls back to
older compatible CUDA/ROCm capabilities.  For example, on `sm120`, if no `sm120`
heuristic exists, an `sm100` heuristic file can be used.

## Running benchmarks

Each kernel module (except the verify megakernels noted above) has a `main()`
that benchmarks the Helion kernel against its named reference baselines across
the included shape set:

```bash
cd pretuned_kernels/softmax
python softmax.py
```

The tensor-parallel modules (`deepseek_v3_*_tp/`, `muse_spark/`,
`qwen3_5_*_tp4/`, `glm5_3_tp4/`, `glm5_3_flash_tp4/`) run under `torchrun` on
four local GPUs (the Muse Spark layer also on eight); their module docstrings
give the command.

Run the Gemma CuTe benchmark from the repository root with
`python -m pretuned_kernels.megakernels.gemma4_a4b_moe.gemma4_a4b_moe_cute`.
For both dashboard rows, use
`python pretuned_kernels/run.py --hardware b200 --kernels gemma4_a4b_moe,gemma4_a4b_moe_cute`.
The original Triton row includes its vLLM comparison; the CuTe row compares
the two public Helion implementations on the same three routing cases.

The external grouped-GEMM references need explicit pinned checkouts:

```bash
export HELION_CUTLASS_GROUPED_GEMM_SOURCE=/path/to/CUTLASS/.../grouped_gemm.py
python -m pretuned_kernels.grouped_gemm.grouped_gemm

export HELION_DEEPGEMM_ROOT=/path/to/built/DeepGEMM
python -m pretuned_kernels.grouped_gemm_deepgemm.grouped_gemm_deepgemm
```

The modules report the required commits when either variable is missing; the
nightly workflow fetches, builds, and verifies those revisions automatically.

## Adding a heuristic for new hardware

These kernels ship pretuned heuristics for specific GPU architectures.  To add
another GPU, run the AOT autotune workflow on that hardware against the kernel;
the runner emits a new
`_helion_aot_<kernel>_<device>_<cc>.py` next to the kernel source, which
you commit alongside the existing one(s).  Helion picks the right one at
runtime based on the running GPU's compute capability (with fallback to
older compatible capabilities, e.g. `sm120` → `sm100`).

For a kernel whose `main()` benchmarks under CUDA graphs (`use_cudagraph()`
returns `True`, e.g. `scaled_mm` and the vLLM-ported ops), set
`HELION_BENCHMARK_CUDAGRAPH=1` for the autotune run so the autotuner benchmarks
candidate configs the same way — matching the deployment/benchmark timing
regime.

See the [Ahead-of-Time (AOT) Heuristic Tuning](../docs/deployment_autotuning.md#ahead-of-time-aot-heuristic-tuning)
section of `docs/deployment_autotuning.md` for the end-to-end workflow,
runner CLI, generated artifacts, and runtime fallback rules — including
a worked "Pretuning a kernel for new hardware" walkthrough.

## Launch records

Register a benchmark in `KERNELS` in [run.py](run.py) to include it in the
nightly and manual sweeps. Those sweeps time the checked-in configs against
the named baselines on GPUs with a matching heuristic. The Pretuned dashboard
tracks results over time. Registration adds no performance job to pull requests.

To check a compiler change locally, run the following from the repository root.

```bash
python scripts/pretuned_codegen.py compare --kernels softmax
python scripts/pretuned_codegen.py compare
```

The CPU comparison replays recorded launches against the merge base with
`origin/main`. A record file has one entry per distinct compilation. Each
entry stores the kernel function, argument shapes, layouts, aliasing, small
integer tables, inference mode and config. Repeated launches can share an entry.

`IDENTICAL` means the comparable launches had the same generated source
and Helion dependencies. `DIFFERENT` identifies changes in source, dependencies
or rendering. Inspect those kernels and time them on their target GPU.
`INCOMPLETE` means the comparison could not finish or no launch rendered.
Read the coverage notes for missing, partial or stale records. The CPU check
cannot verify results, speed or a fresh autotuner choice.

Record on the actual target GPU when adding a kernel or changing its module,
benchmark or heuristic. The comparison defaults to B200 records. Use
`--hardware gb300` to compare GB300 records separately.

```bash
scripts/gpu_board.py run -n 1 --purpose "record softmax" -- \
    env -u HELION_BACKEND python scripts/pretuned_codegen.py record --kernels softmax
```

`record` runs the benchmark and needs the same dependencies. It passes
`HELION_CUTLASS_GROUPED_GEMM_SOURCE` and `HELION_DEEPGEMM_ROOT` to the
worker for the external baselines. It rejects `HELION_BACKEND` and
`HELION_HEURISTIC_DIR` overrides and clears other `HELION_*` settings
from the shell to reproduce the nightly defaults. If a benchmark stops,
inspect the record for partial results before checking it in.

Only B200 and GB300 have CPU models. On those GPUs, `record` also checks
each launch on CPU. `cpu_matches_device` tells you whether the rendered
source matches what the GPU compiled. If rendering fails, `cpu_renders`
is false. Other GPUs can produce records, but `compare` cannot replay them yet.

The record tracks kernel definitions, matching heuristics, JSON binding
tables and benchmark imports from the checkout outside `helion/`. Changes
to a preset factory under `helion/` can go unnoticed because replay uses
the saved settings. Refresh the record when changing how a factory builds
its presets. The staleness check excludes the runner and recorder themselves.
`compare` also reports new heuristic files and missing records.
