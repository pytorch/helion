# Dist-MoE kernels

The Helion kernels of [Dist-MoE](https://github.com/meta-pytorch/dist_moe)'s
expert-parallel MoE layer (two ranks, CuTe backend), as its benchmark cells ran
them: routing and peer movers, the BF16 grouped projections and SwiGLU /
SiTU-GLU gates, and the MXFP8 and NVFP4 block-scaled projections, quantizers
and gates, for inference and training.

The Helion wheel exposes expert operations through `helion.dist_moe`. The
kernel sources and their GB300 presets live side by side in this checkout.
For a row-grouped BF16 projection, pass one matrix per expert and the row
offsets that delimit each expert's input.

```python
from helion.dist_moe import grouped_bf16_gemm

grouped_bf16_gemm(rows, expert_weights, expert_offsets, out=out)
```

Helion applies the saved compiler settings and config when the device and
operand layouts match. On a miss, the grouped projection uses its two-CTA schedule when it is eligible
and a portable CuTe configuration for other shapes. Integrations that construct a particular low-level Helion
kernel can use `helion.dist_moe.kernels.run_kernel(kernel, *args)` for the
same dispatch.

## What is here

- The original 330 benchmark cells reached 59 kernels in `helion_*.py`.
  These functions and their helpers were copied from the corresponding
  Dist-MoE files, including their docstrings. The source comparison below
  describes the routing and helper corrections and the packaging changes.
  Helion subsequently added G8 W13 projections that read prepared activation
  factors and a setup kernel that computes ordinary or clamped SwiGLU gate
  factors. Dist-MoE calls these operations through the installed provider.
- Of the original kernels, 53 carry their `@helion.kernel` decorator and declared
  configuration here. Six are plain functions whose decorating factories in
  Dist-MoE were not copied: `_gather_project`, `_gather_project_gated` and
  `_gather_project_gated_arena` (`helion_bf16_gather_project.py`),
  `_project_placed` and `_weight_gradient_rows_arena` (`helion_grouped.py`),
  and `_mxfp8_gathered_gated_rows` (`helion_mxfp8_gathered.py`). Their
  configuration, settings and config overrides are the ones the test table
  records for them. The table records the settings and config of the binding a
  cell ran, which can differ from a declared one (a stored search result, or
  Dist-MoE wrapping the function with other settings).
- `../formats.py`: the four activation coefficients the kernels read from
  Dist-MoE's `dist_moe/formats.py`.
- `test/test_cute_dist_moe_kernels.py` checks each recorded kernel's source
  hash and renders it on the CPU with the configuration and argument
  facts of one binding the cells ran (`test/data/cute_dist_moe_kernels.json`),
  three of them (the gather-and-project kernels) at 256 rows instead of
  24,576. Their `shrunk` fields list the changes. The SwiGLU factor setup
  uses a fixed 256-element tile. A separate CPU bind covers both activation
  modes. `test/test_cute_batched_mxfp8_cuda.py` compares the table with the
  direct device gate and checks clamped NaN encodings separately.

Clamped SwiGLU follows Dist-MoE's two backward masks. The gate gradient
is zero only above the upper limit. The up gradient is active between
the limits, including both endpoints. A NaN gate propagates to both
active gradients. A NaN up operand propagates to the active gate gradient
and has zero up gradient. MXFP8 marks the affected 32-value blocks with
scale code 255.

The measurements for the original 59 kernels used Dist-MoE commit
`cea504191cec` on a branch that was
unpublished when these files were added. The Helion tree used for timing
included the compiler changes for these kernels. The original pull request
records the measurement procedure. [PR #5056](https://github.com/pytorch/helion/pull/5056)

The original source comparison found one change to the host helper
`_spread_step` in `helion_mxfp8_batched.py`. Where `| 1` rounds an even cap
up past its int32 bound (above about 60,000 rows), the helper steps back below it.
For every row count the cells ran, it returns the step the measured tree
returned.

The SiTU table setup subsequently changed `_activation_terms` in
`helion_blockscaled_activation.py`. For `gate_beta=4`, an explicit fused
multiply-add rounds `1 + tanh(x / 4)²` once, as in the native SiTU gate and
direct G8 W13. With implicit FP contraction disabled, rounding the product
separately can change the quantized payload and scale.

The unpadded BF16 router and the chunked router count experts in packed
words. Their inner compile-time loop uses a fixed upper bound, and the
last word visits only the remaining experts. When there are more than eight
local experts, `place_chunks_with_layout` ranks slots in a separate scan
for each group of eight. Both router docstrings describe the current
implementation, including when `bf16_peer_offsets_checked` issues its
device assertion. The captured shapes retain their original launch code.

At exactly 128 chunks, `snapshot_chunks` uses a 2 × 64 grid. A grid
axis of size 128 makes it ambiguous which axis owns the 128-lane
reduction. The original split by rank left a 1 × 128 grid on one rank.
The linear chunk order is unchanged.

## Identity with the measured kernels

The source comparison used a Helion tree with grouped M,N worklist panels
and per-lane masked packets before those features landed. At the time of the initial capture, all 332 bindings that the
benchmark cells ran (407 captured calls) generated the same
code as the Dist-MoE files at the captured arguments and configurations.
The comparison accounted for the source differences below.

- the source module's import path (`import dist_moe.kernels.<module> as
  _source_module` becomes `import helion.dist_moe.kernels.<module>
  as _source_module`);
- source line numbers, which moved where unreached code was removed: in the
  `src[<file>.py:N]` comments, and as the line argument a device assertion
  passes to `__assertfail`. Every number is the original's image under the
  pruning's line map;
- the digest of an embedded kernel source (`_helion_cute_source_hash`), each
  checked to be the sha256 of its own embedded string, the string itself
  compared under the two normalizations above.

In that original comparison, only the assertion line differed in the
measured binary: in `rank_layout_bf16_checked` and `layout_chunks` it
differs by the source line an assertion failure reports (for example 223
becomes 129 in `helion_routing.py`), and by nothing else.

`benchmarks/cute/dist_moe/nvfp4_projections.py` and `benchmarks/cute/dist_moe/layout_kernel.py` hold older versions of
`_nvfp4_g8_batched_gate`, `_nvfp4_batched_peer_rows` and `layout_chunks`,
taken from an earlier Dist-MoE commit and used by `benchmarks/cute/dist_moe/bench.py`,
`benchmarks/cute/dist_moe/nvfp4_projections.md` and `test/test_cute_dist_moe_nvfp4_projections.py`.
The note records the projections' searched configurations and historical
binaries. The benchmark and packaged W13 now both propagate NaNs through
clamped SwiGLU. The configurations and launch geometry are unchanged.

## Running them end to end

End-to-end numbers need Dist-MoE itself: its benchmark harness
(`benchmarks/routed_experts.py`), the host code that sizes buffers, plans
routes and launches these kernels across two ranks, and the native CuTe
kernels it compares against. None of that is in this directory; the files
here bind and render on their own (`import
helion.dist_moe.kernels.<module>` needs only Helion and PyTorch).

## Tuning entries

Dist-MoE's tuning store keys each binding by the kernel's module path, its
function's source hash (`inspect.getsource`), the settings and the argument
facts. The packaged kernel uses `helion.dist_moe.kernels.<module>`,
so loading a function from the packaged module yields a different key.
The original module path and function text reproduce the historical key.
The tables use the corrected function text with the original settings
and argument facts for six BF16 peer-router bindings, eight padded
chunk-placement bindings and two `snapshot_chunks` bindings. The
generated CuTe device functions and launch geometry match the originals
for all 16 routing configurations. A matching key alone does not make the original store's
entries usable: the store also records the git tree of the `dist_moe`
package and checks each winner's generated-source hash, and both change with
the pruned files (the line numbers above).

## License

BSD 3-Clause, Copyright (c) Meta Platforms, Inc. and affiliates; see
`../LICENSE.dist-moe`.
