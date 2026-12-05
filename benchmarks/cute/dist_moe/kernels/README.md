# Dist-MoE kernels

The Helion kernels of [Dist-MoE](https://github.com/meta-pytorch/dist_moe)'s
expert-parallel MoE layer (two ranks, CuTe backend), as its benchmark cells ran
them: routing and peer movers, the BF16 grouped projections and SwiGLU /
SiTU-GLU gates, and the MXFP8 and NVFP4 block-scaled projections, quantizers
and gates, for inference and training.

## What is here

- `helion_*.py`: the 59 kernels that Dist-MoE's 330 benchmark cells reach,
  with the helpers they use. Each function is byte-identical to the one in
  Dist-MoE's file of the same name, docstrings included (they can name
  Dist-MoE functions that are not copied), with one exception below; kernels
  no benchmark cell reaches, and the host code that launches the kernels
  (Dist-MoE's `dist_moe/_helion_*.py`), are not copied.
- 53 of the kernels carry their `@helion.kernel` decorator and declared
  configuration here. Six are plain functions whose decorating factories in
  Dist-MoE were not copied: `_gather_project`, `_gather_project_gated` and
  `_gather_project_gated_arena` (`helion_bf16_gather_project.py`),
  `_project_placed` and `_weight_gradient_rows_arena` (`helion_grouped.py`),
  and `_mxfp8_gathered_gated_rows` (`helion_mxfp8_gathered.py`). Their
  configuration, settings and config overrides are the ones the test table
  records for them. For all 59, the table records those of the binding a
  cell ran, which can differ from a declared one (a stored search result, or
  Dist-MoE wrapping the function with other settings).
- `../formats.py`: the four activation coefficients the kernels read from
  Dist-MoE's `dist_moe/formats.py`.
- `test/test_cute_dist_moe_kernels.py` checks every kernel's source hash and
  binds and renders each kernel on the CPU with the configuration and argument
  facts of one binding the cells ran (`test/data/cute_dist_moe_kernels.json`),
  three of them (the gather-and-project kernels) at 256 rows instead of
  24,576; their `shrunk` field lists the changes. Four configurations need Helion changes that land after this directory, and
  their renders are expected to fail with `InvalidConfig` until then: the M,N
  worklist panel of "[cutedsl] Let a program into callers' tensors name an
  M,N panel behind the guard" (`_gather_project`, `_gather_project_gated`,
  `_gather_project_gated_arena`) and `cute_masked_packets` of "[cutedsl]
  Condition each lane's packet on its own mask" (`_replay_gate_and_publish`).

The kernels were measured with Dist-MoE commit `cea504191cec` (a branch, not
yet in Dist-MoE's repository) and a Helion tree that held the compiler
changes of the pull requests this directory lands with, the two named above
among them. The description of the pull request that added these files says
how they were measured.

The one function that differs from Dist-MoE's is the host helper
`_spread_step` (`helion_mxfp8_batched.py`): where `| 1` rounds an even cap
up past its int32 bound (above about 60,000 rows), it steps back below it.
For every row count the cells ran, it returns the step the measured tree
returned.

## Identity with the measured kernels

On a Helion tree that held the two changes named above, every binding the
benchmark cells ran (332 bindings, 407 captured calls), bound from these files
with its captured arguments and configuration, generates the code the Dist-MoE
files generate, after these normalizations (before those changes land, the
bindings of the four configurations above are refused instead):

- the source module's import path (`import dist_moe.kernels.<module> as
  _source_module` becomes `import benchmarks.cute.dist_moe.kernels.<module>
  as _source_module`);
- source line numbers, which moved where unreached code was removed: in the
  `src[<file>.py:N]` comments, and as the line argument a device assertion
  passes to `__assertfail`. Every number is the original's image under the
  pruning's line map;
- the digest of an embedded kernel source (`_helion_cute_source_hash`), each
  checked to be the sha256 of its own embedded string, the string itself
  compared under the two normalizations above.

The assertion line is the one place where the device code differs from the
measured binary: in `rank_layout_bf16_checked` and `layout_chunks` it
differs by the source line an assertion failure reports (for example 223
becomes 129 in `helion_routing.py`), and by nothing else.

`../nvfp4_projections.py` and `../layout_kernel.py` hold older versions of
`_nvfp4_g8_batched_gate`, `_nvfp4_batched_peer_rows` and `layout_chunks`,
taken from an earlier Dist-MoE commit and used by `../bench.py`,
`../nvfp4_projections.md` and `test/test_cute_dist_moe_nvfp4_projections.py`.
The note records the projections' searched configurations and historical
binaries (and nothing for `layout_kernel.py`); both files are left as they
are.

## Running them end to end

End-to-end numbers need Dist-MoE itself: its benchmark harness
(`benchmarks/routed_experts.py`), the host code that sizes buffers, plans
routes and launches these kernels across two ranks, and the native CuTe
kernels it compares against. None of that is in this directory; the files
here bind and render on their own (`import
benchmarks.cute.dist_moe.kernels.<module>` needs only Helion and PyTorch).

## Tuning entries

Dist-MoE's tuning store keys each binding by the kernel's module path, its
function's source hash (`inspect.getsource`), the settings and the argument
facts. Bound from here, the module path is
`benchmarks.cute.dist_moe.kernels.<module>`, so the keys differ. Moving these
files back into Dist-MoE as `dist_moe.kernels.<module>`, with the function
text unchanged, keeps the binding keys: that is why the files are excluded
from formatting and annotation lints. It does not by itself keep the store's
entries usable: the store also records the git tree of the `dist_moe`
package and checks each winner's generated-source hash, and both change with
the pruned files (the line numbers above).

## License

BSD 3-Clause, Copyright (c) Meta Platforms, Inc. and affiliates; see
`../LICENSE.dist-moe`.
