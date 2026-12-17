# Config-model study (helion.inductor on CuTe)

Can a model trained on past searches choose a kernel's config without
timing it? These scripts measure that on the kernels `helion.inductor`
generates for [better-benchmark](https://github.com/eellison/better-benchmark)
repros (`BETTER_BENCHMARK_ROOT`, default `../better-benchmark` next to this
repository), with the config model of `helion/autotuner/config_model/`.

## Scripts

- `split.py`: a deterministic train / val / test split of better-benchmark's
  (repro, shape) points, every shape of a repro in one split, tiers by the
  number of reductions (pointwise, 1, 2, 3+), each tier's points shared
  68 / 17 / 15 % among the splits. Writes `split.json`.
- `run_point.py`: compile one point with `helion.inductor` at an autotune
  effort, with cold Inductor and Helion caches, and record the first call's
  time, the graph's time, stock Inductor's time and each kernel's config.
  `--seed0` uses each kernel's first compiler seed as its default at effort
  none; `--log-details` records the kernels' features with their searches,
  the training data.
- `recover_features.py`: recompute the kernel features of logged searches
  on CPU (each record's kernel source, bound with the layouts of its Helion
  cache key), for logs written with an older `FEATURES_VERSION`. Writes an
  `autotune_v<N>` log base beside the original, which `offline_eval.py`
  prefers.
- `offline_eval.py`: leave one kernel out: train on the others' logged
  searches and rank the held-out kernel's logged configs. `--save` keeps
  a model trained on all kernels but `--only`'s.
- `online_eval.py`: compile a point with each kernel's config chosen by a
  config model (`helion.inductor.config.config_model`: `--model builtin` or
  a model's JSON file; `--top-k 0`: no kernel timed; `--top-k K`: the
  fastest of the model's best K) and time the graph.

Run the GPU scripts under `scripts/gpu_board.py run -n 1 -- ...`, from a
worktree that nothing edits: each script imports the checkout it is in.

## Results

GB300 (sm_103, 152 SMs), December 2026. Training data: quick searches
(`run_point.py --effort quick --log-details`) of one shape of each of the
58 train-split repros with reductions; 57 finished (one search ran past
30 minutes), 10,036 timed configs.

Leave one kernel out (`offline_eval.py`), slowdown of the chosen config
over the fastest logged one, geometric mean over the 57 kernels:

| ranking | first choice | fastest of top 5 | Spearman rho | first choice > 2x |
|---|---|---|---|---|
| gradient-boosted trees (`--kind gbt`) | 1.19x | 1.07x | 0.50 | 3 / 57 |
| one decision tree (`--kind tree`) | 1.79x | 1.24x | 0.21 | 19 / 57 |
| the search's first timed config | 3.46x | | | |

End to end, the layernorm `var_mean_f7906a6c6957`, models trained on the
other 56 kernels, cold caches, the search run in the compiling process
(`online_eval.py` registered ConfigModelSearch itself then; it now goes
through `helion.inductor.config.config_model` and helion.inductor's tuner
process):

| config | graph time | first call |
|---|---|---|
| effort none | 2.465 ms | 4.3 s |
| quick search | 0.334 ms | 160.2 s |
| gradient-boosted trees, untimed (`--top-k 0`) | 0.337 ms | 14.6 s |
| gradient-boosted trees, fastest of 5 (`--top-k 5`) | 0.336 ms | 24.4 s |
| one decision tree, untimed | 0.337 ms | 7.2 s |

Helion's own model (`helion/autotuner/config_model/models/cute.json`, the
gradient-boosted trees above) through `online_eval.py --model builtin`, in
helion.inductor's tuner process, whose start adds about 7 s to the first
call:

| config | graph time | first call |
|---|---|---|
| builtin, untimed (`--top-k 0`) | 0.337 ms | 21.8 s |
| builtin, fastest of 5 (`--top-k 5`) | 0.335 ms | 38.8 s |
