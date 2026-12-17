# Config models Helion ships

One file per backend, `<backend>.json`, written by
`helion.autotuner.config_model.model.ConfigModel.save`: a tree ensemble
(JSON data, no code) that scores a kernel's configs from features of the
kernel and the config. `Settings.autotune_config_model = "builtin"` (or
`helion.inductor.config.config_model = "builtin"`) chooses configs with the
kernel's backend's file; `helion.autotuner.config_model.shipped` reads it.

A file's `training` record says what it was trained on. Retrain it when
`FEATURES_VERSION` changes: Helion refuses a model of another features
version, and `test/test_cute_config_model.py` checks the shipped ones.

## cute.json

An example model, not yet a tuned one: gradient-boosted trees (300 trees
of up to 31 leaves) trained on the quick searches of 56 better-benchmark
train-split repros with reductions on a GB300, with `var_mean_f7906a6c6957`
held out. Written by

    python benchmarks/cute/config_model/train.py RUNS_DIR \
        --out helion/autotuner/config_model/models/cute.json \
        --exclude var_mean_f7906a6c6957 --note "..."

over the searches `benchmarks/cute/config_model/README.md` describes,
where its results are. It has seen reductions and normalizations only, on
one GPU; for other kernels its choices are guesses.
