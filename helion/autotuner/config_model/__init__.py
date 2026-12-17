"""Choosing configs from program features instead of timing them.

- ``features``: the facts of a kernel, and of a config for it, as named numbers.
- ``dataset``: the timed configs of logged searches, as training data.
- ``model``: ``ConfigModel``, which predicts a config's slowdown over the
  kernel's best from features alone.
- ``search``: ``rank_configs``, a search of a kernel's config space against a
  model, without running any config, and ``ConfigModelSearch``, the autotuner
  that times the model's best few (or none).
- ``shipped``: the models Helion ships, one per backend at most, and the
  model a kernel's ``autotune_config_model`` setting names.
"""
