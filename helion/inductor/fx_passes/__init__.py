"""Graph passes helion.inductor adds to Inductor's, for cuda_backend "helion":
rewrites of the post-grad FX graph that run before lowering. post_grad.py
holds the passes Inductor runs (HelionPostGradPrePass before its pattern
passes, HelionPostGradPass after its post-grad passes), and each pattern family
they apply has a module of its own (cat_reductions.py, index_puts.py,
online_softmax.py).
explicit_casts.py acts from tracing to lowering."""

from __future__ import annotations
