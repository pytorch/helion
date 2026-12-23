"""Graph passes helion.inductor adds to Inductor's, for cuda_backend "helion":
explicit_casts.py marks downcasts on the joint FX graph. post_grad.py
holds the passes Inductor runs (HelionPostGradPrePass before its pattern
passes, HelionPostGradPass after its post-grad passes), and each pattern family
they apply has a module of its own (cat_reductions.py, online_softmax.py)."""

from __future__ import annotations
