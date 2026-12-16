# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in this directory.

"""SwiGLU and SiTU-GLU coefficient defaults the kernels specialize on.

The part of Dist-MoE's ``dist_moe/formats.py`` that the kernels in
``kernels/`` read; its block-scaled format enums and lookups are not copied.
"""

from __future__ import annotations

# GPT-OSS clamped SwiGLU defaults. Shared by the BF16 and block-scaled
# launchers so both specialize on the same values.
SWIGLU_CLAMP_ALPHA_DEFAULT = 1.702
SWIGLU_CLAMP_LIMIT_DEFAULT = 7.0

# SiTU-GLU defaults. Shared by the public configuration and activation kernels
# so forward, backward, and recomputation specialize on identical values.
SITU_GLU_GATE_BETA_DEFAULT = 4.0
SITU_GLU_UP_BETA_DEFAULT = 25.0
