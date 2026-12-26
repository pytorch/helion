from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..compile_environment import BlockSizeInfo
    from ..compile_environment import CompileEnvironment
    from .dot_subtiling import DotPairFact


@dataclasses.dataclass
class TritonEnvState:
    """Per-CompileEnvironment state owned by TritonBackend."""

    dot_pair_facts: list[DotPairFact] = dataclasses.field(default_factory=list)
    dot_subtile_rdims: dict[int, BlockSizeInfo] = dataclasses.field(
        default_factory=dict
    )
    dot_subtile_reserved_rdim_ids: set[int] = dataclasses.field(default_factory=set)


def triton_env_state(env: CompileEnvironment) -> TritonEnvState:
    """Return the typed TritonEnvState stored on ``env``."""
    state = env.backend_state
    assert isinstance(state, TritonEnvState)
    return state
