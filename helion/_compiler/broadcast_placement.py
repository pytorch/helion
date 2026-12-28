from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from .compile_environment import CompileEnvironment

    Shape = Sequence[int | torch.SymInt]


def broadcast_positions(
    env: CompileEnvironment, operand_shape: Shape, result_shape: Shape
) -> list[int]:
    """The result dim that each dim of a lower-rank pointwise operand meets.

    Torch's broadcasting where it fits: the operand meets the result's last
    dims, each of them the operand's dim or a dim of one. An operand it does
    not fit meets, dim by dim, the first unused result dim that is the same
    dim, or else the last unused one.
    """
    offset = len(result_shape) - len(operand_shape)
    aligned = [offset + dim for dim in range(len(operand_shape))]
    if all(
        env.known_equal(size, 1) or _same_dim(env, size, result_shape[position])
        for size, position in zip(operand_shape, aligned, strict=True)
    ):
        return aligned
    matched: list[int] = []
    for size in operand_shape:
        unused = [p for p in range(len(result_shape)) if p not in matched]
        matched.append(
            next(
                (p for p in unused if _same_dim(env, size, result_shape[p])),
                unused[-1],
            )
        )
    return sorted(matched)


def _same_dim(
    env: CompileEnvironment, size: int | torch.SymInt, result_size: int | torch.SymInt
) -> bool:
    """Whether ``size`` is the dim ``result_size``: the same block, or no block
    and an equal size."""
    block = _canonical_block(env, size)
    if block is not None:
        return block == _canonical_block(env, result_size)
    return _canonical_block(env, result_size) is None and env.known_equal(
        size, result_size
    )


def _canonical_block(env: CompileEnvironment, size: int | torch.SymInt) -> int | None:
    block_id = env.resolve_block_id(size)
    return None if block_id is None else env.canonical_block_id(block_id)
