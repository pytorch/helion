"""Single-token rank-1 kernels and inputs shared by codegen tests."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

_LOG2_E = 1.4426950408889634


def _rank1_body(
    packed: torch.Tensor,
    gate_input: torch.Tensor,
    beta_input: torch.Tensor,
    log_a: torch.Tensor,
    gate_bias: torch.Tensor,
    query_scale: float,
    decay_bound: float,
    state_pool: torch.Tensor,
    result: torch.Tensor,
    slots: torch.Tensor,
    epsilon: hl.constexpr,
    subtract_projection: hl.constexpr,
    norm_alpha: hl.constexpr,
    narrow_state_index: hl.constexpr,
) -> torch.Tensor:
    batch = packed.size(0)
    value_heads = hl.specialize(state_pool.size(-3))
    value_width = hl.specialize(state_pool.size(-2))
    key_width = hl.specialize(state_pool.size(-1))
    query_heads = hl.specialize(
        (packed.size(1) - value_heads * value_width) // (2 * key_width)
    )
    heads_per_query = value_heads // query_heads
    hl.specialize(
        (
            packed.stride(0),
            packed.stride(1),
            gate_input.stride(0),
            gate_input.stride(1),
            beta_input.stride(0),
            beta_input.stride(1),
            log_a.stride(0),
            gate_bias.stride(0),
            state_pool.stride(0),
            state_pool.stride(1),
            state_pool.stride(2),
            state_pool.stride(3),
            result.stride(0),
            result.stride(1),
            result.stride(2),
            result.stride(3),
            slots.stride(0),
        )
    )
    block_v = hl.register_block_size(1, value_width)
    for tile_batch, tile_head, tile_value in hl.tile(
        [batch, value_heads, value_width], block_size=[1, 1, block_v]
    ):
        key_offset = hl.arange(key_width)
        batch_id = tile_batch.id
        value_head = tile_head.id
        query_head = value_head // heads_per_query
        if narrow_state_index:
            state_index = slots[batch_id].int().long()
        else:
            state_index = slots[batch_id].long()
        if state_index < 0:
            result[batch_id, 0, value_head, tile_value] = 0.0
        else:
            query_offset = query_head * key_width + key_offset
            key_input_offset = (
                query_heads * key_width + query_head * key_width + key_offset
            )
            value_offset = (
                2 * query_heads * key_width
                + value_head * value_width
                + tile_value.index
            )
            gate = gate_input[batch_id, value_head * key_width + key_offset].float()
            gate = gate + gate_bias[value_head * key_width + key_offset]
            a_value = torch.exp2(log_a[value_head].float() * _LOG2_E)
            decay = torch.exp2(decay_bound * torch.sigmoid(a_value * gate) * _LOG2_E)
            beta = torch.sigmoid(beta_input[batch_id, value_head].float())
            state = state_pool[
                state_index, value_head, tile_value.index, key_offset
            ].float()
            state = state * decay[None, :]
            key = packed[batch_id, key_input_offset].float()
            # pyrefly: ignore [unsupported-operation]
            key_norm = (key * key).sum()
            if norm_alpha == 1:
                key_norm = key_norm + epsilon  # pyrefly: ignore [unsupported-operation]
            else:
                key_norm = torch.add(  # pyrefly: ignore [no-matching-overload]
                    key_norm, epsilon, alpha=norm_alpha
                )
            key = key * torch.rsqrt(key_norm)
            value = packed[batch_id, value_offset].float()
            projection = (state * key[None, :]).sum(-1)
            if subtract_projection:
                residual = value - projection
            else:
                residual = value + projection
            residual = residual * beta
            state = state + residual[:, None] * key[None, :]
            query = packed[batch_id, query_offset].float()
            # pyrefly: ignore [unsupported-operation]
            query_norm = (query * query).sum()
            if norm_alpha == 1:
                query_norm = query_norm + epsilon  # pyrefly: ignore [unsupported-operation]
            else:
                query_norm = torch.add(  # pyrefly: ignore [no-matching-overload]
                    query_norm, epsilon, alpha=norm_alpha
                )
            query = query * torch.rsqrt(query_norm)
            query = query * query_scale
            result[batch_id, 0, value_head, tile_value] = (
                (state * query[None, :]).sum(-1).to(result.dtype)
            )
            state_pool[state_index, value_head, tile_value.index, key_offset] = state
    return result


fast_single_rank1 = helion.kernel(
    _rank1_body,
    backend="cute",
    static_shapes=False,
    fast_math=True,
)
precise_single_rank1 = helion.kernel(
    _rank1_body,
    backend="cute",
    static_shapes=False,
    fast_math=False,
)


def single_rank1_inputs(
    value_width: int = 128,
    slot_dtype: torch.dtype = torch.int32,
    batch_size: int = 1,
    value_heads: int = 12,
    query_heads: int | None = None,
) -> tuple[object, ...]:
    query_heads = value_heads if query_heads is None else query_heads
    packed_width = 2 * query_heads * 128 + value_heads * value_width
    packed_stride = max(6144, packed_width)
    state_slot_width = value_heads * value_width * 128
    return (
        torch.empty_strided(
            (batch_size, packed_width), (packed_stride, 1), dtype=torch.bfloat16
        ),
        torch.empty((batch_size, value_heads * 128), dtype=torch.bfloat16),
        torch.empty((batch_size, value_heads), dtype=torch.bfloat16),
        torch.empty((value_heads,), dtype=torch.float32),
        torch.empty((value_heads * 128,), dtype=torch.float32),
        128**-0.5,
        -5.0,
        torch.empty_strided(
            (2, value_heads, value_width, 128),
            (state_slot_width + 256, value_width * 128, 128, 1),
            dtype=torch.bfloat16,
        ),
        torch.empty((batch_size, 1, value_heads, value_width), dtype=torch.bfloat16),
        torch.empty((batch_size,), dtype=slot_dtype),
    )


def single_rank1_config(
    block_v: int = 16,
    num_warps: int = 8,
    num_threads: list[int] | None = None,
) -> helion.Config:
    return helion.Config(
        block_sizes=[block_v],
        num_threads=num_threads,
        num_warps=num_warps,
        num_stages=1,
        indexing="pointer",
        pid_type="flat",
    )
