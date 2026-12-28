"""Checkout compatibility for ExecuTorch. Wheels install the implementation here."""

from __future__ import annotations

from pretuned_kernels.sm120 import nvfp4_pool_attention as _impl

BLOCK = _impl.BLOCK
decode_nvfp4_pool_rows = _impl.decode_nvfp4_pool_rows
e2m1_value = _impl.e2m1_value
nvfp4_pool_attention_args = _impl.nvfp4_pool_attention_args
nvfp4_pool_attention_reference = _impl.nvfp4_pool_attention_reference
nvfp4_pool_prefill_attention = _impl.nvfp4_pool_prefill_attention
nvfp4_pool_prefill_attention_module_source = (
    _impl.nvfp4_pool_prefill_attention_module_source
)
nvfp4_pool_varlen_prefill_attention = _impl.nvfp4_pool_varlen_prefill_attention
nvfp4_tile = _impl.nvfp4_tile
quantize_nvfp4_pool_rows = _impl.quantize_nvfp4_pool_rows
