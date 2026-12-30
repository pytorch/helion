"""Checkout compatibility for ExecuTorch. Wheels install the implementation here."""

from __future__ import annotations

from pretuned_kernels.sm120 import bf16_kv_attention as _impl

at_physical_pitch = _impl.at_physical_pitch
bf16_kv_attention_args = _impl.bf16_kv_attention_args
bf16_kv_attention_reference = _impl.bf16_kv_attention_reference
bf16_kv_live_rows = _impl.bf16_kv_live_rows
bf16_kv_prefill_attention = _impl.bf16_kv_prefill_attention
bf16_kv_prefill_attention_module_source = _impl.bf16_kv_prefill_attention_module_source
bf16_kv_prefill_attention_one_segment = _impl.bf16_kv_prefill_attention_one_segment
bf16_kv_varlen_attention_args = _impl.bf16_kv_varlen_attention_args
bf16_kv_varlen_attention_reference = _impl.bf16_kv_varlen_attention_reference
bf16_kv_varlen_prefill_attention = _impl.bf16_kv_varlen_prefill_attention
bf16_kv_varlen_prefill_attention_one_segment = (
    _impl.bf16_kv_varlen_prefill_attention_one_segment
)
seq_info_columns = _impl.seq_info_columns
varlen_arguments = _impl.varlen_arguments
