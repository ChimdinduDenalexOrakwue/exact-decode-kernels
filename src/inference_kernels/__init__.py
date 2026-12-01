"""Fused AI Inference Kernels (Triton/CUDA & Apple Metal)."""

from __future__ import annotations

from inference_kernels.reference import (
    dequant_w4a16_groupwise_np,
    pack_w4a16_groupwise,
    ref_gqa_decode_int8_kv_np,
    ref_rmsnorm_rope_kv_quant_np,
    ref_w4a16_gemv_np,
    ref_w4a16_swiglu_gemv_np,
)
from inference_kernels.roofline import (
    HardwareSpec,
    KNOWN_HARDWARE_SPECS,
    bytes_gqa_decode_int8_kv,
    bytes_rmsnorm_rope_kv_quant,
    bytes_w4a16_swiglu_gemv,
    resolve_hardware_spec,
    summarize_latencies_ms,
)

__all__ = [
    "HardwareSpec",
    "KNOWN_HARDWARE_SPECS",
    "bytes_gqa_decode_int8_kv",
    "bytes_rmsnorm_rope_kv_quant",
    "bytes_w4a16_swiglu_gemv",
    "dequant_w4a16_groupwise_np",
    "pack_w4a16_groupwise",
    "ref_gqa_decode_int8_kv_np",
    "ref_rmsnorm_rope_kv_quant_np",
    "ref_w4a16_gemv_np",
    "ref_w4a16_swiglu_gemv_np",
    "resolve_hardware_spec",
    "summarize_latencies_ms",
]
