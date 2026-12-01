"""Unified entrypoints for NVIDIA Triton fused kernels with graceful availability checks."""

from __future__ import annotations

try:
    import torch
    import triton  # noqa: F401

    _HAS_CUDA_TRITON = bool(torch.cuda.is_available())
except Exception:  # pragma: no cover
    _HAS_CUDA_TRITON = False


def is_triton_cuda_available() -> bool:
    """Return True iff PyTorch CUDA + Triton are installed and a CUDA GPU is present."""
    return _HAS_CUDA_TRITON


if _HAS_CUDA_TRITON:
    from triton_kernels.gqa_decode_int8_kv import triton_gqa_decode_int8_kv
    from triton_kernels.rmsnorm_rope_kv_quant import triton_rmsnorm_rope_kv_quant
    from triton_kernels.w4a16_swiglu_gemv import triton_w4a16_gemv, triton_w4a16_swiglu_gemv
else:
    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("NVIDIA CUDA + Triton backend is unavailable on this host.")

    triton_rmsnorm_rope_kv_quant = _unavailable  # type: ignore
    triton_gqa_decode_int8_kv = _unavailable  # type: ignore
    triton_w4a16_swiglu_gemv = _unavailable  # type: ignore
    triton_w4a16_gemv = _unavailable  # type: ignore
