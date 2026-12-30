"""Unified entrypoints for Frontier NVIDIA Triton decode kernels with graceful availability checks."""

from __future__ import annotations

try:
    import torch
    import triton  # noqa: F401

    _HAS_CUDA_TRITON = bool(torch.cuda.is_available())
except Exception:  # pragma: no cover
    _HAS_CUDA_TRITON = False


def is_frontier_triton_available() -> bool:
    """Return True iff PyTorch CUDA + Triton are installed and a CUDA GPU is present."""
    return _HAS_CUDA_TRITON


if _HAS_CUDA_TRITON:
    from triton_kernels.frontier_decode import (
        triton_gqa_decode_fp8_e4m3_kv,
        triton_gqa_decode_int4_kv,
        triton_mla_absorbed_decode,
        triton_mxfp4_gemv,
        triton_paged_gqa_decode_fp16,
        triton_paged_gqa_decode_int8,
        triton_w4a16_frontier_gemv,
    )
else:
    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("NVIDIA CUDA + Triton frontier backend is unavailable on this host.")

    triton_mla_absorbed_decode = _unavailable  # type: ignore
    triton_gqa_decode_int4_kv = _unavailable  # type: ignore
    triton_gqa_decode_fp8_e4m3_kv = _unavailable  # type: ignore
    triton_paged_gqa_decode_fp16 = _unavailable  # type: ignore
    triton_paged_gqa_decode_int8 = _unavailable  # type: ignore
    triton_mxfp4_gemv = _unavailable  # type: ignore
    triton_w4a16_frontier_gemv = _unavailable  # type: ignore
