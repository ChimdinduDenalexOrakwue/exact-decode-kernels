"""Python ctypes interface to the compiled Apple Metal fused inference kernels.

Automatically builds `shaders.metallib` and `libmetal_kernels.dylib` if missing
on macOS, and exposes both execution APIs (for parity verification) and
cold-cache GPU-timestamped benchmarking APIs (with 128 MiB SLC flush).
"""

from __future__ import annotations

import ctypes
import math
import platform
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_METAL_DIR = Path(__file__).resolve().parents[2] / "metal_kernels"
_METALLIB_PATH = _METAL_DIR / "shaders.metallib"
_DYLIB_PATH = _METAL_DIR / "libmetal_kernels.dylib"
_BUILD_SCRIPT = _METAL_DIR / "build_metal.sh"

_LIB: Optional[ctypes.CDLL] = None


def is_metal_available() -> bool:
    """Return True if running on macOS arm64/x86_64 with compiled or buildable Metal kernels."""
    if platform.system() != "Darwin":
        return False
    try:
        _get_lib()
        return True
    except Exception:
        return False


def _ensure_built() -> None:
    if _METALLIB_PATH.exists() and _DYLIB_PATH.exists():
        # Rebuild if source files are newer than compiled artifacts
        src_mtime = max(
            (_METAL_DIR / "shaders.metal").stat().st_mtime,
            (_METAL_DIR / "metal_runtime.mm").stat().st_mtime,
        )
        bin_mtime = min(_METALLIB_PATH.stat().st_mtime, _DYLIB_PATH.stat().st_mtime)
        if bin_mtime >= src_mtime:
            return
    if not _BUILD_SCRIPT.exists():
        raise RuntimeError(f"Metal build script not found at {_BUILD_SCRIPT}")
    subprocess.run(["bash", str(_BUILD_SCRIPT)], check=True, cwd=str(_METAL_DIR))


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if platform.system() != "Darwin":
        raise RuntimeError("Apple Metal backend is only available on macOS.")
    _ensure_built()
    lib = ctypes.CDLL(str(_DYLIB_PATH))

    lib.metal_init.argtypes = [ctypes.c_char_p]
    lib.metal_init.restype = ctypes.c_int

    lib.metal_device_name.argtypes = []
    lib.metal_device_name.restype = ctypes.c_char_p

    lib.metal_recommended_max_working_set_bytes.argtypes = []
    lib.metal_recommended_max_working_set_bytes.restype = ctypes.c_uint64

    lib.metal_bench_stream_copy_gb_s.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.metal_bench_stream_copy_gb_s.restype = ctypes.c_double

    lib.metal_rmsnorm_rope_kv_quant.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.metal_rmsnorm_rope_kv_quant.restype = ctypes.c_int

    lib.metal_gqa_decode_int8_kv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.metal_gqa_decode_int8_kv.restype = ctypes.c_int

    lib.metal_w4a16_swiglu_gemv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.metal_w4a16_swiglu_gemv.restype = ctypes.c_int

    lib.metal_w4a16_gemv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.metal_w4a16_gemv.restype = ctypes.c_int

    rc = lib.metal_init(str(_METALLIB_PATH).encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"metal_init failed with code {rc}")
    _LIB = lib
    return _LIB


def metal_device_info() -> Dict[str, object]:
    """Return Metal GPU metadata and recommended working set size."""
    lib = _get_lib()
    return {
        "device_name": lib.metal_device_name().decode("utf-8"),
        "recommended_max_working_set_gb": round(
            lib.metal_recommended_max_working_set_bytes() / (1024**3), 2
        ),
    }


def metal_bench_stream_copy(warmup: int = 5, iters: int = 20) -> float:
    """Measure empirical STREAM copy memory bandwidth (GB/s) with 128 MiB SLC flush."""
    lib = _get_lib()
    return float(lib.metal_bench_stream_copy_gb_s(warmup, iters))


def metal_rmsnorm_rope_kv_quant(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    positions: np.ndarray,
    k_cache_i8: np.ndarray,
    v_cache_i8: np.ndarray,
    k_scale: np.ndarray,
    v_scale: np.ndarray,
    eps: float = 1e-6,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Run Kernel 1 on Apple Metal GPU (FP16 inputs/outputs, INT8 KV cache)."""
    lib = _get_lib()
    q_c = np.ascontiguousarray(q, dtype=np.float16)
    k_c = np.ascontiguousarray(k, dtype=np.float16)
    v_c = np.ascontiguousarray(v, dtype=np.float16)
    wq_c = np.ascontiguousarray(w_q, dtype=np.float16)
    wk_c = np.ascontiguousarray(w_k, dtype=np.float16)
    cos_c = np.ascontiguousarray(cos, dtype=np.float16)
    sin_c = np.ascontiguousarray(sin, dtype=np.float16)
    pos_c = np.ascontiguousarray(positions, dtype=np.int32)

    kc_out = np.ascontiguousarray(k_cache_i8.copy(), dtype=np.int8)
    vc_out = np.ascontiguousarray(v_cache_i8.copy(), dtype=np.int8)
    ks_out = np.ascontiguousarray(k_scale.copy(), dtype=np.float32)
    vs_out = np.ascontiguousarray(v_scale.copy(), dtype=np.float32)
    q_out = np.empty_like(q_c)

    B, H_q, D = q_c.shape
    H_kv = k_c.shape[1]
    max_seq = kc_out.shape[2]

    gpu_ms = np.zeros(iters, dtype=np.float64) if iters > 0 else None
    wall_ms = np.zeros(iters, dtype=np.float64) if iters > 0 else None

    rc = lib.metal_rmsnorm_rope_kv_quant(
        q_c.ctypes.data, k_c.ctypes.data, v_c.ctypes.data,
        wq_c.ctypes.data, wk_c.ctypes.data,
        cos_c.ctypes.data, sin_c.ctypes.data,
        pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        q_out.ctypes.data,
        kc_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        vc_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ks_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vs_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        B, H_q, H_kv, max_seq, D, float(eps),
        int(warmup), int(iters), int(bool(flush_cache)),
        gpu_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if gpu_ms is not None else None,
        wall_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if wall_ms is not None else None,
    )
    if rc != 0:
        raise RuntimeError(f"metal_rmsnorm_rope_kv_quant failed with rc={rc}")
    return q_out, kc_out, vc_out, ks_out, vs_out, gpu_ms, wall_ms


def metal_gqa_decode_int8_kv(
    q: np.ndarray,
    k_cache_i8: np.ndarray,
    v_cache_i8: np.ndarray,
    k_scale: np.ndarray,
    v_scale: np.ndarray,
    seq_lens: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Run Kernel 2 (Split-KV GQA Decode with INT8 KV cache) on Apple Metal GPU."""
    lib = _get_lib()
    q_c = np.ascontiguousarray(q, dtype=np.float16)
    kc_c = np.ascontiguousarray(k_cache_i8, dtype=np.int8)
    vc_c = np.ascontiguousarray(v_cache_i8, dtype=np.int8)
    ks_c = np.ascontiguousarray(k_scale, dtype=np.float32)
    vs_c = np.ascontiguousarray(v_scale, dtype=np.float32)

    B, H_q, D = q_c.shape
    H_kv = kc_c.shape[1]
    max_seq = kc_c.shape[2]
    assert D <= 256 and D % 4 == 0, f"Metal GQA decode requires D <= 256 and D % 4 == 0, got {D}"

    if seq_lens is None:
        sl_c = np.full((B,), max_seq, dtype=np.int32)
    else:
        sl_c = np.ascontiguousarray(seq_lens, dtype=np.int32)
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    out = np.empty_like(q_c)
    gpu_ms = np.zeros(iters, dtype=np.float64) if iters > 0 else None
    wall_ms = np.zeros(iters, dtype=np.float64) if iters > 0 else None

    rc = lib.metal_gqa_decode_int8_kv(
        q_c.ctypes.data,
        kc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        vc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ks_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out.ctypes.data,
        B, H_q, H_kv, max_seq, D,
        int(num_splits), float(scale),
        int(warmup), int(iters), int(bool(flush_cache)),
        gpu_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if gpu_ms is not None else None,
        wall_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if wall_ms is not None else None,
    )
    if rc != 0:
        raise RuntimeError(f"metal_gqa_decode_int8_kv failed with rc={rc}")
    return out, gpu_ms, wall_ms


def metal_w4a16_swiglu_gemv(
    x: np.ndarray,
    w_gate_packed: np.ndarray,
    s_gate: np.ndarray,
    z_gate: np.ndarray,
    w_up_packed: np.ndarray,
    s_up: np.ndarray,
    z_up: np.ndarray,
    group_size: int = 128,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Run Kernel 3 (Fused W4A16 Groupwise SwiGLU GEMV) on Apple Metal GPU."""
    lib = _get_lib()
    x_c = np.ascontiguousarray(x, dtype=np.float16)
    wg_c = np.ascontiguousarray(w_gate_packed, dtype=np.uint32)
    sg_c = np.ascontiguousarray(s_gate, dtype=np.float16)
    zg_c = np.ascontiguousarray(z_gate, dtype=np.float16)
    wu_c = np.ascontiguousarray(w_up_packed, dtype=np.uint32)
    su_c = np.ascontiguousarray(s_up, dtype=np.float16)
    zu_c = np.ascontiguousarray(z_up, dtype=np.float16)

    B, K = x_c.shape
    N, K_packed = wg_c.shape
    num_groups = sg_c.shape[1]

    y = np.empty((B, N), dtype=np.float16)
    gpu_ms = np.zeros(iters, dtype=np.float64) if iters > 0 else None
    wall_ms = np.zeros(iters, dtype=np.float64) if iters > 0 else None

    rc = lib.metal_w4a16_swiglu_gemv(
        x_c.ctypes.data,
        wg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        sg_c.ctypes.data, zg_c.ctypes.data,
        wu_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        su_c.ctypes.data, zu_c.ctypes.data,
        y.ctypes.data,
        B, K, N, K_packed, int(group_size), num_groups,
        int(warmup), int(iters), int(bool(flush_cache)),
        gpu_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if gpu_ms is not None else None,
        wall_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if wall_ms is not None else None,
    )
    if rc != 0:
        raise RuntimeError(f"metal_w4a16_swiglu_gemv failed with rc={rc}")
    return y, gpu_ms, wall_ms


def metal_w4a16_gemv(
    x: np.ndarray,
    w_packed: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    group_size: int = 128,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Run standalone W4A16 Groupwise GEMV on Apple Metal GPU."""
    lib = _get_lib()
    x_c = np.ascontiguousarray(x, dtype=np.float16)
    w_c = np.ascontiguousarray(w_packed, dtype=np.uint32)
    s_c = np.ascontiguousarray(scales, dtype=np.float16)
    z_c = np.ascontiguousarray(zeros, dtype=np.float16)

    B, K = x_c.shape
    N, K_packed = w_c.shape
    num_groups = s_c.shape[1]

    y = np.empty((B, N), dtype=np.float16)
    gpu_ms = np.zeros(iters, dtype=np.float64) if iters > 0 else None
    wall_ms = np.zeros(iters, dtype=np.float64) if iters > 0 else None

    rc = lib.metal_w4a16_gemv(
        x_c.ctypes.data,
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        s_c.ctypes.data, z_c.ctypes.data,
        y.ctypes.data,
        B, K, N, K_packed, int(group_size), num_groups,
        int(warmup), int(iters), int(bool(flush_cache)),
        gpu_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if gpu_ms is not None else None,
        wall_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if wall_ms is not None else None,
    )
    if rc != 0:
        raise RuntimeError(f"metal_w4a16_gemv failed with rc={rc}")
    return y, gpu_ms, wall_ms
