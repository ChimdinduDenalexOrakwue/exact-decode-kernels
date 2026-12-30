"""Python ctypes interface to the Apple Metal 3.1 Frontier Decode Kernels.

Provides:
  1. Persistent GPU-resident buffer handles (`FrontierMetalBuffer`, Shared or
     Private storage) with explicit host <-> device transfers separated from
     kernel dispatch -> ZERO per-call alloc/memcpy during inference or timing.
  2. Persistent-handle dispatchers supporting both single-dispatch and batched
     multi-op single-MTLCommandBuffer execution (`ops_per_cb`).
  3. High-level NumPy convenience wrappers (allocates persistent buffers once
     outside timed loops, runs cold-cache GPU-timestamped iterations, downloads
     once, and frees cleanly).
  4. Hardware GPU verification helpers for bit-exact OCP FP8-E4M3 and OCP MXFP4.
"""

from __future__ import annotations

import ctypes
import math
import platform
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_REPO_METAL_DIR = Path(__file__).resolve().parents[2] / "metal_kernels"
_PKG_METAL_DIR = Path(__file__).resolve().parent / "_metal_kernels"
_METAL_DIR = _REPO_METAL_DIR if _REPO_METAL_DIR.exists() else _PKG_METAL_DIR
_METALLIB_PATH = _METAL_DIR / "shaders_frontier.metallib"
_DYLIB_PATH = _METAL_DIR / "libmetal_frontier_kernels.dylib"
_BUILD_SCRIPT = _METAL_DIR / "build_metal_frontier.sh"

_FLIB: Optional[ctypes.CDLL] = None


def is_metal_frontier_available() -> bool:
    """Return True if running on macOS with compiled or buildable Frontier Metal kernels."""
    if platform.system() != "Darwin":
        return False
    try:
        _get_frontier_lib()
        return True
    except Exception:
        return False


def _ensure_frontier_built() -> None:
    if _METALLIB_PATH.exists() and _DYLIB_PATH.exists():
        src_mtime = max(
            (_METAL_DIR / "shaders_frontier.metal").stat().st_mtime,
            (_METAL_DIR / "metal_frontier_runtime.mm").stat().st_mtime,
        )
        bin_mtime = min(_METALLIB_PATH.stat().st_mtime, _DYLIB_PATH.stat().st_mtime)
        if bin_mtime >= src_mtime:
            return
    if not _BUILD_SCRIPT.exists():
        raise RuntimeError(f"Frontier Metal build script not found at {_BUILD_SCRIPT}")
    subprocess.run(["bash", str(_BUILD_SCRIPT)], check=True, cwd=str(_METAL_DIR))


def _get_frontier_lib() -> ctypes.CDLL:
    global _FLIB
    if _FLIB is not None:
        return _FLIB
    if platform.system() != "Darwin":
        raise RuntimeError("Apple Metal Frontier backend is only available on macOS.")
    _ensure_frontier_built()
    lib = ctypes.CDLL(str(_DYLIB_PATH))

    lib.frontier_metal_init.argtypes = [ctypes.c_char_p]
    lib.frontier_metal_init.restype = ctypes.c_int

    lib.frontier_metal_device_name.argtypes = []
    lib.frontier_metal_device_name.restype = ctypes.c_char_p

    lib.frontier_metal_recommended_max_working_set_bytes.argtypes = []
    lib.frontier_metal_recommended_max_working_set_bytes.restype = ctypes.c_uint64

    lib.frontier_bench_stream_copy_gb_s.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.frontier_bench_stream_copy_gb_s.restype = ctypes.c_double

    # Persistent GPU-resident buffer API
    lib.frontier_buf_alloc.argtypes = [ctypes.c_size_t, ctypes.c_int]
    lib.frontier_buf_alloc.restype = ctypes.c_uint64

    lib.frontier_buf_upload.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.frontier_buf_upload.restype = ctypes.c_int

    lib.frontier_buf_download.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.frontier_buf_download.restype = ctypes.c_int

    lib.frontier_buf_free.argtypes = [ctypes.c_uint64]
    lib.frontier_buf_free.restype = None

    # Codec verification
    lib.frontier_verify_fp8_e4m3.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.c_uint32
    ]
    lib.frontier_verify_fp8_e4m3.restype = ctypes.c_int

    lib.frontier_verify_mxfp4.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32
    ]
    lib.frontier_verify_mxfp4.restype = ctypes.c_int

    # (a) DeepSeek MLA Absorbed Decode
    lib.frontier_mla_absorbed_decode_persistent.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.frontier_mla_absorbed_decode_persistent.restype = ctypes.c_int

    # (b1) Packed INT4 KV-Cache GQA Decode
    lib.frontier_gqa_decode_int4_kv_persistent.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.frontier_gqa_decode_int4_kv_persistent.restype = ctypes.c_int

    # (b2) OCP FP8-E4M3 KV-Cache GQA Decode
    lib.frontier_gqa_decode_fp8_e4m3_kv_persistent.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.frontier_gqa_decode_fp8_e4m3_kv_persistent.restype = ctypes.c_int

    # (c1) PagedAttention FP16 & INT8
    lib.frontier_paged_gqa_decode_fp16_persistent.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.frontier_paged_gqa_decode_fp16_persistent.restype = ctypes.c_int

    lib.frontier_paged_gqa_decode_int8_persistent.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.frontier_paged_gqa_decode_int8_persistent.restype = ctypes.c_int

    # (c2) OCP MXFP4 & W4A16 Decode GEMV
    lib.frontier_mxfp4_gemv_persistent.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.frontier_mxfp4_gemv_persistent.restype = ctypes.c_int

    lib.frontier_w4a16_gemv_persistent.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.frontier_w4a16_gemv_persistent.restype = ctypes.c_int

    rc = lib.frontier_metal_init(str(_METALLIB_PATH).encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"frontier_metal_init failed with code {rc}")
    _FLIB = lib
    return _FLIB


def frontier_metal_device_info() -> Dict[str, object]:
    lib = _get_frontier_lib()
    return {
        "device_name": lib.frontier_metal_device_name().decode("utf-8"),
        "recommended_max_working_set_gb": round(
            lib.frontier_metal_recommended_max_working_set_bytes() / (1024**3), 2
        ),
    }


def frontier_bench_stream_copy(warmup: int = 5, iters: int = 25) -> float:
    """Measure empirical STREAM Copy bandwidth (GB/s) with 128 MiB SLC flush."""
    lib = _get_frontier_lib()
    return float(lib.frontier_bench_stream_copy_gb_s(int(warmup), int(iters)))


# =============================================================================
# Persistent GPU-Resident Metal Buffer Abstraction
# =============================================================================


class FrontierMetalBuffer:
    """Persistent GPU-resident MTLBuffer handle (zero per-call alloc/memcpy)."""

    def __init__(self, nbytes: int, storage_mode: str = "shared") -> None:
        self._lib = _get_frontier_lib()
        mode_int = 1 if storage_mode == "private" else 0
        self.nbytes = int(max(nbytes, 16))
        self.storage_mode = storage_mode
        self.handle: int = int(self._lib.frontier_buf_alloc(self.nbytes, mode_int))
        if self.handle == 0:
            raise RuntimeError(f"Failed to allocate Metal buffer of {self.nbytes} bytes")

    @classmethod
    def from_numpy(cls, arr: np.ndarray, storage_mode: str = "shared") -> "FrontierMetalBuffer":
        c_arr = np.ascontiguousarray(arr)
        buf = cls(c_arr.nbytes, storage_mode=storage_mode)
        buf.upload(c_arr)
        return buf

    def upload(self, arr: np.ndarray, offset: int = 0) -> None:
        c_arr = np.ascontiguousarray(arr)
        rc = self._lib.frontier_buf_upload(self.handle, c_arr.ctypes.data, c_arr.nbytes, int(offset))
        if rc != 0:
            raise RuntimeError(f"frontier_buf_upload failed with rc={rc}")

    def download(self, shape: Tuple[int, ...], dtype: np.dtype, offset: int = 0) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        rc = self._lib.frontier_buf_download(self.handle, out.ctypes.data, out.nbytes, int(offset))
        if rc != 0:
            raise RuntimeError(f"frontier_buf_download failed with rc={rc}")
        return out

    def free(self) -> None:
        if getattr(self, "handle", 0) != 0:
            self._lib.frontier_buf_free(self.handle)
            self.handle = 0

    def __enter__(self) -> "FrontierMetalBuffer":
        return self

    def __exit__(self, *_exc) -> None:
        self.free()

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


# =============================================================================
# Bit-Exact Hardware Codec Verification Helpers
# =============================================================================


def metal_verify_fp8_e4m3(codes: np.ndarray) -> np.ndarray:
    lib = _get_frontier_lib()
    c = np.ascontiguousarray(codes, dtype=np.uint8)
    out = np.empty(c.shape, dtype=np.float32)
    rc = lib.frontier_verify_fp8_e4m3(
        c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        c.size,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_verify_fp8_e4m3 failed with rc={rc}")
    return out


def metal_verify_mxfp4(fp4_codes: np.ndarray, e8m0_scales: np.ndarray) -> np.ndarray:
    lib = _get_frontier_lib()
    f_c = np.ascontiguousarray(fp4_codes, dtype=np.uint8)
    e_c = np.ascontiguousarray(e8m0_scales, dtype=np.uint8)
    assert f_c.size == e_c.size
    out = np.empty(f_c.shape, dtype=np.float32)
    rc = lib.frontier_verify_mxfp4(
        f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        e_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        f_c.size,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_verify_mxfp4 failed with rc={rc}")
    return out


# =============================================================================
# Persistent Dispatch Helpers (Zero Alloc / Zero Memcpy Inside Timing Loop)
# =============================================================================


def _timing_arrays(iters: int):
    if iters > 0:
        gpu_ms = np.zeros(iters, dtype=np.float64)
        wall_ms = np.zeros(iters, dtype=np.float64)
        return (
            gpu_ms,
            wall_ms,
            gpu_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wall_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    return None, None, None, None


def dispatch_mla_absorbed_decode(
    b_q_nope: FrontierMetalBuffer,
    b_q_rope: FrontierMetalBuffer,
    b_c_kv: FrontierMetalBuffer,
    b_k_rope: FrontierMetalBuffer,
    b_seq_lens: FrontierMetalBuffer,
    b_out: FrontierMetalBuffer,
    B: int, H: int, max_seq: int, d_c: int, d_rope: int,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lib = _get_frontier_lib()
    scale = (1.0 / math.sqrt(d_c + d_rope)) if sm_scale is None else float(sm_scale)
    gpu_ms, wall_ms, gp, wp = _timing_arrays(iters)
    rc = lib.frontier_mla_absorbed_decode_persistent(
        b_q_nope.handle, b_q_rope.handle, b_c_kv.handle, b_k_rope.handle,
        b_seq_lens.handle, b_out.handle,
        B, H, max_seq, d_c, d_rope, int(num_splits), float(scale),
        int(warmup), int(iters), int(bool(flush_cache)), int(ops_per_cb), gp, wp,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_mla_absorbed_decode_persistent failed with rc={rc}")
    return gpu_ms, wall_ms


def dispatch_gqa_decode_int4_kv(
    b_q: FrontierMetalBuffer,
    b_k_packed: FrontierMetalBuffer,
    b_v_packed: FrontierMetalBuffer,
    b_k_scale: FrontierMetalBuffer,
    b_k_zero: FrontierMetalBuffer,
    b_v_scale: FrontierMetalBuffer,
    b_v_zero: FrontierMetalBuffer,
    b_seq_lens: FrontierMetalBuffer,
    b_out: FrontierMetalBuffer,
    B: int, H_q: int, H_kv: int, max_seq: int, D: int,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lib = _get_frontier_lib()
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    gpu_ms, wall_ms, gp, wp = _timing_arrays(iters)
    rc = lib.frontier_gqa_decode_int4_kv_persistent(
        b_q.handle, b_k_packed.handle, b_v_packed.handle,
        b_k_scale.handle, b_k_zero.handle, b_v_scale.handle, b_v_zero.handle,
        b_seq_lens.handle, b_out.handle,
        B, H_q, H_kv, max_seq, D, int(num_splits), float(scale),
        int(warmup), int(iters), int(bool(flush_cache)), int(ops_per_cb), gp, wp,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_gqa_decode_int4_kv_persistent failed with rc={rc}")
    return gpu_ms, wall_ms


def dispatch_gqa_decode_fp8_e4m3_kv(
    b_q: FrontierMetalBuffer,
    b_k_fp8: FrontierMetalBuffer,
    b_v_fp8: FrontierMetalBuffer,
    b_k_scale: FrontierMetalBuffer,
    b_v_scale: FrontierMetalBuffer,
    b_seq_lens: FrontierMetalBuffer,
    b_out: FrontierMetalBuffer,
    B: int, H_q: int, H_kv: int, max_seq: int, D: int,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lib = _get_frontier_lib()
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    gpu_ms, wall_ms, gp, wp = _timing_arrays(iters)
    rc = lib.frontier_gqa_decode_fp8_e4m3_kv_persistent(
        b_q.handle, b_k_fp8.handle, b_v_fp8.handle,
        b_k_scale.handle, b_v_scale.handle, b_seq_lens.handle, b_out.handle,
        B, H_q, H_kv, max_seq, D, int(num_splits), float(scale),
        int(warmup), int(iters), int(bool(flush_cache)), int(ops_per_cb), gp, wp,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_gqa_decode_fp8_e4m3_kv_persistent failed with rc={rc}")
    return gpu_ms, wall_ms


def dispatch_paged_gqa_decode_fp16(
    b_q: FrontierMetalBuffer,
    b_k_pool: FrontierMetalBuffer,
    b_v_pool: FrontierMetalBuffer,
    b_block_tables: FrontierMetalBuffer,
    b_context_lens: FrontierMetalBuffer,
    b_out: FrontierMetalBuffer,
    B: int, H_q: int, H_kv: int, D: int,
    block_size: int, max_blocks: int, max_ctx_len: int,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lib = _get_frontier_lib()
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    gpu_ms, wall_ms, gp, wp = _timing_arrays(iters)
    rc = lib.frontier_paged_gqa_decode_fp16_persistent(
        b_q.handle, b_k_pool.handle, b_v_pool.handle,
        b_block_tables.handle, b_context_lens.handle, b_out.handle,
        B, H_q, H_kv, D, block_size, max_blocks, max_ctx_len,
        int(num_splits), float(scale),
        int(warmup), int(iters), int(bool(flush_cache)), int(ops_per_cb), gp, wp,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_paged_gqa_decode_fp16_persistent failed with rc={rc}")
    return gpu_ms, wall_ms


def dispatch_paged_gqa_decode_int8(
    b_q: FrontierMetalBuffer,
    b_k_pool: FrontierMetalBuffer,
    b_v_pool: FrontierMetalBuffer,
    b_ks_pool: FrontierMetalBuffer,
    b_vs_pool: FrontierMetalBuffer,
    b_block_tables: FrontierMetalBuffer,
    b_context_lens: FrontierMetalBuffer,
    b_out: FrontierMetalBuffer,
    B: int, H_q: int, H_kv: int, D: int,
    block_size: int, max_blocks: int, max_ctx_len: int,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lib = _get_frontier_lib()
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    gpu_ms, wall_ms, gp, wp = _timing_arrays(iters)
    rc = lib.frontier_paged_gqa_decode_int8_persistent(
        b_q.handle, b_k_pool.handle, b_v_pool.handle,
        b_ks_pool.handle, b_vs_pool.handle,
        b_block_tables.handle, b_context_lens.handle, b_out.handle,
        B, H_q, H_kv, D, block_size, max_blocks, max_ctx_len,
        int(num_splits), float(scale),
        int(warmup), int(iters), int(bool(flush_cache)), int(ops_per_cb), gp, wp,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_paged_gqa_decode_int8_persistent failed with rc={rc}")
    return gpu_ms, wall_ms


def dispatch_mxfp4_gemv(
    b_x: FrontierMetalBuffer,
    b_w_packed: FrontierMetalBuffer,
    b_e8m0: FrontierMetalBuffer,
    b_y: FrontierMetalBuffer,
    B: int, K: int, N: int, K_packed: int, num_blocks: int,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lib = _get_frontier_lib()
    gpu_ms, wall_ms, gp, wp = _timing_arrays(iters)
    rc = lib.frontier_mxfp4_gemv_persistent(
        b_x.handle, b_w_packed.handle, b_e8m0.handle, b_y.handle,
        B, K, N, K_packed, num_blocks,
        int(warmup), int(iters), int(bool(flush_cache)), int(ops_per_cb), gp, wp,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_mxfp4_gemv_persistent failed with rc={rc}")
    return gpu_ms, wall_ms


def dispatch_w4a16_frontier_gemv(
    b_x: FrontierMetalBuffer,
    b_w_packed: FrontierMetalBuffer,
    b_scales: FrontierMetalBuffer,
    b_zeros: FrontierMetalBuffer,
    b_y: FrontierMetalBuffer,
    B: int, K: int, N: int, K_packed: int, group_size: int, num_groups: int,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    lib = _get_frontier_lib()
    gpu_ms, wall_ms, gp, wp = _timing_arrays(iters)
    rc = lib.frontier_w4a16_gemv_persistent(
        b_x.handle, b_w_packed.handle, b_scales.handle, b_zeros.handle, b_y.handle,
        B, K, N, K_packed, group_size, num_groups,
        int(warmup), int(iters), int(bool(flush_cache)), int(ops_per_cb), gp, wp,
    )
    if rc != 0:
        raise RuntimeError(f"frontier_w4a16_gemv_persistent failed with rc={rc}")
    return gpu_ms, wall_ms


# =============================================================================
# High-Level NumPy Convenience Wrappers (Persistent GPU Buffers Under the Hood)
# =============================================================================


def metal_mla_absorbed_decode(
    q_nope_absorbed: np.ndarray,
    q_rope: np.ndarray,
    c_kv: np.ndarray,
    k_rope: np.ndarray,
    seq_lens: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
    storage_mode: str = "private",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    qn = np.ascontiguousarray(q_nope_absorbed, dtype=np.float16)
    qr = np.ascontiguousarray(q_rope, dtype=np.float16)
    ck = np.ascontiguousarray(c_kv, dtype=np.float16)
    kr = np.ascontiguousarray(k_rope, dtype=np.float16)
    B, H, d_c = qn.shape
    d_rope = qr.shape[2]
    max_seq = ck.shape[1]
    assert d_c <= 512 and d_rope <= 128, f"MLA supports d_c<=512, d_rope<=128, got {d_c}, {d_rope}"
    sl = np.full((B,), max_seq, dtype=np.int32) if seq_lens is None else np.ascontiguousarray(seq_lens, dtype=np.int32)

    b_qn = FrontierMetalBuffer.from_numpy(qn, storage_mode)
    b_qr = FrontierMetalBuffer.from_numpy(qr, storage_mode)
    b_ck = FrontierMetalBuffer.from_numpy(ck, storage_mode)
    b_kr = FrontierMetalBuffer.from_numpy(kr, storage_mode)
    b_sl = FrontierMetalBuffer.from_numpy(sl, "shared")
    b_out = FrontierMetalBuffer(B * H * d_c * 2, storage_mode="shared")
    try:
        gpu_ms, wall_ms = dispatch_mla_absorbed_decode(
            b_qn, b_qr, b_ck, b_kr, b_sl, b_out,
            B, H, max_seq, d_c, d_rope,
            sm_scale=sm_scale, num_splits=num_splits,
            warmup=warmup, iters=iters, flush_cache=flush_cache, ops_per_cb=ops_per_cb,
        )
        out = b_out.download((B, H, d_c), np.float16)
    finally:
        for b in (b_qn, b_qr, b_ck, b_kr, b_sl, b_out):
            b.free()
    return out, gpu_ms, wall_ms


def metal_gqa_decode_int4_kv(
    q: np.ndarray,
    k_packed: np.ndarray,
    v_packed: np.ndarray,
    k_scale: np.ndarray,
    k_zero: np.ndarray,
    v_scale: np.ndarray,
    v_zero: np.ndarray,
    seq_lens: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
    storage_mode: str = "private",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    q_c = np.ascontiguousarray(q, dtype=np.float16)
    kp_c = np.ascontiguousarray(k_packed, dtype=np.uint32)
    vp_c = np.ascontiguousarray(v_packed, dtype=np.uint32)
    ks_c = np.ascontiguousarray(k_scale, dtype=np.float32)
    kz_c = np.ascontiguousarray(k_zero, dtype=np.float32)
    vs_c = np.ascontiguousarray(v_scale, dtype=np.float32)
    vz_c = np.ascontiguousarray(v_zero, dtype=np.float32)
    B, H_q, D = q_c.shape
    H_kv, max_seq = kp_c.shape[1], kp_c.shape[2]
    assert D <= 256, f"INT4 GQA decode supports D <= 256, got {D}"
    sl_c = np.full((B,), max_seq, dtype=np.int32) if seq_lens is None else np.ascontiguousarray(seq_lens, dtype=np.int32)

    bufs = [
        FrontierMetalBuffer.from_numpy(q_c, storage_mode),
        FrontierMetalBuffer.from_numpy(kp_c, storage_mode),
        FrontierMetalBuffer.from_numpy(vp_c, storage_mode),
        FrontierMetalBuffer.from_numpy(ks_c, storage_mode),
        FrontierMetalBuffer.from_numpy(kz_c, storage_mode),
        FrontierMetalBuffer.from_numpy(vs_c, storage_mode),
        FrontierMetalBuffer.from_numpy(vz_c, storage_mode),
        FrontierMetalBuffer.from_numpy(sl_c, "shared"),
        FrontierMetalBuffer(q_c.nbytes, "shared"),
    ]
    try:
        gpu_ms, wall_ms = dispatch_gqa_decode_int4_kv(
            *bufs, B, H_q, H_kv, max_seq, D,
            sm_scale=sm_scale, num_splits=num_splits,
            warmup=warmup, iters=iters, flush_cache=flush_cache, ops_per_cb=ops_per_cb,
        )
        out = bufs[-1].download((B, H_q, D), np.float16)
    finally:
        for b in bufs:
            b.free()
    return out, gpu_ms, wall_ms


def metal_gqa_decode_fp8_e4m3_kv(
    q: np.ndarray,
    k_fp8: np.ndarray,
    v_fp8: np.ndarray,
    k_scale: np.ndarray,
    v_scale: np.ndarray,
    seq_lens: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
    storage_mode: str = "private",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    q_c = np.ascontiguousarray(q, dtype=np.float16)
    kf_c = np.ascontiguousarray(k_fp8, dtype=np.uint8)
    vf_c = np.ascontiguousarray(v_fp8, dtype=np.uint8)
    ks_c = np.ascontiguousarray(k_scale, dtype=np.float32)
    vs_c = np.ascontiguousarray(v_scale, dtype=np.float32)
    B, H_q, D = q_c.shape
    H_kv, max_seq = kf_c.shape[1], kf_c.shape[2]
    assert D <= 256, f"FP8-E4M3 GQA decode supports D <= 256, got {D}"
    sl_c = np.full((B,), max_seq, dtype=np.int32) if seq_lens is None else np.ascontiguousarray(seq_lens, dtype=np.int32)

    bufs = [
        FrontierMetalBuffer.from_numpy(q_c, storage_mode),
        FrontierMetalBuffer.from_numpy(kf_c, storage_mode),
        FrontierMetalBuffer.from_numpy(vf_c, storage_mode),
        FrontierMetalBuffer.from_numpy(ks_c, storage_mode),
        FrontierMetalBuffer.from_numpy(vs_c, storage_mode),
        FrontierMetalBuffer.from_numpy(sl_c, "shared"),
        FrontierMetalBuffer(q_c.nbytes, "shared"),
    ]
    try:
        gpu_ms, wall_ms = dispatch_gqa_decode_fp8_e4m3_kv(
            *bufs, B, H_q, H_kv, max_seq, D,
            sm_scale=sm_scale, num_splits=num_splits,
            warmup=warmup, iters=iters, flush_cache=flush_cache, ops_per_cb=ops_per_cb,
        )
        out = bufs[-1].download((B, H_q, D), np.float16)
    finally:
        for b in bufs:
            b.free()
    return out, gpu_ms, wall_ms


def metal_paged_gqa_decode_fp16(
    q: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    block_tables: np.ndarray,
    context_lens: np.ndarray,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
    storage_mode: str = "private",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    q_c = np.ascontiguousarray(q, dtype=np.float16)
    kp_c = np.ascontiguousarray(k_pool, dtype=np.float16)
    vp_c = np.ascontiguousarray(v_pool, dtype=np.float16)
    bt_c = np.ascontiguousarray(block_tables, dtype=np.int32)
    cl_c = np.ascontiguousarray(context_lens, dtype=np.int32)
    B, H_q, D = q_c.shape
    _, H_kv, block_size, _ = kp_c.shape
    max_blocks = bt_c.shape[1]
    max_ctx_len = int(np.max(cl_c)) if cl_c.size > 0 else 0
    assert D <= 256, f"PagedAttention FP16 supports D <= 256, got {D}"

    bufs = [
        FrontierMetalBuffer.from_numpy(q_c, storage_mode),
        FrontierMetalBuffer.from_numpy(kp_c, storage_mode),
        FrontierMetalBuffer.from_numpy(vp_c, storage_mode),
        FrontierMetalBuffer.from_numpy(bt_c, "shared"),
        FrontierMetalBuffer.from_numpy(cl_c, "shared"),
        FrontierMetalBuffer(q_c.nbytes, "shared"),
    ]
    try:
        gpu_ms, wall_ms = dispatch_paged_gqa_decode_fp16(
            *bufs, B, H_q, H_kv, D, block_size, max_blocks, max_ctx_len,
            sm_scale=sm_scale, num_splits=num_splits,
            warmup=warmup, iters=iters, flush_cache=flush_cache, ops_per_cb=ops_per_cb,
        )
        out = bufs[-1].download((B, H_q, D), np.float16)
    finally:
        for b in bufs:
            b.free()
    return out, gpu_ms, wall_ms


def metal_paged_gqa_decode_int8(
    q: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    ks_pool: np.ndarray,
    vs_pool: np.ndarray,
    block_tables: np.ndarray,
    context_lens: np.ndarray,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
    storage_mode: str = "private",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    q_c = np.ascontiguousarray(q, dtype=np.float16)
    kp_c = np.ascontiguousarray(k_pool, dtype=np.int8)
    vp_c = np.ascontiguousarray(v_pool, dtype=np.int8)
    ks_c = np.ascontiguousarray(ks_pool, dtype=np.float32)
    vs_c = np.ascontiguousarray(vs_pool, dtype=np.float32)
    bt_c = np.ascontiguousarray(block_tables, dtype=np.int32)
    cl_c = np.ascontiguousarray(context_lens, dtype=np.int32)
    B, H_q, D = q_c.shape
    _, H_kv, block_size, _ = kp_c.shape
    max_blocks = bt_c.shape[1]
    max_ctx_len = int(np.max(cl_c)) if cl_c.size > 0 else 0
    assert D <= 256, f"PagedAttention INT8 supports D <= 256, got {D}"

    bufs = [
        FrontierMetalBuffer.from_numpy(q_c, storage_mode),
        FrontierMetalBuffer.from_numpy(kp_c, storage_mode),
        FrontierMetalBuffer.from_numpy(vp_c, storage_mode),
        FrontierMetalBuffer.from_numpy(ks_c, storage_mode),
        FrontierMetalBuffer.from_numpy(vs_c, storage_mode),
        FrontierMetalBuffer.from_numpy(bt_c, "shared"),
        FrontierMetalBuffer.from_numpy(cl_c, "shared"),
        FrontierMetalBuffer(q_c.nbytes, "shared"),
    ]
    try:
        gpu_ms, wall_ms = dispatch_paged_gqa_decode_int8(
            *bufs, B, H_q, H_kv, D, block_size, max_blocks, max_ctx_len,
            sm_scale=sm_scale, num_splits=num_splits,
            warmup=warmup, iters=iters, flush_cache=flush_cache, ops_per_cb=ops_per_cb,
        )
        out = bufs[-1].download((B, H_q, D), np.float16)
    finally:
        for b in bufs:
            b.free()
    return out, gpu_ms, wall_ms


def metal_mxfp4_gemv(
    x: np.ndarray,
    w_packed: np.ndarray,
    e8m0_scales: np.ndarray,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
    storage_mode: str = "private",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    x_c = np.ascontiguousarray(x, dtype=np.float16)
    w_c = np.ascontiguousarray(w_packed, dtype=np.uint32)
    e_c = np.ascontiguousarray(e8m0_scales, dtype=np.uint8)
    B, K = x_c.shape
    N, K_packed = w_c.shape
    num_blocks = e_c.shape[1]

    bufs = [
        FrontierMetalBuffer.from_numpy(x_c, storage_mode),
        FrontierMetalBuffer.from_numpy(w_c, storage_mode),
        FrontierMetalBuffer.from_numpy(e_c, storage_mode),
        FrontierMetalBuffer(B * N * 2, "shared"),
    ]
    try:
        gpu_ms, wall_ms = dispatch_mxfp4_gemv(
            *bufs, B, K, N, K_packed, num_blocks,
            warmup=warmup, iters=iters, flush_cache=flush_cache, ops_per_cb=ops_per_cb,
        )
        y = bufs[-1].download((B, N), np.float16)
    finally:
        for b in bufs:
            b.free()
    return y, gpu_ms, wall_ms


def metal_w4a16_frontier_gemv(
    x: np.ndarray,
    w_packed: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    group_size: int = 128,
    warmup: int = 0,
    iters: int = 0,
    flush_cache: bool = True,
    ops_per_cb: int = 1,
    storage_mode: str = "private",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    x_c = np.ascontiguousarray(x, dtype=np.float16)
    w_c = np.ascontiguousarray(w_packed, dtype=np.uint32)
    s_c = np.ascontiguousarray(scales, dtype=np.float16)
    z_c = np.ascontiguousarray(zeros, dtype=np.float16)
    B, K = x_c.shape
    N, K_packed = w_c.shape
    num_groups = s_c.shape[1]
    if B > 1:
        assert group_size >= 32 and group_size % 32 == 0, (
            f"Batched simdgroup W4A16 GEMV requires group_size multiple of 32, got {group_size}"
        )

    bufs = [
        FrontierMetalBuffer.from_numpy(x_c, storage_mode),
        FrontierMetalBuffer.from_numpy(w_c, storage_mode),
        FrontierMetalBuffer.from_numpy(s_c, storage_mode),
        FrontierMetalBuffer.from_numpy(z_c, storage_mode),
        FrontierMetalBuffer(B * N * 2, "shared"),
    ]
    try:
        gpu_ms, wall_ms = dispatch_w4a16_frontier_gemv(
            *bufs, B, K, N, K_packed, group_size, num_groups,
            warmup=warmup, iters=iters, flush_cache=flush_cache, ops_per_cb=ops_per_cb,
        )
        y = bufs[-1].download((B, N), np.float16)
    finally:
        for b in bufs:
            b.free()
    return y, gpu_ms, wall_ms
