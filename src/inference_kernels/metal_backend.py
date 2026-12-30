"""Python ctypes interface to the compiled Apple Metal fused inference kernels.

Automatically builds `shaders.metallib` and `libmetal_kernels.dylib` if missing
on macOS, and exposes:
- Backward-compatible stateless execution & cold-cache benchmark APIs
- Persistent GPU-resident `MetalBuffer` handles (zero per-call alloc/memcpy)
- `MetalCommandBatch` (immediate single-MTLCommandBuffer multi-op dispatch)
- `MetalGraph` (record-once C++ op sequence replayed in one MTLCommandBuffer)
"""

from __future__ import annotations

import ctypes
import math
import platform
import subprocess
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

_REPO_METAL_DIR = Path(__file__).resolve().parents[2] / "metal_kernels"
_PKG_METAL_DIR = Path(__file__).resolve().parent / "_metal_kernels"
_METAL_DIR = _REPO_METAL_DIR if _REPO_METAL_DIR.exists() else _PKG_METAL_DIR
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

    u64 = ctypes.c_uint64
    u32 = ctypes.c_uint32
    f32 = ctypes.c_float
    f64_p = ctypes.POINTER(ctypes.c_double)
    sz = ctypes.c_size_t

    lib.metal_init.argtypes = [ctypes.c_char_p]
    lib.metal_init.restype = ctypes.c_int

    lib.metal_device_name.argtypes = []
    lib.metal_device_name.restype = ctypes.c_char_p

    lib.metal_recommended_max_working_set_bytes.argtypes = []
    lib.metal_recommended_max_working_set_bytes.restype = u64

    lib.metal_flush_slc.argtypes = [f32]
    lib.metal_flush_slc.restype = None

    lib.metal_bench_stream_copy_gb_s.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.metal_bench_stream_copy_gb_s.restype = ctypes.c_double

    # Persistent buffer API
    lib.metal_buf_alloc.argtypes = [sz, ctypes.c_int]
    lib.metal_buf_alloc.restype = u64

    lib.metal_buf_free.argtypes = [u64]
    lib.metal_buf_free.restype = None

    lib.metal_buf_size.argtypes = [u64]
    lib.metal_buf_size.restype = sz

    lib.metal_buf_storage_mode.argtypes = [u64]
    lib.metal_buf_storage_mode.restype = ctypes.c_int

    lib.metal_buf_contents.argtypes = [u64]
    lib.metal_buf_contents.restype = ctypes.c_void_p

    lib.metal_buf_upload.argtypes = [u64, ctypes.c_void_p, sz, sz]
    lib.metal_buf_upload.restype = ctypes.c_int

    lib.metal_buf_download.argtypes = [u64, ctypes.c_void_p, sz, sz]
    lib.metal_buf_download.restype = ctypes.c_int

    lib.metal_buf_zero.argtypes = [u64]
    lib.metal_buf_zero.restype = ctypes.c_int

    # Single command-buffer batching API
    lib.metal_cmd_begin.argtypes = []
    lib.metal_cmd_begin.restype = u64

    lib.metal_cmd_barrier.argtypes = [u64]
    lib.metal_cmd_barrier.restype = ctypes.c_int

    lib.metal_cmd_encode_k1.argtypes = [
        u64,
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        u32, u32, u32, u32, u32, f32,
    ]
    lib.metal_cmd_encode_k1.restype = ctypes.c_int

    lib.metal_cmd_encode_k2.argtypes = [
        u64,
        u64, u64, u64, u64, u64, u64, u64,
        u32, u32, u32, u32, u32, u32, f32,
    ]
    lib.metal_cmd_encode_k2.restype = ctypes.c_int

    lib.metal_cmd_encode_k3.argtypes = [
        u64,
        u64, u64, u64, u64, u64, u64, u64, u64,
        u32, u32, u32, u32, u32, u32,
    ]
    lib.metal_cmd_encode_k3.restype = ctypes.c_int

    lib.metal_cmd_encode_w4a16_gemv.argtypes = [
        u64,
        u64, u64, u64, u64, u64,
        u32, u32, u32, u32, u32, u32,
    ]
    lib.metal_cmd_encode_w4a16_gemv.restype = ctypes.c_int

    lib.metal_cmd_encode_rmsnorm.argtypes = [u64, u64, u64, u64, u32, u32, f32]
    lib.metal_cmd_encode_rmsnorm.restype = ctypes.c_int

    lib.metal_cmd_encode_residual_add.argtypes = [u64, u64, u64, u64, u32]
    lib.metal_cmd_encode_residual_add.restype = ctypes.c_int

    lib.metal_cmd_encode_residual_rmsnorm.argtypes = [u64, u64, u64, u64, u64, u64, u32, u32, f32]
    lib.metal_cmd_encode_residual_rmsnorm.restype = ctypes.c_int

    lib.metal_cmd_commit_and_wait.argtypes = [u64, f64_p, f64_p]
    lib.metal_cmd_commit_and_wait.restype = ctypes.c_int

    lib.metal_cmd_discard.argtypes = [u64]
    lib.metal_cmd_discard.restype = None

    # Recorded command graph API
    lib.metal_graph_create.argtypes = []
    lib.metal_graph_create.restype = u64

    lib.metal_graph_destroy.argtypes = [u64]
    lib.metal_graph_destroy.restype = None

    lib.metal_graph_clear.argtypes = [u64]
    lib.metal_graph_clear.restype = None

    lib.metal_graph_len.argtypes = [u64]
    lib.metal_graph_len.restype = sz

    lib.metal_graph_add_barrier.argtypes = [u64]
    lib.metal_graph_add_barrier.restype = ctypes.c_int

    lib.metal_graph_add_k1.argtypes = lib.metal_cmd_encode_k1.argtypes
    lib.metal_graph_add_k1.restype = ctypes.c_int

    lib.metal_graph_add_k2.argtypes = lib.metal_cmd_encode_k2.argtypes
    lib.metal_graph_add_k2.restype = ctypes.c_int

    lib.metal_graph_add_k3.argtypes = lib.metal_cmd_encode_k3.argtypes
    lib.metal_graph_add_k3.restype = ctypes.c_int

    lib.metal_graph_add_w4a16_gemv.argtypes = lib.metal_cmd_encode_w4a16_gemv.argtypes
    lib.metal_graph_add_w4a16_gemv.restype = ctypes.c_int

    lib.metal_graph_add_rmsnorm.argtypes = lib.metal_cmd_encode_rmsnorm.argtypes
    lib.metal_graph_add_rmsnorm.restype = ctypes.c_int

    lib.metal_graph_add_residual_add.argtypes = lib.metal_cmd_encode_residual_add.argtypes
    lib.metal_graph_add_residual_add.restype = ctypes.c_int

    lib.metal_graph_add_residual_rmsnorm.argtypes = lib.metal_cmd_encode_residual_rmsnorm.argtypes
    lib.metal_graph_add_residual_rmsnorm.restype = ctypes.c_int

    lib.metal_graph_run.argtypes = [
        u64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, f64_p, f64_p
    ]
    lib.metal_graph_run.restype = ctypes.c_int

    # Stateless entrypoints
    lib.metal_rmsnorm_rope_kv_quant.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        u32, u32, u32, u32, u32,
        f32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f64_p, f64_p,
    ]
    lib.metal_rmsnorm_rope_kv_quant.restype = ctypes.c_int

    lib.metal_gqa_decode_int8_kv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_void_p,
        u32, u32, u32, u32, u32,
        u32, f32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f64_p, f64_p,
    ]
    lib.metal_gqa_decode_int8_kv.restype = ctypes.c_int

    lib.metal_w4a16_swiglu_gemv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        u32, u32, u32, u32,
        u32, u32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f64_p, f64_p,
    ]
    lib.metal_w4a16_swiglu_gemv.restype = ctypes.c_int

    lib.metal_w4a16_gemv.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        u32, u32, u32, u32,
        u32, u32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f64_p, f64_p,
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


def metal_flush_slc(stamp: float = 1.0) -> None:
    """Explicitly flush 128 MiB across the Apple Silicon System-Level Cache (SLC)."""
    lib = _get_lib()
    lib.metal_flush_slc(float(stamp))


def metal_bench_stream_copy(warmup: int = 5, iters: int = 20) -> float:
    """Measure empirical STREAM copy memory bandwidth (GB/s) with 128 MiB SLC flush."""
    lib = _get_lib()
    return float(lib.metal_bench_stream_copy_gb_s(warmup, iters))


# =============================================================================
# Persistent GPU-Resident Buffer Handles & Single-Command-Buffer Batching API
# =============================================================================


class MetalBuffer:
    """Persistent GPU-resident MTLBuffer handle (zero per-call alloc/memcpy).

    When `private=False` (default on Apple Silicon unified memory), the buffer uses
    `MTLResourceStorageModeShared`, supporting both explicit `.upload()`/`.download()`
    and zero-copy host access via `.numpy_view()`.
    When `private=True`, the buffer uses `MTLResourceStorageModePrivate` (GPU-only)
    and `.upload()`/`.download()` transfer via a Metal blit encoder.
    """

    def __init__(
        self,
        shape: Sequence[int],
        dtype: Union[np.dtype, type],
        *,
        private: bool = False,
        _handle: Optional[int] = None,
    ) -> None:
        self._lib = _get_lib()
        self._shape = tuple(int(d) for d in shape)
        self._dtype = np.dtype(dtype)
        self._nbytes = int(np.prod(self._shape, dtype=np.int64)) * self._dtype.itemsize
        self._private = bool(private)
        if _handle is not None:
            self._handle = int(_handle)
        else:
            h = int(self._lib.metal_buf_alloc(self._nbytes, 1 if self._private else 0))
            if h == 0:
                raise MemoryError(
                    f"Failed to allocate MetalBuffer(shape={self._shape}, dtype={self._dtype}, nbytes={self._nbytes})"
                )
            self._handle = h

    @classmethod
    def empty(
        cls, shape: Sequence[int], dtype: Union[np.dtype, type], *, private: bool = False
    ) -> "MetalBuffer":
        return cls(shape, dtype, private=private)

    @classmethod
    def zeros(
        cls, shape: Sequence[int], dtype: Union[np.dtype, type], *, private: bool = False
    ) -> "MetalBuffer":
        buf = cls(shape, dtype, private=private)
        if private:
            buf.zero()
        return buf

    @classmethod
    def from_numpy(cls, arr: np.ndarray, *, private: bool = False) -> "MetalBuffer":
        c_arr = np.ascontiguousarray(arr)
        buf = cls(c_arr.shape, c_arr.dtype, private=private)
        buf.upload(c_arr)
        return buf

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("MetalBuffer has already been freed.")
        return self._handle

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def private(self) -> bool:
        return self._private

    def zero(self) -> None:
        rc = self._lib.metal_buf_zero(self.handle)
        if rc != 0:
            raise RuntimeError(f"metal_buf_zero failed with rc={rc}")

    def upload(self, arr: np.ndarray, offset_bytes: int = 0) -> None:
        c_arr = np.ascontiguousarray(arr, dtype=self._dtype)
        if offset_bytes + c_arr.nbytes > self._nbytes:
            raise ValueError(
                f"Upload exceeds buffer capacity ({offset_bytes} + {c_arr.nbytes} > {self._nbytes})"
            )
        rc = self._lib.metal_buf_upload(self.handle, c_arr.ctypes.data, c_arr.nbytes, int(offset_bytes))
        if rc != 0:
            raise RuntimeError(f"metal_buf_upload failed with rc={rc}")

    def download(self, out: Optional[np.ndarray] = None, offset_bytes: int = 0) -> np.ndarray:
        if out is None:
            out_arr = np.empty(self._shape, dtype=self._dtype)
        else:
            if not out.flags["C_CONTIGUOUS"] or out.dtype != self._dtype:
                raise ValueError("`out` must be C-contiguous with matching dtype")
            out_arr = out
        if offset_bytes + out_arr.nbytes > self._nbytes:
            raise ValueError(
                f"Download exceeds buffer capacity ({offset_bytes} + {out_arr.nbytes} > {self._nbytes})"
            )
        rc = self._lib.metal_buf_download(
            self.handle, out_arr.ctypes.data, out_arr.nbytes, int(offset_bytes)
        )
        if rc != 0:
            raise RuntimeError(f"metal_buf_download failed with rc={rc}")
        return out_arr

    def numpy_view(self) -> np.ndarray:
        """Return a zero-copy writable NumPy view into unified memory (Shared buffers only)."""
        if self._private:
            raise RuntimeError("numpy_view() is only supported for Shared (private=False) MetalBuffers.")
        ptr = self._lib.metal_buf_contents(self.handle)
        if not ptr:
            raise RuntimeError("metal_buf_contents returned NULL.")
        raw = (ctypes.c_uint8 * self._nbytes).from_address(ptr)
        return np.frombuffer(raw, dtype=self._dtype).reshape(self._shape)

    def free(self) -> None:
        if getattr(self, "_handle", 0):
            try:
                self._lib.metal_buf_free(self._handle)
            finally:
                self._handle = 0

    def __enter__(self) -> "MetalBuffer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.free()

    def __del__(self) -> None:
        self.free()


def _infer_k1_dims(
    q: MetalBuffer, k: MetalBuffer, k_cache: MetalBuffer
) -> Tuple[int, int, int, int, int]:
    B, H_q, D = q.shape
    H_kv = k.shape[1]
    max_seq = k_cache.shape[2]
    return int(B), int(H_q), int(H_kv), int(max_seq), int(D)


def _infer_k2_dims(q: MetalBuffer, k_cache: MetalBuffer) -> Tuple[int, int, int, int, int]:
    B, H_q, D = q.shape
    H_kv = k_cache.shape[1]
    max_seq = k_cache.shape[2]
    return int(B), int(H_q), int(H_kv), int(max_seq), int(D)


def _infer_w4a16_dims(
    x: MetalBuffer, w_q: MetalBuffer, s: MetalBuffer
) -> Tuple[int, int, int, int, int]:
    B, K = x.shape
    N, K_packed = w_q.shape
    num_groups = s.shape[1]
    return int(B), int(K), int(N), int(K_packed), int(num_groups)


def _infer_rmsnorm_dims(x: MetalBuffer) -> Tuple[int, int]:
    D = int(x.shape[-1])
    B = int(np.prod(x.shape[:-1], dtype=np.int64)) if len(x.shape) > 1 else 1
    return B, D


class MetalCommandBatch:
    """Encode multiple Metal kernel dispatches into ONE MTLCommandBuffer with zero alloc/memcpy.

    Usage:
        with MetalCommandBatch() as batch:
            batch.rmsnorm_rope_kv_quant(...)
            batch.gqa_decode_int8_kv(...)
            batch.w4a16_swiglu_gemv(...)
        gpu_ms, wall_ms = batch.gpu_ms, batch.wall_ms
    """

    def __init__(self) -> None:
        self._lib = _get_lib()
        h = int(self._lib.metal_cmd_begin())
        if h == 0:
            raise RuntimeError("metal_cmd_begin failed.")
        self._handle = h
        self.gpu_ms: float = 0.0
        self.wall_ms: float = 0.0

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("MetalCommandBatch is already committed or discarded.")
        return self._handle

    def barrier(self) -> "MetalCommandBatch":
        rc = self._lib.metal_cmd_barrier(self.handle)
        if rc != 0:
            raise RuntimeError(f"metal_cmd_barrier failed with rc={rc}")
        return self

    def rmsnorm_rope_kv_quant(
        self,
        q: MetalBuffer,
        k: MetalBuffer,
        v: MetalBuffer,
        w_q: MetalBuffer,
        w_k: MetalBuffer,
        cos: MetalBuffer,
        sin: MetalBuffer,
        positions: MetalBuffer,
        q_out: MetalBuffer,
        k_cache: MetalBuffer,
        v_cache: MetalBuffer,
        k_scale: MetalBuffer,
        v_scale: MetalBuffer,
        eps: float = 1e-6,
    ) -> "MetalCommandBatch":
        B, H_q, H_kv, max_seq, D = _infer_k1_dims(q, k, k_cache)
        rc = self._lib.metal_cmd_encode_k1(
            self.handle,
            q.handle, k.handle, v.handle, w_q.handle, w_k.handle,
            cos.handle, sin.handle, positions.handle,
            q_out.handle, k_cache.handle, v_cache.handle, k_scale.handle, v_scale.handle,
            B, H_q, H_kv, max_seq, D, float(eps),
        )
        if rc != 0:
            raise RuntimeError(f"metal_cmd_encode_k1 failed with rc={rc}")
        return self

    def gqa_decode_int8_kv(
        self,
        q: MetalBuffer,
        k_cache: MetalBuffer,
        v_cache: MetalBuffer,
        k_scale: MetalBuffer,
        v_scale: MetalBuffer,
        seq_lens: MetalBuffer,
        out: MetalBuffer,
        sm_scale: Optional[float] = None,
        num_splits: int = 0,
    ) -> "MetalCommandBatch":
        B, H_q, H_kv, max_seq, D = _infer_k2_dims(q, k_cache)
        scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
        rc = self._lib.metal_cmd_encode_k2(
            self.handle,
            q.handle, k_cache.handle, v_cache.handle, k_scale.handle, v_scale.handle,
            seq_lens.handle, out.handle,
            B, H_q, H_kv, max_seq, D, int(num_splits), scale,
        )
        if rc != 0:
            raise RuntimeError(f"metal_cmd_encode_k2 failed with rc={rc}")
        return self

    def w4a16_swiglu_gemv(
        self,
        x: MetalBuffer,
        w_gate_q: MetalBuffer,
        s_gate: MetalBuffer,
        z_gate: MetalBuffer,
        w_up_q: MetalBuffer,
        s_up: MetalBuffer,
        z_up: MetalBuffer,
        y: MetalBuffer,
        group_size: int = 128,
    ) -> "MetalCommandBatch":
        B, K, N, K_packed, num_groups = _infer_w4a16_dims(x, w_gate_q, s_gate)
        rc = self._lib.metal_cmd_encode_k3(
            self.handle,
            x.handle,
            w_gate_q.handle, s_gate.handle, z_gate.handle,
            w_up_q.handle, s_up.handle, z_up.handle,
            y.handle,
            B, K, N, K_packed, int(group_size), num_groups,
        )
        if rc != 0:
            raise RuntimeError(f"metal_cmd_encode_k3 failed with rc={rc}")
        return self

    def w4a16_gemv(
        self,
        x: MetalBuffer,
        w_q: MetalBuffer,
        scales: MetalBuffer,
        zeros: MetalBuffer,
        y: MetalBuffer,
        group_size: int = 128,
    ) -> "MetalCommandBatch":
        B, K, N, K_packed, num_groups = _infer_w4a16_dims(x, w_q, scales)
        rc = self._lib.metal_cmd_encode_w4a16_gemv(
            self.handle,
            x.handle, w_q.handle, scales.handle, zeros.handle, y.handle,
            B, K, N, K_packed, int(group_size), num_groups,
        )
        if rc != 0:
            raise RuntimeError(f"metal_cmd_encode_w4a16_gemv failed with rc={rc}")
        return self

    def rmsnorm(
        self,
        x: MetalBuffer,
        weight: MetalBuffer,
        out: MetalBuffer,
        eps: float = 1e-6,
    ) -> "MetalCommandBatch":
        B, D = _infer_rmsnorm_dims(x)
        rc = self._lib.metal_cmd_encode_rmsnorm(
            self.handle, x.handle, weight.handle, out.handle, B, D, float(eps)
        )
        if rc != 0:
            raise RuntimeError(f"metal_cmd_encode_rmsnorm failed with rc={rc}")
        return self

    def residual_add(
        self,
        a: MetalBuffer,
        b: MetalBuffer,
        out: MetalBuffer,
    ) -> "MetalCommandBatch":
        n_elems = int(np.prod(a.shape, dtype=np.int64))
        rc = self._lib.metal_cmd_encode_residual_add(
            self.handle, a.handle, b.handle, out.handle, n_elems
        )
        if rc != 0:
            raise RuntimeError(f"metal_cmd_encode_residual_add failed with rc={rc}")
        return self

    def residual_rmsnorm(
        self,
        x: MetalBuffer,
        residual: MetalBuffer,
        weight: MetalBuffer,
        res_out: MetalBuffer,
        norm_out: MetalBuffer,
        eps: float = 1e-6,
    ) -> "MetalCommandBatch":
        B, D = _infer_rmsnorm_dims(x)
        rc = self._lib.metal_cmd_encode_residual_rmsnorm(
            self.handle, x.handle, residual.handle, weight.handle, res_out.handle, norm_out.handle,
            B, D, float(eps),
        )
        if rc != 0:
            raise RuntimeError(f"metal_cmd_encode_residual_rmsnorm failed with rc={rc}")
        return self

    def commit_and_wait(self) -> Tuple[float, float]:
        h = self.handle
        self._handle = 0
        g_ms = ctypes.c_double(0.0)
        w_ms = ctypes.c_double(0.0)
        rc = self._lib.metal_cmd_commit_and_wait(h, ctypes.byref(g_ms), ctypes.byref(w_ms))
        if rc != 0:
            raise RuntimeError(f"metal_cmd_commit_and_wait failed with rc={rc}")
        self.gpu_ms = float(g_ms.value)
        self.wall_ms = float(w_ms.value)
        return self.gpu_ms, self.wall_ms

    def discard(self) -> None:
        if getattr(self, "_handle", 0):
            try:
                self._lib.metal_cmd_discard(self._handle)
            finally:
                self._handle = 0

    def __enter__(self) -> "MetalCommandBatch":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.discard()
        elif self._handle != 0:
            self.commit_and_wait()

    def __del__(self) -> None:
        self.discard()


class MetalGraph:
    """Recorded C++ sequence of Metal ops replayed in ONE MTLCommandBuffer per run.

    Eliminates per-op Python/ctypes overhead, per-call MTLBuffer alloc/memcpy, and
    per-op command-buffer sync. Ideal for multi-layer E2E LLM decode benchmarks
    (e.g., 32 layers of Llama-3-8B encoded and executed in a single command buffer).
    """

    def __init__(self) -> None:
        self._lib = _get_lib()
        h = int(self._lib.metal_graph_create())
        if h == 0:
            raise RuntimeError("metal_graph_create failed.")
        self._handle = h
        self._kept_buffers: list = []

    @property
    def handle(self) -> int:
        if self._handle == 0:
            raise RuntimeError("MetalGraph has already been closed.")
        return self._handle

    def __len__(self) -> int:
        return int(self._lib.metal_graph_len(self.handle))

    def clear(self) -> None:
        self._lib.metal_graph_clear(self.handle)
        self._kept_buffers.clear()

    def barrier(self) -> "MetalGraph":
        rc = self._lib.metal_graph_add_barrier(self.handle)
        if rc != 0:
            raise RuntimeError(f"metal_graph_add_barrier failed with rc={rc}")
        return self

    def rmsnorm_rope_kv_quant(
        self,
        q: MetalBuffer,
        k: MetalBuffer,
        v: MetalBuffer,
        w_q: MetalBuffer,
        w_k: MetalBuffer,
        cos: MetalBuffer,
        sin: MetalBuffer,
        positions: MetalBuffer,
        q_out: MetalBuffer,
        k_cache: MetalBuffer,
        v_cache: MetalBuffer,
        k_scale: MetalBuffer,
        v_scale: MetalBuffer,
        eps: float = 1e-6,
    ) -> "MetalGraph":
        B, H_q, H_kv, max_seq, D = _infer_k1_dims(q, k, k_cache)
        rc = self._lib.metal_graph_add_k1(
            self.handle,
            q.handle, k.handle, v.handle, w_q.handle, w_k.handle,
            cos.handle, sin.handle, positions.handle,
            q_out.handle, k_cache.handle, v_cache.handle, k_scale.handle, v_scale.handle,
            B, H_q, H_kv, max_seq, D, float(eps),
        )
        if rc != 0:
            raise RuntimeError(f"metal_graph_add_k1 failed with rc={rc}")
        self._kept_buffers.extend([q, k, v, w_q, w_k, cos, sin, positions, q_out, k_cache, v_cache, k_scale, v_scale])
        return self

    def gqa_decode_int8_kv(
        self,
        q: MetalBuffer,
        k_cache: MetalBuffer,
        v_cache: MetalBuffer,
        k_scale: MetalBuffer,
        v_scale: MetalBuffer,
        seq_lens: MetalBuffer,
        out: MetalBuffer,
        sm_scale: Optional[float] = None,
        num_splits: int = 0,
    ) -> "MetalGraph":
        B, H_q, H_kv, max_seq, D = _infer_k2_dims(q, k_cache)
        scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
        rc = self._lib.metal_graph_add_k2(
            self.handle,
            q.handle, k_cache.handle, v_cache.handle, k_scale.handle, v_scale.handle,
            seq_lens.handle, out.handle,
            B, H_q, H_kv, max_seq, D, int(num_splits), scale,
        )
        if rc != 0:
            raise RuntimeError(f"metal_graph_add_k2 failed with rc={rc}")
        self._kept_buffers.extend([q, k_cache, v_cache, k_scale, v_scale, seq_lens, out])
        return self

    def w4a16_swiglu_gemv(
        self,
        x: MetalBuffer,
        w_gate_q: MetalBuffer,
        s_gate: MetalBuffer,
        z_gate: MetalBuffer,
        w_up_q: MetalBuffer,
        s_up: MetalBuffer,
        z_up: MetalBuffer,
        y: MetalBuffer,
        group_size: int = 128,
    ) -> "MetalGraph":
        B, K, N, K_packed, num_groups = _infer_w4a16_dims(x, w_gate_q, s_gate)
        rc = self._lib.metal_graph_add_k3(
            self.handle,
            x.handle,
            w_gate_q.handle, s_gate.handle, z_gate.handle,
            w_up_q.handle, s_up.handle, z_up.handle,
            y.handle,
            B, K, N, K_packed, int(group_size), num_groups,
        )
        if rc != 0:
            raise RuntimeError(f"metal_graph_add_k3 failed with rc={rc}")
        self._kept_buffers.extend([x, w_gate_q, s_gate, z_gate, w_up_q, s_up, z_up, y])
        return self

    def w4a16_gemv(
        self,
        x: MetalBuffer,
        w_q: MetalBuffer,
        scales: MetalBuffer,
        zeros: MetalBuffer,
        y: MetalBuffer,
        group_size: int = 128,
    ) -> "MetalGraph":
        B, K, N, K_packed, num_groups = _infer_w4a16_dims(x, w_q, scales)
        rc = self._lib.metal_graph_add_w4a16_gemv(
            self.handle,
            x.handle, w_q.handle, scales.handle, zeros.handle, y.handle,
            B, K, N, K_packed, int(group_size), num_groups,
        )
        if rc != 0:
            raise RuntimeError(f"metal_graph_add_w4a16_gemv failed with rc={rc}")
        self._kept_buffers.extend([x, w_q, scales, zeros, y])
        return self

    def rmsnorm(
        self,
        x: MetalBuffer,
        weight: MetalBuffer,
        out: MetalBuffer,
        eps: float = 1e-6,
    ) -> "MetalGraph":
        B, D = _infer_rmsnorm_dims(x)
        rc = self._lib.metal_graph_add_rmsnorm(
            self.handle, x.handle, weight.handle, out.handle, B, D, float(eps)
        )
        if rc != 0:
            raise RuntimeError(f"metal_graph_add_rmsnorm failed with rc={rc}")
        self._kept_buffers.extend([x, weight, out])
        return self

    def residual_add(
        self,
        a: MetalBuffer,
        b: MetalBuffer,
        out: MetalBuffer,
    ) -> "MetalGraph":
        n_elems = int(np.prod(a.shape, dtype=np.int64))
        rc = self._lib.metal_graph_add_residual_add(
            self.handle, a.handle, b.handle, out.handle, n_elems
        )
        if rc != 0:
            raise RuntimeError(f"metal_graph_add_residual_add failed with rc={rc}")
        self._kept_buffers.extend([a, b, out])
        return self

    def residual_rmsnorm(
        self,
        x: MetalBuffer,
        residual: MetalBuffer,
        weight: MetalBuffer,
        res_out: MetalBuffer,
        norm_out: MetalBuffer,
        eps: float = 1e-6,
    ) -> "MetalGraph":
        B, D = _infer_rmsnorm_dims(x)
        rc = self._lib.metal_graph_add_residual_rmsnorm(
            self.handle, x.handle, residual.handle, weight.handle, res_out.handle, norm_out.handle,
            B, D, float(eps),
        )
        if rc != 0:
            raise RuntimeError(f"metal_graph_add_residual_rmsnorm failed with rc={rc}")
        self._kept_buffers.extend([x, residual, weight, res_out, norm_out])
        return self

    def run(
        self,
        *,
        warmup: int = 0,
        iters: int = 1,
        flush_cache: bool = False,
        repeat_in_cmdbuf: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Replay the recorded graph in one MTLCommandBuffer per iteration."""
        n_iters = max(1, int(iters))
        gpu_ms = np.zeros(n_iters, dtype=np.float64)
        wall_ms = np.zeros(n_iters, dtype=np.float64)
        rc = self._lib.metal_graph_run(
            self.handle,
            int(repeat_in_cmdbuf),
            int(warmup),
            n_iters,
            int(bool(flush_cache)),
            gpu_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wall_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"metal_graph_run failed with rc={rc}")
        return gpu_ms, wall_ms

    def run_once(self) -> Tuple[float, float]:
        gpu_ms, wall_ms = self.run(warmup=0, iters=1, flush_cache=False, repeat_in_cmdbuf=1)
        return float(gpu_ms[0]), float(wall_ms[0])

    def close(self) -> None:
        if getattr(self, "_handle", 0):
            try:
                self._lib.metal_graph_destroy(self._handle)
            finally:
                self._handle = 0
                self._kept_buffers.clear()

    def __enter__(self) -> "MetalGraph":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# =============================================================================
# Backward-Compatible Stateless Execution & Benchmark Functions
# =============================================================================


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
    if not (D <= 256 and D % 4 == 0):
        raise AssertionError(f"Metal GQA decode requires D <= 256 and D % 4 == 0, got {D}")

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
