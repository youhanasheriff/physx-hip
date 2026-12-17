# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# @implements REQ-PYTHON-BINDING-SYNC-001
# @covers AC-1 AC-2 AC-3

"""
DLPack utility functions for tensor interoperability.

Internal module - not part of the public API.
"""

import ctypes
from ctypes import POINTER, c_int64, c_void_p

from .dlpack import (
    DLDataType,
    DLDataTypeCode,
    DLDevice,
    DLDeviceType,
    DLManagedTensor,
    DLTensor,
    PyCapsule_GetPointer,
    PyCapsule_IsValid,
)

# Match omni::physics::tensors::kMaxDimensions in TensorDesc.h.
_MAX_TENSOR_RANK = 8


def _validate_c_contiguous_layout(dl_tensor: DLTensor) -> None:
    """Validate that DLTensor strides describe C-contiguous layout."""
    ndim = dl_tensor.ndim
    if ndim <= 0 or ndim > _MAX_TENSOR_RANK:
        raise ValueError(f"Tensor rank must be between 1 and {_MAX_TENSOR_RANK}, got {ndim}")
    if not dl_tensor.shape:
        raise ValueError("Tensor shape must not be null")
    if not dl_tensor.strides:
        return

    # Any zero-sized dim makes the tensor empty, so contiguity holds trivially.
    # NumPy reports stride 0 for the dims outside a zero-sized one, which would
    # otherwise fail the per-dim stride check below.
    if any(dl_tensor.shape[i] == 0 for i in range(ndim)):
        return

    expected_stride = 1
    for dim_idx in range(ndim - 1, -1, -1):
        dim = dl_tensor.shape[dim_idx]

        # Dim of size 1 has irrelevant stride and contributes a factor of 1
        # to expected_stride, so skip.
        if dim == 1:
            continue

        if dl_tensor.strides[dim_idx] != expected_stride:
            raise ValueError(
                "Tensor must be C-contiguous (row-major). Call .contiguous() on a PyTorch tensor before passing it."
            )

        expected_stride *= dim


def copy_dltensor(dl_tensor: DLTensor) -> DLTensor:
    """Copy DLTensor metadata without taking ownership of its data buffer."""
    copied = DLTensor.from_buffer_copy(dl_tensor)
    shape = (c_int64 * dl_tensor.ndim)(*(dl_tensor.shape[i] for i in range(dl_tensor.ndim)))
    copied.shape = ctypes.cast(shape, POINTER(c_int64))

    strides = None
    if dl_tensor.strides:
        strides = (c_int64 * dl_tensor.ndim)(*(dl_tensor.strides[i] for i in range(dl_tensor.ndim)))
        copied.strides = ctypes.cast(strides, POINTER(c_int64))

    copied._keepalive = (shape, strides)
    return copied


# Modified for the HIP port: lazy ROCm HIP runtime loader and zero-copy DLPackTensorView for kDLROCM/CPU.
_hip_runtime = None
_hip_runtime_checked = False
_HIP_MEMCPY_H2D = 1
_HIP_MEMCPY_D2H = 2
_HIP_MEMCPY_D2D = 3


def _get_hip_runtime():
    """Return a ctypes handle to libamdhip64, or None when HIP is unavailable."""
    global _hip_runtime, _hip_runtime_checked
    if _hip_runtime_checked:
        return _hip_runtime
    _hip_runtime_checked = True
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            lib = ctypes.CDLL(name)
            lib.hipMemcpy.argtypes = [c_void_p, c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.hipMemcpy.restype = ctypes.c_int
            lib.hipStreamSynchronize.argtypes = [c_void_p]
            lib.hipStreamSynchronize.restype = ctypes.c_int
            lib.hipDeviceSynchronize.argtypes = []
            lib.hipDeviceSynchronize.restype = ctypes.c_int
            lib.hipEventSynchronize.argtypes = [c_void_p]
            lib.hipEventSynchronize.restype = ctypes.c_int
            lib.hipSetDevice.argtypes = [ctypes.c_int]
            lib.hipSetDevice.restype = ctypes.c_int
            _hip_runtime = lib
            return lib
        except OSError:
            continue
    return None


_PyCapsule_Destructor = ctypes.CFUNCTYPE(None, c_void_p)
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [c_void_p, ctypes.c_char_p, _PyCapsule_Destructor]
_PyCapsule_New.restype = ctypes.py_object

_PyCapsule_IsValid_Raw = ctypes.CFUNCTYPE(ctypes.c_int, c_void_p, ctypes.c_char_p)(
    ("PyCapsule_IsValid", ctypes.pythonapi)
)
_PyCapsule_GetPointer_Raw = ctypes.CFUNCTYPE(c_void_p, c_void_p, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)

_DL_DELETER_TYPE = ctypes.CFUNCTYPE(None, c_void_p)
_LIVE_DLPACK_EXPORTS: dict[int, tuple] = {}


@_DL_DELETER_TYPE
def _dlpack_managed_deleter(managed_ptr: int) -> None:
    entry = _LIVE_DLPACK_EXPORTS.pop(int(managed_ptr), None)
    if entry is not None:
        release_cb = entry[-1]
        if release_cb is not None:
            release_cb()


@_PyCapsule_Destructor
def _dlpack_capsule_destructor(capsule_ptr: int) -> None:
    if _PyCapsule_IsValid_Raw(capsule_ptr, b"dltensor") == 1:
        ptr = _PyCapsule_GetPointer_Raw(capsule_ptr, b"dltensor")
        if ptr:
            _dlpack_managed_deleter(int(ptr))


_DLPACK_NUMPY_DTYPES = {
    (DLDataTypeCode.kDLFloat, 32): "float32",
    (DLDataTypeCode.kDLFloat, 64): "float64",
    (DLDataTypeCode.kDLInt, 64): "int64",
    (DLDataTypeCode.kDLInt, 32): "int32",
    (DLDataTypeCode.kDLInt, 8): "int8",
    (DLDataTypeCode.kDLUInt, 64): "uint64",
    (DLDataTypeCode.kDLUInt, 32): "uint32",
    (DLDataTypeCode.kDLUInt, 8): "uint8",
    (DLDataTypeCode.kDLBool, 8): "bool",
}


class DLPackTensorView:
    """Zero-copy DLPack view over a kDLROCM or kDLCPU native buffer.

    Implements ``__dlpack__`` / ``__dlpack_device__`` (for zero-copy handoff to
    PyTorch-ROCm, JAX-ROCm, CuPy-ROCm, or NumPy), plus ``.numpy()`` and ``.assign(src)``
    without requiring NVIDIA Warp.
    """

    def __init__(
        self,
        *,
        ptr: int,
        shape: tuple[int, ...],
        dtype_code: int,
        dtype_bits: int,
        device_type: int,
        device_id: int = 0,
        on_release=None,
        keepalive=None,
    ):
        self.ptr = int(ptr)
        self.shape = tuple(int(s) for s in shape)
        self._dtype_code = int(dtype_code)
        self._dtype_bits = int(dtype_bits)
        self._device_type = int(device_type)
        self._device_id = int(device_id)
        self._on_release = on_release
        self._keepalive = keepalive
        self._released = False
        self._host = self._device_type in (DLDeviceType.kDLCPU, DLDeviceType.kDLROCMHost, DLDeviceType.kDLCUDAHost)
        self._sdk = getattr(on_release, "_sdk", None) if on_release is not None else None
        if self._on_release is not None and self.size > 0 and self.ptr:
            self._on_release.retain(self._host)
        else:
            self._released = True

    @property
    def size(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        return self.size * (self._dtype_bits // 8)

    @property
    def dtype(self) -> str:
        return _DLPACK_NUMPY_DTYPES.get((self._dtype_code, self._dtype_bits), f"code{self._dtype_code}_{self._dtype_bits}")

    @property
    def device(self) -> str:
        if self._device_type == DLDeviceType.kDLROCM:
            return f"rocm:{self._device_id}"
        if self._device_type == DLDeviceType.kDLCPU:
            return "cpu"
        return f"device{self._device_type}:{self._device_id}"

    @property
    def is_rocm(self) -> bool:
        return self._device_type == DLDeviceType.kDLROCM

    def __del__(self) -> None:
        if not self._released and self._on_release is not None:
            self._released = True
            self._on_release.release_borrow(host=self._host)

    def __dlpack_device__(self) -> tuple[int, int]:
        return (self._device_type, self._device_id)

    def __dlpack__(self, *, stream=None):
        if self.is_rocm and stream not in (None, -1, 0, 1):
            hip = _get_hip_runtime()
            if hip is not None:
                hip.hipStreamSynchronize(None)
        ndim = len(self.shape)
        shape_arr = (c_int64 * ndim)(*self.shape) if ndim > 0 else None
        strides_list = []
        stride = 1
        for d in reversed(self.shape):
            strides_list.append(stride)
            stride *= max(d, 1)
        strides_list.reverse()
        strides_arr = (c_int64 * ndim)(*strides_list) if ndim > 0 else None

        managed = DLManagedTensor()
        managed.dl_tensor.data = c_void_p(self.ptr)
        managed.dl_tensor.device = DLDevice(DLDeviceType(self._device_type), self._device_id)
        managed.dl_tensor.ndim = ndim
        managed.dl_tensor.dtype = DLDataType(DLDataTypeCode(self._dtype_code), self._dtype_bits, 1)
        managed.dl_tensor.shape = ctypes.cast(shape_arr, POINTER(c_int64)) if shape_arr is not None else None
        managed.dl_tensor.strides = ctypes.cast(strides_arr, POINTER(c_int64)) if strides_arr is not None else None
        managed.dl_tensor.byte_offset = 0
        managed.manager_ctx = None
        managed.deleter = _dlpack_managed_deleter

        release_cb = None
        if self._on_release is not None and self.size > 0 and self.ptr:
            self._on_release.retain(self._host)
            host = self._host
            rel = self._on_release
            sdk = self._sdk

            def _drop(r=rel, h=host, _s=sdk):
                r.release_borrow(host=h)

            release_cb = _drop

        managed_addr = ctypes.addressof(managed)
        _LIVE_DLPACK_EXPORTS[managed_addr] = (managed, shape_arr, strides_arr, self._keepalive, release_cb)
        return _PyCapsule_New(c_void_p(managed_addr), b"dltensor", _dlpack_capsule_destructor)

    def numpy(self):
        """Return a host NumPy array with the tensor's contents."""
        import numpy as np

        np_dtype = np.dtype(self.dtype)
        out = np.empty(self.shape, dtype=np_dtype)
        if self.nbytes == 0:
            return out
        if self._host:
            ctypes.memmove(out.ctypes.data, self.ptr, self.nbytes)
            return out
        hip = _get_hip_runtime()
        if hip is None:
            raise RuntimeError("libamdhip64 is required to copy ROCm tensor contents to NumPy")
        err = hip.hipMemcpy(c_void_p(out.ctypes.data), c_void_p(self.ptr), self.nbytes, _HIP_MEMCPY_D2H)
        if err != 0:
            raise RuntimeError(f"hipMemcpy(D2H) failed with HIP error {err}")
        return out

    def assign(self, src) -> None:
        """Copy data from a NumPy array or __dlpack__ CPU/ROCm source into this view."""
        if self.nbytes == 0:
            return
        dl_src, keepalive = acquire_dltensor(src, synchronize=True)
        try:
            src_total = 1
            for i in range(int(dl_src.ndim)):
                src_total *= int(dl_src.shape[i])
            src_bytes = src_total * (int(dl_src.dtype.bits) // 8) * (int(dl_src.dtype.lanes) or 1)
            if src_bytes != self.nbytes:
                raise ValueError(f"Source byte size {src_bytes} does not match target byte size {self.nbytes}")
            src_ptr = int(dl_src.data) + int(dl_src.byte_offset)
            src_dev = int(dl_src.device.device_type.value)
            src_is_host = src_dev in (DLDeviceType.kDLCPU, DLDeviceType.kDLROCMHost, DLDeviceType.kDLCUDAHost)
            if self._host and src_is_host:
                ctypes.memmove(self.ptr, src_ptr, self.nbytes)
                return
            hip = _get_hip_runtime()
            if hip is None:
                raise RuntimeError("libamdhip64 is required to copy ROCm tensor data")
            if self._host and not src_is_host:
                kind = _HIP_MEMCPY_D2H
            elif not self._host and src_is_host:
                kind = _HIP_MEMCPY_H2D
            else:
                kind = _HIP_MEMCPY_D2D
            err = hip.hipMemcpy(c_void_p(self.ptr), c_void_p(src_ptr), self.nbytes, kind)
            if err != 0:
                raise RuntimeError(f"hipMemcpy(kind={kind}) failed with HIP error {err}")
        finally:
            del keepalive


def synchronize_tensor_producer(obj) -> object | None:
    """Wait for producer work and return any capsule acquired for stream handoff."""
    is_warp = type(obj).__module__.partition(".")[0] == "warp"
    if is_warp:
        if not getattr(getattr(obj, "device", None), "is_cuda", False):
            return None
        device = obj.device
    else:
        if not hasattr(obj, "__dlpack__") or not hasattr(obj, "__dlpack_device__"):
            return None
        device_type, device_id = obj.__dlpack_device__()
        # Modified for the HIP port: synchronize kDLROCM DLPack producers via HIP without Warp.
        # Per the DLPack spec (and PyTorch-ROCm), stream=0 is the ROCm default stream (stream=1 is rejected).
        if device_type == DLDeviceType.kDLROCM:
            try:
                capsule = obj.__dlpack__(stream=0)
            except TypeError:
                capsule = obj.__dlpack__()
            hip = _get_hip_runtime()
            if hip is not None:
                hip.hipSetDevice(int(device_id))
                err = hip.hipStreamSynchronize(None)
                if err != 0:
                    raise RuntimeError(f"HIP producer stream synchronize failed on rocm:{device_id} (error {err})")
            return capsule
        if device_type not in (DLDeviceType.kDLCUDA, DLDeviceType.kDLCUDAManaged):
            return None
        device = f"cuda:{device_id}"
    import warp as wp

    # PhysX may use another CUDA context. Finish the producer's handoff on
    # Warp's stream before native access; retain the original capsule metadata.
    stream = wp.get_stream(device)
    capsule = None
    try:
        with wp.ScopedDevice(stream.device):
            if not is_warp:
                capsule = obj.__dlpack__(stream=int(stream.cuda_stream or 1))
            ready = stream.record_event()
            wp.synchronize_event(ready)
            # Check this handoff, not work another caller enqueues after it.
            # Warp logs CUDA wait errors, so require completion before proceeding.
            if not ready.is_complete:
                raise RuntimeError(f"CUDA producer work on {stream.device} did not complete")
        return capsule
    finally:
        del capsule


def _dlpack_on_cuda(obj) -> bool:
    """Whether a __dlpack__ exporter's tensor lives in CUDA or ROCm device memory."""
    # Modified for the HIP port: recognize kDLROCM as a GPU DLPack device.
    device = getattr(obj, "__dlpack_device__", None)
    return device is not None and device()[0] in (
        DLDeviceType.kDLCUDA,
        DLDeviceType.kDLCUDAManaged,
        DLDeviceType.kDLROCM,
    )


def acquire_dltensor(obj, *, synchronize: bool = True) -> tuple[DLTensor, object | None]:
    """Extract DLTensor and a keepalive reference (if needed).

    For objects implementing __dlpack__(), the returned DLTensor points into a
    DLManagedTensor owned by a Python capsule. The capsule must stay alive
    until the native call completes.

    Args:
        obj: DLTensor, object with __dlpack__(), or numpy-like array
        synchronize: Wait on the host for the producer first, as
            ``synchronize_tensor_producer`` does. Pass False when the native call is itself
            ordered after the stream that produced ``obj``: then a CUDA tensor is exported
            with DLPack's no-synchronization stream, -1, and nothing is waited for.

    Returns:
        Tuple of (DLTensor, keepalive_object). The keepalive_object must be
        kept alive for the duration of any C calls using the DLTensor.
    """
    if isinstance(obj, DLTensor):
        return obj, None

    capsule = synchronize_tensor_producer(obj) if synchronize else None

    # __dlpack__ protocol (NumPy >= 1.22, PyTorch, etc.)
    if hasattr(obj, "__dlpack__"):
        if capsule is None:
            unordered = not synchronize and _dlpack_on_cuda(obj)
            capsule = obj.__dlpack__(stream=-1) if unordered else obj.__dlpack__()
        try:
            if PyCapsule_IsValid(capsule, b"dltensor") != 1:
                raise TypeError("__dlpack__() did not return a valid 'dltensor' capsule")
            managed_ptr = PyCapsule_GetPointer(capsule, b"dltensor")
            if not managed_ptr:
                raise TypeError("Failed to extract DLManagedTensor from capsule")
            managed = ctypes.cast(managed_ptr, POINTER(DLManagedTensor)).contents
            _validate_c_contiguous_layout(managed.dl_tensor)
            return managed.dl_tensor, capsule
        finally:
            del capsule

    # NumPy-like
    if hasattr(obj, "__array_interface__"):
        import numpy as np

        arr = np.asarray(obj)
        return numpy_to_dltensor(arr), None

    raise TypeError(
        f"Object of type {type(obj).__name__} is not DLPack-compatible. "
        "Pass a NumPy array, PyTorch tensor, or object with __dlpack__ method."
    )


def numpy_to_dltensor(arr) -> DLTensor:
    """Convert NumPy array to DLTensor.

    The returned DLTensor has a _keepalive attribute that holds references to
    the underlying data buffers. The caller must keep the DLTensor alive for
    the duration of any C calls using it.

    Args:
        arr: NumPy array (must be C-contiguous)

    Returns:
        DLTensor with _keepalive attribute containing references that must
        stay alive during C calls.
    """
    import numpy as np

    if not arr.flags["C_CONTIGUOUS"]:
        raise ValueError("Array must be C-contiguous")

    dl_tensor = DLTensor()
    dl_tensor.data = arr.ctypes.data_as(c_void_p)
    dl_tensor.ndim = arr.ndim

    # The shape array must stay alive for the duration of the C call.
    shape_array = (c_int64 * arr.ndim)(*arr.shape)
    dl_tensor.shape = ctypes.cast(shape_array, POINTER(c_int64))

    # Strides converted from bytes to elements. The array must stay alive for the duration of the C call.
    strides_array = (c_int64 * arr.ndim)(*[s // arr.itemsize for s in arr.strides])
    dl_tensor.strides = ctypes.cast(strides_array, POINTER(c_int64))

    dl_tensor.device = DLDevice()
    dl_tensor.device.device_type = DLDeviceType.kDLCPU
    dl_tensor.device.device_id = 0

    dl_tensor.dtype = DLDataType()
    if arr.dtype == np.float32:
        dl_tensor.dtype.code = DLDataTypeCode.kDLFloat
        dl_tensor.dtype.bits = 32
    elif arr.dtype == np.int32:
        dl_tensor.dtype.code = DLDataTypeCode.kDLInt
        dl_tensor.dtype.bits = 32
    elif arr.dtype == np.float64:
        dl_tensor.dtype.code = DLDataTypeCode.kDLFloat
        dl_tensor.dtype.bits = 64
    elif arr.dtype == np.bool_:
        dl_tensor.dtype.code = DLDataTypeCode.kDLBool
        dl_tensor.dtype.bits = 8
    elif arr.dtype == np.uint8:
        dl_tensor.dtype.code = DLDataTypeCode.kDLUInt
        dl_tensor.dtype.bits = 8
    elif arr.dtype == np.int64:
        dl_tensor.dtype.code = DLDataTypeCode.kDLInt
        dl_tensor.dtype.bits = 64
    elif arr.dtype == np.uint64:
        dl_tensor.dtype.code = DLDataTypeCode.kDLUInt
        dl_tensor.dtype.bits = 64
    elif arr.dtype == np.uint32:
        dl_tensor.dtype.code = DLDataTypeCode.kDLUInt
        dl_tensor.dtype.bits = 32
    else:
        raise ValueError(f"Unsupported dtype: {arr.dtype}")
    dl_tensor.dtype.lanes = 1

    dl_tensor.byte_offset = 0

    # Store references on the tensor to prevent GC during C call
    dl_tensor._keepalive = (arr, shape_array, strides_array)

    return dl_tensor
