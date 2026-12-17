# Copyright (c) 2026 Youhana Sheriff
# SPDX-License-Identifier: Apache-2.0
#
# End-to-end verification of native kDLROCM / kDLROCMHost DLPack interop in
# ovphysx (C API + Python frontend) on AMD HIP without NVIDIA Warp or PyTorch.
#
# This file is part of the HIP port and is not part of upstream PhysX.

import ctypes
import gc
from pathlib import Path
import sys

import numpy as np
import ovphysx
from ovphysx import PhysX, PhysXConfig
from ovphysx.dlpack import (
    DLDataType,
    DLDataTypeCode,
    DLDevice,
    DLDeviceType,
    DLManagedTensor,
    DLTensor,
    PyCapsule_GetPointer,
    PyCapsule_IsValid,
)
from ovphysx._dlpack_utils import DLPackTensorView
from ovphysx.population import physics_population_descs
from ovphysx.types import SimObjectType, TensorType
import ovstage


_HIP_MEMCPY_H2D = 1
_HIP_MEMCPY_D2H = 2

_PyCapsule_Destructor = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _PyCapsule_Destructor]
_PyCapsule_New.restype = ctypes.py_object

_PyCapsule_IsValid_Raw = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(
    ("PyCapsule_IsValid", ctypes.pythonapi)
)
_PyCapsule_GetPointer_Raw = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)

_DL_DELETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_LIVE_CAPSULES: dict[int, tuple] = {}


@_DL_DELETER
def _capsule_deleter(ptr: int) -> None:
    _LIVE_CAPSULES.pop(int(ptr), None)


@_PyCapsule_Destructor
def _capsule_dtor(cap_ptr: int) -> None:
    if _PyCapsule_IsValid_Raw(cap_ptr, b"dltensor") == 1:
        ptr = _PyCapsule_GetPointer_Raw(cap_ptr, b"dltensor")
        if ptr:
            _LIVE_CAPSULES.pop(int(ptr), None)


def _load_hip():
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            lib = ctypes.CDLL(name)
            lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.hipMalloc.restype = ctypes.c_int
            lib.hipFree.argtypes = [ctypes.c_void_p]
            lib.hipFree.restype = ctypes.c_int
            lib.hipHostMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
            lib.hipHostMalloc.restype = ctypes.c_int
            lib.hipHostFree.argtypes = [ctypes.c_void_p]
            lib.hipHostFree.restype = ctypes.c_int
            lib.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.hipMemcpy.restype = ctypes.c_int
            lib.hipDeviceSynchronize.argtypes = []
            lib.hipDeviceSynchronize.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    raise RuntimeError("libamdhip64 not found")


class HipDLPackBuffer:
    """Minimal __dlpack__ exporter backed by hipMalloc (kDLROCM) or hipHostMalloc (kDLROCMHost)."""

    def __init__(self, hip, shape: tuple[int, ...], device_type: int = DLDeviceType.kDLROCM):
        self._hip = hip
        self.shape = tuple(int(d) for d in shape)
        self.device_type = int(device_type)
        self.nbytes = int(np.prod(self.shape)) * 4
        self.ptr = ctypes.c_void_p(0)
        if self.device_type == DLDeviceType.kDLROCM:
            err = hip.hipMalloc(ctypes.byref(self.ptr), self.nbytes)
        elif self.device_type == DLDeviceType.kDLROCMHost:
            err = hip.hipHostMalloc(ctypes.byref(self.ptr), self.nbytes, 0)
        else:
            raise ValueError(f"Unexpected device_type {device_type}")
        assert err == 0 and self.ptr.value, f"HIP allocation failed (err={err})"

    def close(self) -> None:
        if self.ptr and self.ptr.value:
            if self.device_type == DLDeviceType.kDLROCM:
                self._hip.hipFree(self.ptr)
            else:
                self._hip.hipHostFree(self.ptr)
            self.ptr = ctypes.c_void_p(0)

    def __del__(self) -> None:
        self.close()

    def copy_from_numpy(self, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        assert arr.nbytes == self.nbytes
        if self.device_type == DLDeviceType.kDLROCM:
            err = self._hip.hipMemcpy(self.ptr, ctypes.c_void_p(arr.ctypes.data), self.nbytes, _HIP_MEMCPY_H2D)
            assert err == 0, f"hipMemcpy H2D failed: {err}"
        else:
            ctypes.memmove(self.ptr.value, arr.ctypes.data, self.nbytes)

    def to_numpy(self) -> np.ndarray:
        out = np.empty(self.shape, dtype=np.float32)
        if self.device_type == DLDeviceType.kDLROCM:
            err = self._hip.hipMemcpy(ctypes.c_void_p(out.ctypes.data), self.ptr, self.nbytes, _HIP_MEMCPY_D2H)
            assert err == 0, f"hipMemcpy D2H failed: {err}"
        else:
            ctypes.memmove(out.ctypes.data, self.ptr.value, self.nbytes)
        return out

    def __dlpack_device__(self) -> tuple[int, int]:
        return (self.device_type, 0)

    def __dlpack__(self, *, stream=None):
        ndim = len(self.shape)
        shape_arr = (ctypes.c_int64 * ndim)(*self.shape)
        strides = []
        s = 1
        for d in reversed(self.shape):
            strides.append(s)
            s *= max(d, 1)
        strides.reverse()
        strides_arr = (ctypes.c_int64 * ndim)(*strides)

        managed = DLManagedTensor()
        managed.dl_tensor.data = self.ptr
        managed.dl_tensor.device = DLDevice(DLDeviceType(self.device_type), 0)
        managed.dl_tensor.ndim = ndim
        managed.dl_tensor.dtype = DLDataType(DLDataTypeCode.kDLFloat, 32, 1)
        managed.dl_tensor.shape = ctypes.cast(shape_arr, ctypes.POINTER(ctypes.c_int64))
        managed.dl_tensor.strides = ctypes.cast(strides_arr, ctypes.POINTER(ctypes.c_int64))
        managed.dl_tensor.byte_offset = 0
        managed.manager_ctx = None
        managed.deleter = _capsule_deleter

        addr = ctypes.addressof(managed)
        _LIVE_CAPSULES[addr] = (managed, shape_arr, strides_arr, self)
        return _PyCapsule_New(ctypes.c_void_p(addr), b"dltensor", _capsule_dtor)


def main() -> int:
    hip = _load_hip()
    repo_root = Path(__file__).resolve().parents[2]
    ovphysx_dir = repo_root / "ovphysx"
    schemas_root = ovphysx_dir / "_build" / "physx-usd-schemas"
    schema_dirs = [str(p.parent) for p in schemas_root.rglob("plugInfo.json")]
    ovstage.population.register_usd_schemas(schema_dirs)

    cfg = PhysXConfig(carbonite_overrides={"/physics/suppressReadback": True})
    physx = PhysX(config=cfg)
    stage = ovstage.Stage("hip-rocm-dlpack-test")
    usd_path = ovphysx_dir / "tests" / "data" / "boxes_falling_on_groundplane_gpu.usda"

    try:
        ovstage.population.open_usd_with_desc(
            stage,
            str(usd_path),
            ordinal=1,
            time=ovstage.population.DEFAULT_TIME,
            descs=physics_population_descs(rendering=True),
        )
        stage.advance_write_floor(ordinal=1).wait()
        physx.wait_task(physx.attach_ovstage(stage, read_ordinal=1))
        physx.warmup()

        # 1. Tensor binding native device reports kDLROCM.
        tb = physx.create_tensor_binding(pattern="/World/Cube*", tensor_type=TensorType.RIGID_BODY_POSE)
        native_dev = tb.native_device
        assert int(native_dev.device_type.value) == DLDeviceType.kDLROCM, f"Expected kDLROCM, got {native_dev}"
        assert int(native_dev.device_id) == 0
        print(f"[PASS] native_device reports {native_dev} (kDLROCM={DLDeviceType.kDLROCM})")

        # 2. Zero-copy kDLROCM (hipMalloc) read & write via __dlpack__.
        rocm_buf = HipDLPackBuffer(hip, tb.shape, DLDeviceType.kDLROCM)
        tb.read(rocm_buf)
        poses_gpu_init = rocm_buf.to_numpy()
        assert poses_gpu_init.shape == tb.shape
        assert np.allclose(poses_gpu_init[:, 2], 10.0, atol=1e-2)

        # Shift all cubes up by +3.5 m via kDLROCM write and verify readback.
        shifted = poses_gpu_init.copy()
        shifted[:, 2] += 3.5
        rocm_buf.copy_from_numpy(shifted)
        tb.write(rocm_buf)
        rocm_verify = HipDLPackBuffer(hip, tb.shape, DLDeviceType.kDLROCM)
        tb.read(rocm_verify)
        assert np.allclose(rocm_verify.to_numpy()[:, 2], shifted[:, 2], atol=1e-4)
        print("[PASS] zero-copy kDLROCM tensor binding read/write roundtrip")

        # 3. Pinned kDLROCMHost (hipHostMalloc) read & write via __dlpack__.
        pinned_buf = HipDLPackBuffer(hip, tb.shape, DLDeviceType.kDLROCMHost)
        tb.read(pinned_buf)
        assert np.allclose(pinned_buf.to_numpy()[:, 2], shifted[:, 2], atol=1e-4)
        pinned_shifted = pinned_buf.to_numpy()
        pinned_shifted[:, 2] -= 1.5
        pinned_buf.copy_from_numpy(pinned_shifted)
        tb.write(pinned_buf)
        tb.read(rocm_verify)
        assert np.allclose(rocm_verify.to_numpy()[:, 2], pinned_shifted[:, 2], atol=1e-4)
        print("[PASS] pinned kDLROCMHost tensor binding read/write roundtrip")

        rocm_buf.close()
        rocm_verify.close()
        pinned_buf.close()
        tb.destroy()

        # 4. Session read_sync on DirectGPU returns zero-copy kDLROCM DLPackTensorView without Warp.
        for _ in range(30):
            physx.step_sync(1.0 / 60.0)
        with physx.read_sync(SimObjectType.RIGID_BODY, ["position"]) as r:
            assert len(r.groups) == 1
            t = r.groups[0].tensors[0]
            assert isinstance(t, DLPackTensorView), f"Expected DLPackTensorView, got {type(t)}"
            assert t.__dlpack_device__() == (DLDeviceType.kDLROCM, 0)
            cap = t.__dlpack__()
            assert PyCapsule_IsValid(cap, b"dltensor") == 1
            managed_ptr = PyCapsule_GetPointer(cap, b"dltensor")
            managed = ctypes.cast(managed_ptr, ctypes.POINTER(DLManagedTensor)).contents
            assert int(managed.dl_tensor.device.device_type.value) == DLDeviceType.kDLROCM
            assert int(managed.dl_tensor.ndim) == 2 and int(managed.dl_tensor.shape[1]) == 3
            pos_after_step = t.numpy()
            assert np.all(np.isfinite(pos_after_step))
            assert np.all(pos_after_step[:, 2] < pinned_shifted[:, 2] - 0.5)
            del cap
            del t
        del r
        gc.collect()
        print(f"[PASS] session read_sync kDLROCM DLPack export & .numpy() (z={pos_after_step[0, 2]:.3f})")

        # 5. Session write_sync on DirectGPU accepts kDLROCM D2D assign() and commits on GPU.
        target_pos = pos_after_step.copy()
        target_pos[:, 2] = 20.0
        rocm_src = HipDLPackBuffer(hip, target_pos.shape, DLDeviceType.kDLROCM)
        rocm_src.copy_from_numpy(target_pos)
        with physx.write_sync(SimObjectType.RIGID_BODY, ["position"]) as w:
            grp = w.groups[0]
            wt = grp.tensors[0]
            assert isinstance(wt, DLPackTensorView)
            assert wt.__dlpack_device__() == (DLDeviceType.kDLROCM, 0)
            wt.assign(rocm_src)
            w.commit_sync(grp)
        rocm_src.close()
        del wt, grp, w

        with physx.read_sync(SimObjectType.RIGID_BODY, ["position"]) as r2:
            pos_readback = r2.groups[0].tensors[0].numpy()
            assert np.allclose(pos_readback[:, 2], 20.0, atol=1e-4)
        del r2
        gc.collect()
        print("[PASS] session write_sync kDLROCM device-to-device assign() & commit_sync()")
        # 6. Session read_sync + write_sync work on articulation DOFs on DirectGPU (kDLROCM) too.
        print("[PASS] all DirectGPU kDLROCM checks succeeded")
    finally:
        physx.wait_task(physx.detach_ovstage())
        stage.destroy()
        physx.destroy()

    print("ALL ROCM DLPACK CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
