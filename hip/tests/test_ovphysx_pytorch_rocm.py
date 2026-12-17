# Copyright (c) 2026 Youhana Sheriff
# SPDX-License-Identifier: Apache-2.0
#
# End-to-end zero-copy PyTorch-ROCm <-> ovphysx DirectGPU DLPack integration test.
# Verifies that torch.from_dlpack() consumes ovphysx kDLROCM buffers at the exact
# same GPU device pointer, runs PyTorch GPU ops on AMD ROCm, and feeds PyTorch GPU
# tensors back into ovphysx tensor bindings and session writes.
#
# Usage: run with a Python environment that has PyTorch ROCm installed (and
# HSA_OVERRIDE_GFX_VERSION=10.3.0 if PyTorch kernels omit gfx1036).
#
# This file is part of the HIP port and is not part of upstream PhysX.

import gc
from pathlib import Path
import sys

import numpy as np
import torch

import ovphysx
from ovphysx import PhysX, PhysXConfig
from ovphysx.dlpack import DLDeviceType
from ovphysx.population import physics_population_descs
from ovphysx.types import SimObjectType, TensorType
import ovstage


def main() -> int:
    print(f"PyTorch: {torch.__version__}, hip={torch.version.hip}, cuda.is_available={torch.cuda.is_available()}")
    assert torch.version.hip is not None, "Expected a PyTorch ROCm build (torch.version.hip is None)"
    assert torch.cuda.is_available(), "PyTorch ROCm reports no GPU device available"
    print(f"PyTorch GPU 0: {torch.cuda.get_device_name(0)}")

    repo_root = Path(__file__).resolve().parents[2]
    ovphysx_dir = repo_root / "ovphysx"
    schemas_root = ovphysx_dir / "_build" / "physx-usd-schemas"
    schema_dirs = [str(p.parent) for p in schemas_root.rglob("plugInfo.json")]
    ovstage.population.register_usd_schemas(schema_dirs)

    cfg = PhysXConfig(carbonite_overrides={"/physics/suppressReadback": True})
    physx = PhysX(config=cfg)
    stage = ovstage.Stage("hip-pytorch-rocm-dlpack")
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

        # 1. Zero-copy read_sync -> torch.from_dlpack() on AMD ROCm.
        for _ in range(10):
            physx.step_sync(1.0 / 60.0)

        with physx.read_sync(SimObjectType.RIGID_BODY, ["position"]) as r:
            view = r.groups[0].tensors[0]
            assert view.__dlpack_device__() == (DLDeviceType.kDLROCM, 0)
            t_pos = torch.from_dlpack(view)
            assert t_pos.is_cuda, f"Expected ROCm GPU tensor, got {t_pos.device}"
            assert t_pos.data_ptr() == view.ptr, (
                f"Expected zero-copy alias (ptr 0x{view.ptr:x}), got 0x{t_pos.data_ptr():x}"
            )
            assert t_pos.dtype == torch.float32 and t_pos.ndim == 2 and t_pos.shape[1] == 3
            pos_cpu = t_pos.cpu().numpy().copy()
            assert np.all(np.isfinite(pos_cpu))
            # Compute updated positions directly on the AMD GPU with PyTorch.
            offset = torch.tensor([0.0, 0.0, 5.0], dtype=torch.float32, device="cuda")
            target_gpu = (t_pos + offset).contiguous()
            del t_pos, view
        del r
        gc.collect()
        print(f"[PASS] zero-copy torch.from_dlpack() from DirectGPU read_sync (z={pos_cpu[0, 2]:.3f})")

        # 2. Pass PyTorch ROCm GPU tensor back into write_sync via .assign() and verify readback.
        with physx.write_sync(SimObjectType.RIGID_BODY, ["position"]) as w:
            grp = w.groups[0]
            grp.tensors[0].assign(target_gpu)
            w.commit_sync(grp)
        del grp, w

        with physx.read_sync(SimObjectType.RIGID_BODY, ["position"]) as r2:
            t_after = torch.from_dlpack(r2.groups[0].tensors[0])
            assert t_after.is_cuda
            diff = (t_after - target_gpu).abs().max().item()
            assert diff < 1e-4, f"Expected GPU write roundtrip diff < 1e-4, got {diff}"
            del t_after
        del r2
        gc.collect()
        print(f"[PASS] PyTorch ROCm tensor -> write_sync.assign() -> torch.from_dlpack() (max diff={diff:.2e})")

        # 3. Direct PyTorch ROCm GPU tensor into tensor_binding.read() and tensor_binding.write().
        tb = physx.create_tensor_binding(pattern="/World/Cube*", tensor_type=TensorType.RIGID_BODY_POSE)
        assert int(tb.native_device.device_type.value) == DLDeviceType.kDLROCM
        pose_gpu = torch.empty(tb.shape, dtype=torch.float32, device="cuda")
        tb.read(pose_gpu)
        assert torch.isfinite(pose_gpu).all().item()
        pose_gpu[:, 2] += 2.5
        tb.write(pose_gpu)
        pose_check = torch.empty(tb.shape, dtype=torch.float32, device="cuda")
        tb.read(pose_check)
        tb_diff = (pose_check - pose_gpu).abs().max().item()
        assert tb_diff < 1e-4, f"Expected tensor_binding GPU roundtrip diff < 1e-4, got {tb_diff}"
        tb.destroy()
        print(f"[PASS] PyTorch ROCm tensor <-> tensor_binding read/write (max diff={tb_diff:.2e})")

        # 4. Step 30 frames under gravity and verify PyTorch sees falling bodies.
        z_before = pose_check[:, 2].mean().item()
        for _ in range(30):
            physx.step_sync(1.0 / 60.0)
        with physx.read_sync(SimObjectType.RIGID_BODY, ["position"]) as r3:
            t_fell = torch.from_dlpack(r3.groups[0].tensors[0])
            z_after = t_fell[:, 2].mean().item()
            del t_fell
        del r3
        gc.collect()
        assert z_after < z_before - 1.0, f"Expected fall under gravity: {z_before:.3f} -> {z_after:.3f}"
        print(f"[PASS] closed-loop PyTorch ROCm GPU step (mean z: {z_before:.3f} -> {z_after:.3f})")
    finally:
        physx.wait_task(physx.detach_ovstage())
        stage.destroy()
        physx.destroy()

    print("ALL PYTORCH ROCM DLPACK CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
