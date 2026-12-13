"""Workstation GPU checks for the continuation campaign."""
import ctypes
import os
import re
import subprocess
import uuid

from mibot.utils.joint_fk_contract import parent as p

STARTUP_FREE_MIB = 16384
GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)


def shared_gpu(index, *, expected_uuid=None, min_free=STARTUP_FREE_MIB, log_processes=False):
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    matches = [list(map(str.strip, line.split(","))) for line in rows if line.split(",")[0].strip() == str(index)]
    p.require(len(matches) == 1 and len(matches[0]) == 5, f"Unknown or ambiguous physical GPU {index}")
    _, gpu_uuid, name, free, total = matches[0]
    p.require(GPU_UUID.fullmatch(gpu_uuid) is not None and (expected_uuid is None or expected_uuid == gpu_uuid),
              f"Physical GPU {index} UUID mismatch: found {gpu_uuid}, expected {expected_uuid}")
    p.require("RTX A5000" in name, f"Physical GPU {index} is {name}; RTX A5000 required")
    p.require(int(free) >= min_free, f"GPU {index} has {free} MiB free; requires {min_free} MiB")
    if log_processes:
        # The device report includes graphics and compute processes. Occupancy is informational.
        report = subprocess.run(["nvidia-smi", "-i", gpu_uuid], capture_output=True, text=True, check=False)
        details = report.stdout if report.returncode == 0 else report.stderr
        print(f"GPU {index} {gpu_uuid} free={free}/{total} MiB; existing processes allowed\n{details}", flush=True)
    return dict(uuid=gpu_uuid, name=name, free_mib=int(free), total_mib=int(total))


def cuda_device_uuid(torch):
    properties = torch.cuda.get_device_properties(0)
    value = getattr(properties, "uuid", None)
    if value is not None:
        return "GPU-" + str(uuid.UUID(str(value).removeprefix("GPU-")))
    # Some supported Torch builds omit the UUID from _CudaDeviceProperties.
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    data = (ctypes.c_ubyte * 16)()
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None) or driver.cuDeviceGetUuid
    p.require(driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(device), 0) == 0
              and get_uuid(ctypes.byref(data), device) == 0, "Could not read CUDA logical device 0 UUID")
    return "GPU-" + str(uuid.UUID(bytes=bytes(data)))


def verify_worker_gpu(torch, plan):
    expected = plan["gpu_uuid"]
    p.require(os.getenv("CUDA_VISIBLE_DEVICES") == expected and torch.cuda.device_count() == 1,
              f"Worker must see exactly its assigned GPU UUID {expected}")
    actual = cuda_device_uuid(torch)
    p.require(actual.lower() == expected.lower(), f"CUDA logical device 0 UUID {actual} differs from {expected}")
    return shared_gpu(plan["gpu"], expected_uuid=expected, min_free=plan["startup_free_mib"], log_processes=True)
