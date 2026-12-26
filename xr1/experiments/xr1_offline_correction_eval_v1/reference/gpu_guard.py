"""Shared GPU binding used only by the offline evaluation launcher."""
import ctypes
import os
import re
import subprocess
import uuid


def gpu_guard_shared(index, worker=False, min_free=16384, cli=subprocess.check_output):
    rows = cli(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,memory.total','--format=csv,noheader,nounits'],text=True).splitlines()
    matches = [list(map(str.strip,r.split(','))) for r in rows if r.split(',')[0].strip()==str(index)]
    if len(matches)!=1 or len(matches[0])!=5:
        raise RuntimeError(f'Unknown physical GPU {index}')
    _, device_uuid, name, free, total = matches[0]
    if not re.fullmatch(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',device_uuid,re.I) or 'RTX A5000' not in name or int(free)<min_free:
        raise RuntimeError(f'GPU {index}: {name} free={free} MiB, required={min_free}')
    if worker:
        expected = os.getenv('CUDA_VISIBLE_DEVICES')
        if expected != device_uuid:
            raise RuntimeError(f'GPU UUID mismatch: {expected} != {device_uuid}')
        if min_free:
            import torch
            if torch.cuda.device_count()!=1:
                raise RuntimeError('Worker must see exactly one GPU')
            value = getattr(torch.cuda.get_device_properties(0),'uuid',None)
            if value is not None:
                actual='GPU-'+str(uuid.UUID(str(value).removeprefix('GPU-')))
            else:
                drv=ctypes.CDLL('libcuda.so.1'); dev=ctypes.c_int(); data=(ctypes.c_ubyte*16)()
                fn=getattr(drv,'cuDeviceGetUuid_v2',None) or drv.cuDeviceGetUuid
                if drv.cuInit(0)!=0 or drv.cuDeviceGet(ctypes.byref(dev),0)!=0 or fn(ctypes.byref(data),dev)!=0:
                    raise RuntimeError('Cannot read CUDA logical device UUID')
                actual='GPU-'+str(uuid.UUID(bytes=bytes(data)))
            if actual.lower()!=device_uuid.lower():
                raise RuntimeError(f'CUDA device mismatch {actual} != {device_uuid}')
    if min_free:
        print(f'GPU {index} {device_uuid} free={free}/{total} MiB; existing processes permitted',flush=True)
    return device_uuid
