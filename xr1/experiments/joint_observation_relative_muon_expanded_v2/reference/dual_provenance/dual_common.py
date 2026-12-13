"""GPU selection guard from the finalized TCP persistent-worker reference."""
from pathlib import Path
import os
import subprocess as sp

from driver import req


def gpu_guard(index,own_pid=None,min_free=16384):
    rows=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
    match=[list(map(str.strip,r.split(','))) for r in rows if r.split(',')[0].strip()==str(index)]
    req(len(match)==1,'Unknown GPU '+str(index)); _,uuid,mem=match[0]
    req(int(mem)>=min_free,f'GPU {index} insufficient free VRAM: {mem} MiB')
    apps=sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
    for row in apps.splitlines():
        if not row.strip(): continue
        fields=list(map(str.strip,row.split(',',3)))
        if fields[0]!=uuid: continue
        req(len(fields)==4,'Unexpected compute process record')
        _,pid,exe,used=fields
        if own_pid is not None and pid==str(own_pid):continue
        # Narrow exception for the already-observed remote desktop service, not Python/ROS or training.
        if exe=='/usr/libexec/gnome-remote-desktop-daemon' and used.isdigit() and int(used)<=512:
            try:
                p=Path('/proc')/pid
                if p.stat().st_uid==os.getuid() and os.readlink(p/'exe')==exe:continue
            except OSError:pass
        raise RuntimeError(f'GPU {index} occupied by {row}; no process stopped')
    return uuid
