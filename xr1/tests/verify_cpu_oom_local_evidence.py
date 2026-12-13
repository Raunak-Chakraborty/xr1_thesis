#!/usr/bin/env python3
"""Laptop/offline regression against actual failed CLAIX job 6529288 evidence.

This never opens model weights, a dataset, a GPU or a network connection.
It checks the actual archived inputs that existed before the allocation OOM.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import joint_fk_contract as c
from mibot.utils.doosan_fk import CalibratedChain, measured_fk_metrics
from mibot.utils.joint_fk_loss import TorchChain
from mibot.utils.joint_fk_replay import digest_indices
from tools.prepare_joint_fk import config_for_variant

EXPECTED = "6e65cbfef67d3c6f16ea715b100c3c6866f9349d72f869c1b79b2d6261f101d2"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    require(not torch.cuda.is_available(), "CUDA must be hidden in laptop qualification")
    torch.set_num_threads(2)
    require(c.parent.sha(args.archive) == EXPECTED, "Wrong actual job 6529288 evidence ZIP")
    with zipfile.ZipFile(args.archive) as z:
        names = [name for name in z.namelist() if not name.endswith("/")]
        require(len(names) == len(set(names)) and z.testzip() is None, "Archive integrity failure")
        manifest = {}
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            name = name.removeprefix("./")
            require(name not in manifest, "Duplicate manifest entry")
            manifest[name] = digest
        require(set(manifest) == set(names) - {"SHA256SUMS"}, "Archive inventory changed")
        for name, digest in manifest.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == digest, f"Archive member hash: {name}")
        require(z.read("job_accounting.txt").decode().strip() == "6529288|OUT_OF_MEMORY|0:125",
                "Wrong failed CPU job evidence")
        def read(name):
            return json.loads(z.read("preparation/" + name))
        config = read("effective_config.json")
        c.parent.validate_model_data(config)
        for variant, (_, _, cutoff) in c.VARIANTS.items():
            revised = config_for_variant(config, {}, cutoff)
            require(revised == read(f"effective_config-{variant}.json"), "GPU recipe config changed")
        segment = read("segment.json")
        raw = z.read("preparation/segment_draws.npy")
        draws = np.load(io.BytesIO(raw), allow_pickle=False)
        require(draws.shape == (480000, 6) and draws.dtype == np.dtype("<i8"), "Wrong actual replay array")
        require(hashlib.sha256(raw).hexdigest() == c.SEGMENT["file_sha256"]
                and digest_indices(draws) == c.SEGMENT["draw_array_sha256"]
                and digest_indices(draws[:, 0]) == c.SEGMENT["positions_sha256"]
                and digest_indices(draws[:, 1]) == c.SEGMENT["anchors_sha256"]
                and segment["first_batch"] == draws[:24].tolist(), "Actual replay array differs from the plan")
        chain = CalibratedChain(**read("calibration.json")["chain"])
        with np.load(io.BytesIO(z.read("preparation/sampled_measured.npz")), allow_pickle=False) as arrays:
            q, target, split = arrays["q_rad"], arrays["tcp_transform"], arrays["split"]
        for name, count in (("train", 8160), ("val", 1088)):
            result = measured_fk_metrics(chain, q[split == name], target[split == name], c.TOLERANCES)
            require(result["samples"] == count and result["passed"], f"Actual archived FK {name} failed")
        expected = chain(q[::97])
        actual = TorchChain(chain)(torch.from_numpy(q[::97])).detach().numpy()
        require(np.allclose(actual, expected, rtol=0, atol=1e-12), "Actual archived joint FK Torch/NumPy parity failed")
    print(f"ACTUAL_FAILED_JOB_EVIDENCE=PASS files={len(manifest)}")
    print("ACTUAL_GPU_CONFIGS_UNCHANGED=PASS")
    print("ACTUAL_480000_DRAW_REPLAY=PASS")
    print("ACTUAL_9248_MEASURED_FK_PAIRS=PASS")
    print("FULL_WEIGHT_CPU_RUN_ON_LAPTOP=NOT_EXECUTED_WEIGHTS_NOT_INCLUDED")


if __name__ == "__main__":
    main()
