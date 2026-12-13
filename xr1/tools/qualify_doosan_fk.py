#!/usr/bin/env python3
"""Qualify reviewed M1013 FK using synchronized measured observations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mibot.utils.doosan_action_contract import checked_file, contained, file_sha, write_json
from mibot.utils.doosan_fk import measured_fk_metrics, verify_calibration


def qualify(calibration, calibration_sha, measured_manifest, measured_sha, output):
    spec, chain = verify_calibration(calibration, calibration_sha)
    manifest = checked_file(measured_manifest, measured_sha).resolve(strict=True)
    data = json.loads(manifest.read_bytes())
    if (data.get("schema") != "xr1_synchronized_measured_fk_v1"
            or data.get("synchronized_same_controller_records") is not True
            or not data.get("approved_observation_selection")):
        raise ValueError("Missing qualified synchronized measurement provenance")
    source = data["provenance"]
    checked_file(contained(manifest.parent, source["path"]), source["sha256"])
    arrays = checked_file(contained(manifest.parent, data["path"]), data["sha256"])
    with np.load(arrays, allow_pickle=False) as raw:
        q, measured, split, identities = (raw[name] for name in ("q_rad", "tcp_transform", "split", "observation_id"))
    if (split.shape != (len(q),) or identities.shape != (len(q),)
            or len(set(identities.tolist())) != len(q) or set(split.tolist()) != {"train", "val"}):
        raise ValueError("Qualification requires identified train and validation observations")
    per_split = {name: measured_fk_metrics(chain, q[split == name], measured[split == name], spec["tolerances"])
                 for name in ("train", "val")}
    passed = all(row["passed"] for row in per_split.values())
    write_json(output, {"schema": "xr1_measured_fk_qualification_v1", "status": "PASS" if passed else "FAIL",
                        "calibration_sha256": calibration_sha, "measurement_manifest_sha256": measured_sha,
                        "measurement_array_file_sha256": file_sha(arrays), "tolerances": spec["tolerances"],
                        "by_split": per_split})
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("calibration", "calibration-sha256", "measured-manifest", "measured-sha256", "output"):
        parser.add_argument("--" + key, required=True, type=Path if key == "output" else str)
    a = parser.parse_args()
    return qualify(a.calibration, a.calibration_sha256, a.measured_manifest, a.measured_sha256, a.output)


if __name__ == "__main__":
    sys.exit(main())
