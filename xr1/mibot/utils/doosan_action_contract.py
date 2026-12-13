"""Semantic identity and immutable artifact primitives for the joint experiment."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

JOINT = "joint_observation_relative_v1"
TCP = "tcp_spatial_increment_legacy"
JOINT_ORDER = tuple(f"J{i}" for i in range(1, 7))
HORIZON = 30
WIDTH = 60
ACTION_EPS = 1e-6
BASE_COMMIT = "3803b1f5211c3257ad691d79c11f57f39f6cf15f"
PARENT_COMMIT = "96b61e5a41298685c4f0bc249658f787aad4a8c4"
SOURCE_ARCHIVE = "6de022e125c0c68fcb0dd0468615fbb2375d619d281ebf34ee06910e68cd00ea"
RECIPE = "2f5b4c8d382be1bdb54693cf038e38ecde43c78f56728e3ca1b19e9764d00901"
EFFECTIVE = "caa84df4bcf94275916ab12ef9decc1429c7d235a733004c06339a808c347a4a"
SCHEDULE = "0ac22872b51c31d0c256fe6c0a3096e6f4c1e359fbf8dff89c6a80c61686bf0c"
MANIFEST = "ebd76174367d626be0200bb7c71e04620cfa4a196c1a5f32ec29123bdc77140d"
BOUNDARIES = "d96e1080ccf8ce8accec87beb4576a92fedb147d5ed3d5fd8cc7e91ec6ea5ff5"
RELEASED_BASE = "94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7"
LANGUAGE = "21d8ffbdbfec2f9833339faaf0c5818c85cd5a135dcf474fe2d3f76cda1cf34d"
SELECTED = "b628108cb91afc9eb570235952f9cdf670bdc73f6135e0c146f44f7b69f4a134"
STATE_HASHES = {
    "q01": "bc6f2f66ffd59c0fc51a964fc1143f7eadad4e7944c9bda90000915a42fd1b9f",
    "q99": "df1cbd7bf0ce45254fc93f21976a80d6cc6e1013c0c7c59365155c65bcb298b8",
}
VALIDITY_POLICY = "doosan_joint_validity_v1"
DECODER = "raw_observed_q_plus_denormalized_horizon_delta_v1"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_sha(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected lowercase SHA256 digest")
    return value


def checked_file(path, digest):
    path = Path(path)
    if file_sha(path) != require_sha(digest):
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def contained(root, relative):
    root = Path(root).resolve(strict=True)
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError(f"Invalid relative path: {relative}")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"File outside allowlist root: {relative}")
    return path


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def write_json(path, value):
    data = canonical_json(value)
    with Path(path).open("xb") as stream:
        stream.write(data)
    return sha256(data)


def array_f32(values):
    return np.ascontiguousarray(values, dtype="<f4")


def array_sha(values):
    return sha256(array_f32(values).tobytes())


@dataclass(frozen=True)
class ActionContract:
    audit_sha256: str
    stats_sha256: str
    schedule_receipt_sha256: str
    policy_sha256: str
    source_manifest_sha256: str

    def to_dict(self):
        return {
            **asdict(self),
            "representation": JOINT,
            "joint_order": list(JOINT_ORDER),
            "joint_unit": "rad",
            "horizon": HORIZON,
            "width": WIDTH,
            "target_index": "q[t+j+1]-q[t]",
            "reference": "raw_measured_q_at_anchor",
            "gripper": "actions.semantic[t+j,6]_verified_next_binary_state",
            "state_layout": "doosan_force_free_1x60_joint_tcp_gripper_qdot",
            "decoder": DECODER,
            "validity_policy": VALIDITY_POLICY,
            "baseline_commit": BASE_COMMIT,
            "schedule_sha256": SCHEDULE,
            "train_manifest_sha256": MANIFEST,
            "boundary_csv_sha256": BOUNDARIES,
            "state_arrays_sha256": STATE_HASHES.copy(),
            "action_epsilon": ACTION_EPS,
        }


def validate_action_contract(value, expected=None):
    if not isinstance(value, dict):
        raise ValueError("Missing action contract")
    try:
        contract = ActionContract(**{k: require_sha(value[k]) for k in ActionContract.__annotations__})
    except KeyError as exc:
        raise ValueError("Incomplete action contract") from exc
    if value != contract.to_dict() or (expected is not None and value != expected):
        raise ValueError("Action contract mismatch")
    return contract
