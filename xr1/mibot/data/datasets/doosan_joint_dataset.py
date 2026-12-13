"""Opt-in joint training samples and separate untrimmed evaluation targets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mibot.data.datasets.doosan_json_dataset import DoosanJsonDataset, FrameSampleTable
from mibot.utils.doosan_action_contract import ACTION_EPS, HORIZON, JOINT
from mibot.utils.doosan_joint_action import build_observation_relative_targets, normalize_joint_targets
from mibot.utils.doosan_joint_artifacts import verify_runtime_contract
from mibot.utils.doosan_joint_validity import read_episode
from mibot.utils.io import ACTION_EPS as BASELINE_ACTION_EPS, get_value, normalize_quantile
from mibot.utils.loader_trace import stage, traced


def episode_sample_targets(traj, frame, terminal, validity, *, terminal_gripper=False):
    from mibot.utils.doosan_joint_validity import Reason

    end = min(frame + HORIZON + 1, terminal + 1)
    if not 0 <= frame < end <= traj["num_frames"]:
        raise IndexError("Joint anchor outside episode or retained view")
    q = traj["proprios"]["joint_pos"][frame:end]
    gripper = np.asarray(traj["actions"]["semantic"][frame:end], dtype=np.float64)[:, 6]
    raw, mask = build_observation_relative_targets(
        q, gripper, np.array([0]), validity.observation[frame:end],
        validity.joint[frame:end], validity.gripper[frame:end], end - frame - 1, terminal_gripper=terminal_gripper,
        gripper_breaks=((validity.reasons[frame:end] & int(Reason.EXPORTED_REFERENCE_GAP)) != 0
                        if terminal_gripper else None),
    )
    return raw[0], mask[0]


class DoosanJointJsonDataset(DoosanJsonDataset):
    terminal_gripper = False

    def __init__(self, params):
        data = params["train_datasets"]
        if (data.get("action_representation") != JOINT or int(data["action_length"]) != HORIZON
                or data.get("use_wrench") or data["semantic_action_key"] != "actions.semantic"
                or BASELINE_ACTION_EPS != ACTION_EPS):
            raise ValueError("Joint dataset configuration drift")
        self._audit, self._validity, self._frozen, _, arrays, _ = verify_runtime_contract(
            data["joint_audit_dir"], data["joint_action_contract"],
        )
        self._train_root = Path(self._audit["train_root"]).resolve(strict=True)
        if tuple(Path(p).resolve(strict=True) for p in data["paths"]) != (self._train_root,):
            raise ValueError("Expected the audited train root")
        if Path(data["motion_focus_plan_dir"]).resolve(strict=True) != (
            Path(self._audit["reference_evidence"]) / "schedules/natural"
        ).resolve(strict=True):
            raise ValueError("Unexpected frozen schedule path")
        for key, array in arrays.items():
            if not np.array_equal(np.asarray(data[key], dtype="<f4"), array):
                raise ValueError(f"Dataset {key} differs from audited normalization")
        # The parent's cache policy and camera/sample seed setup remain in use.
        super().__init__(params)

    def _json_files(self, paths):
        # The parent validates statistics then calls this hook before _samples.
        # Enumerating the tree would admit unreviewed episode paths.
        return [str(self._train_root / name) for name in self._frozen.records]

    def _record(self, path):
        return self._frozen.records[Path(path).relative_to(self._train_root).as_posix()]

    def _samples(self):
        counts = [self._record(path)["num_frames"] for path in self.files]
        indices = self._frozen.sampling_indices(self.files, counts, self._train_root, self.max_samples)
        return FrameSampleTable(self.files, counts, indices)

    def _read_json(self, path):
        record = self._record(path)
        return self._json_cache.read(path, load=lambda: read_episode(self._train_root, record))

    @traced("sample_construct")
    def _getitem_unseeded(self, index):
        sample = self.samples[index]
        frame, path = sample["frame_index"], sample["file"]
        with stage("json_lookup"):
            traj = self._read_json(path)
        record = self._record(path)
        validity = self._validity.slice(record)
        terminal = record["end_exclusive"] - 1
        if not record["first_keep"] <= frame < terminal or not validity.observation[frame]:
            raise ValueError("Invalid scheduled joint anchor")
        raw, mask = episode_sample_targets(traj, frame, terminal, validity, terminal_gripper=self.terminal_gripper)
        if not mask[0, :6].all():
            raise ValueError("Scheduled draw has no joint supervision")
        action = normalize_joint_targets(raw, mask, self.mean, self.std)
        state = normalize_quantile(self._doosan_state(traj, frame), self.q01, self.q99)
        rows = np.flatnonzero(mask.any(axis=1))
        prompt = self._prompt(traj)
        views = prompt["images"]
        if (len(views) != 2 or {key.split(".")[-1] for key in views} != {"external_camera_2", "tcp_camera"}
                or any(len(get_value(traj, key) or []) != 1 for key in views)):
            raise ValueError("Expected one synchronized frame from each frozen Doosan camera")
        prompt["conversations"] += [
            {"from": "human", "value": "Robot state: <state>"},
            {"from": "gpt", "value": "".join(f"<a_{row}>" for row in rows) + "<score>"},
        ]
        payload = {
            "messages": self._messages(prompt["conversations"],
                                       self._augment(self._images(traj, views, frame))),
            "action": torch.from_numpy(action),
            "action_mask": torch.from_numpy(mask.astype(np.int32)),
            "state": torch.from_numpy(state),
            "vlm_action_target": torch.from_numpy(action[rows]),
            "vlm_action_mask": torch.from_numpy(mask[rows].astype(np.int32)),
            "vlm_action_actual_length": len(rows),
        }
        return self._training_payload(payload, index, traj, frame, raw)

    def _training_payload(self, payload, index, traj, frame, raw):
        return payload


class DoosanJointValidationDataset:
    """Target-side adapter for externally verified frozen windows in their original order.

    No training trim is applied. The workstation kit owns identity, observation,
    camera and generation input preparation and must be qualified separately.
    """
    def __init__(self, verified_windows, load_verified_target_episode, load_qualified_validity):
        self.windows = tuple(verified_windows)
        if len(set(self.windows)) != len(self.windows):
            raise ValueError("Duplicate frozen validation identity")
        self.load_episode = load_verified_target_episode
        self.load_validity = load_qualified_validity

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        from mibot.utils.doosan_joint_action import raw_reference
        identity = self.windows[index]
        episode, frame = self.load_episode(identity)
        validity = self.load_validity(identity)
        if not 0 <= frame < episode["num_frames"]:
            raise ValueError("Frozen validation anchor outside original episode")
        q = raw_reference(episode["proprios"]["joint_pos"][frame]) if validity.observation[frame] else None
        raw, mask = episode_sample_targets(episode, frame, episode["num_frames"] - 1, validity)
        return identity, q, raw, mask


class DoosanJointExpandedDataset(DoosanJointJsonDataset):
    terminal_gripper = True

    def __init__(self, params):
        from mibot.utils import joint_expanded_contract as c

        data = params["train_datasets"]
        c.validate_loader(data)
        self._train_root = Path(data["paths"][0]).resolve(strict=True)
        self._frozen, self._validity = c.runtime_dataset(data)
        DoosanJsonDataset.__init__(self, params)

    @classmethod
    def cpu_preview(cls, params, plan, validity):
        """One bounded CPU loader batch, before optional schedule review."""
        from mibot.utils import joint_expanded_contract as c

        if torch.cuda.is_available():
            raise ValueError("Joint schedule preview requires CUDA disabled")
        ds = cls.__new__(cls)
        ds._train_root = c.TRAIN.resolve(strict=True)
        ds._frozen, ds._validity = plan, validity
        DoosanJsonDataset.__init__(ds, params)
        return ds

    def _samples(self):
        counts = [self._record(path)["num_frames"] for path in self.files]
        if len(self._frozen.indices) != self.max_samples:
            raise ValueError("Joint schedule length differs from training horizon")
        return FrameSampleTable(self.files, counts, self._frozen.indices.tolist())
