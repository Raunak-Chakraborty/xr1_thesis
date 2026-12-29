"""Doosan-specific XR-1 JSON training dataset.

The adapter reuses Xiaomi's image/prompt/video handling while replacing
the embodiment-specific state/action construction.

Canonical per-frame JSON fields:

proprios.joint_pos      -> 6
proprios.gripper        -> scalar in [0,1]
proprios.tcp_pos        -> 3
proprios.tcp_rotvec     -> 3
proprios.joint_vel      -> 6
proprios.wrench         -> optional 6

actions.semantic        -> 7
    [delta_tcp_pos_3,
     delta_tcp_rotvec_3,
     absolute_gripper_target_1]

`actions.semantic` is already the measured per-transition action
computed exactly once by doosan-forcevla-data-tools from consecutive
synchronized TCP poses. This dataset only windows, pads, normalizes,
masks, and packs those labels. It must never finite-difference them
again.

The resulting tensors preserve XR-1's native:
- state:  (1,60)
- action: (30,60)
"""

from __future__ import annotations

import hashlib
import os
import random
from array import array
from bisect import bisect_right

import numpy as np
import torch
from mibot.utils.doosan_replay import stable_sample_seed
from mibot.utils import doosan_native_tcp as native_tcp
from mibot.utils.doosan_motion_focus import MotionFocusPlan
from mibot.utils.loader_trace import stage, traced
from mibot.utils.doosan_io_cache import JsonEpisodeCache

from mibot.data.datasets.json_dataset import JsonDataset
from mibot.utils.doosan import (
    DOOSAN_SEMANTIC_ACTION_DIM,
    build_doosan_action_mask,
    compose_doosan_action,
    compose_doosan_state,
)
from mibot.utils.io import (
    get_value,
    normalize_action,
    normalize_quantile,
)


class FrameSampleTable:
    """Compact immutable frame IDs; avoids a million shared Python dictionaries.

    Reconstructs exactly the original file/frame mapping, including repeat cycles.
    Small numeric storage also limits fork copy-on-write amplification in workers.
    """
    def __init__(self, files, counts, indices):
        self.files = tuple(files)
        self.ends = []
        end = 0
        for count in counts:
            end += count
            self.ends.append(end)
        self.indices = array('Q', indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self))) ]
        frame_id = self.indices[index]
        file_id = bisect_right(self.ends, frame_id)
        start = self.ends[file_id - 1] if file_id else 0
        return {'file': self.files[file_id], 'frame_index': frame_id - start}


class DoosanJsonDataset(JsonDataset):
    """XR-1 post-training dataset for the Doosan M1013."""

    def _read_json(self, path):
        return self._json_cache.read(path)

    def __init__(self, params):
        data = params['train_datasets']
        self.action_contract = data.get("action_contract")
        if self.action_contract not in (None, native_tcp.SCHEMA):
            raise ValueError(f"Unknown action contract: {self.action_contract}")
        self.native_tcp = self.action_contract == native_tcp.SCHEMA
        if self.native_tcp:
            if data.get("motion_focus_plan_dir") or data.get("use_wrench", False):
                raise ValueError("Native motion6 requires fresh sampling and force-free state")
            if int(data.get("action_length", params.get("action_length", 30))) != 30:
                raise ValueError("Native motion6 requires horizon 30")
            native_tcp.validate_stats(data["mean"], data["std"], data["q01"], data["q99"])
        self._json_cache = JsonEpisodeCache(
            max_entries=int(data.get('json_cache_entries', 16)),
            max_bytes=int(data.get('json_cache_bytes', 256 * 1024**2)),
            report_every=int(data.get('cache_report_every', 0)),
        )
        self._zip_cache_options = dict(
            max_open=int(data.get('zip_cache_entries', 32)),
            max_bytes=int(data.get('zip_cache_bytes', 128 * 1024**2)),
            metadata_entries=int(data.get('zip_metadata_entries', 1024)),
            metadata_bytes=int(data.get('zip_metadata_bytes', 8 * 1024**2)),
            report_every=int(data.get('cache_report_every', 0)),
            integrity_policy=data.get('zip_integrity_policy', 'strict'),
        )
        # Base JsonDataset.__init__ calls self._samples(), so set seed first.
        self.sampler_seed = int(params["train_datasets"].get("sampler_seed", 42))
        self.deterministic_replay = bool(params["train_datasets"].get("deterministic_replay", False))
        self._replay_root = str(params["train_datasets"]["paths"][0])
        plan_dir = params["train_datasets"].get("motion_focus_plan_dir")
        self._motion_focus_plan = MotionFocusPlan(plan_dir) if plan_dir else None
        super().__init__(params)
        # The parent's enumeration cache is not useful to workers and would
        # otherwise retain decoded trajectories across fork/serialization.
        self._json_cache.clear()

        data = params["train_datasets"]

        self.use_wrench = bool(
            data.get("use_wrench", False)
        )

        self.semantic_action_key = str(
            data.get(
                "semantic_action_key",
                "actions.semantic",
            )
        )

    def __getitem__(self, index):
        sample = self.samples[index]
        with stage('sample', dataset_index=int(index), episode=str(sample['file']),
                   frame=int(sample['frame_index'])):
            return self._getitem_seeded(index)

    def _getitem_seeded(self, index):
        if not self.deterministic_replay:
            return self._getitem_unseeded(index)
        sample = self.samples[index]
        seed = self._sample_seed(sample, index)
        saved = random.getstate()
        try:
            random.seed(seed)
            return self._getitem_unseeded(index)
        finally:
            random.setstate(saved)

    def _sample_seed(self, sample, index):
        return stable_sample_seed(sample["file"], sample["frame_index"], self._replay_root, self.sampler_seed)

    @traced('sample_construct')
    def _getitem_unseeded(self, index):
        sample = self.samples[index]

        with stage('json_lookup'):
            traj = self._read_json(sample["file"])

        frame = sample["frame_index"]

        steps = min(
            self.action_length,
            int(traj["num_frames"]) - frame,
        )

        if self.native_tcp:
            steps = native_tcp.steps_at(traj, frame)
        if steps <= 0:
            raise IndexError(
                f"invalid sample at index={index}: "
                f"frame_index={frame}"
            )

        prompt = self._prompt(traj)

        raw_action = self._doosan_action(
            traj,
            frame,
            steps,
        )

        if self.native_tcp:
            action = native_tcp.normalize_action(raw_action, self.mean, self.std, steps)
        else:
            action = normalize_action(
                raw_action,
                self.mean,
                self.std,
            )

        raw_state = self._doosan_state(
            traj,
            frame,
        )

        state = normalize_quantile(
            raw_state,
            self.q01,
            self.q99,
        )

        temporal_mask = self._mask(
            traj,
            steps,
        )

        if self.native_tcp:
            action_mask = native_tcp.mask(steps)
        else:
            action_mask = build_doosan_action_mask(
                self.action_length,
                temporal_mask,
            )
        if self._motion_focus_plan is not None:
            action_mask = self._motion_focus_plan.apply_action_mask(
                sample["file"], frame, steps, action_mask
            )

        prompt["conversations"] += [
            {
                "from": "human",
                "value": "Robot state: <state>",
            },
            {
                "from": "gpt",
                "value": (
                    "".join(
                        f"<a_{i}>"
                        for i in range(steps)
                    )
                    + "<score>"
                ),
            },
        ]

        return {
            "messages": self._messages(
                prompt["conversations"],
                self._augment(
                    self._images(
                        traj,
                        prompt["images"],
                        frame,
                    )
                ),
            ),
            "action": torch.from_numpy(
                action
            ),
            "action_mask": torch.from_numpy(
                action_mask
            ),
            "state": torch.from_numpy(
                state
            ),
            "vlm_action_target": torch.from_numpy(
                action[:steps]
            ),
            "vlm_action_mask": torch.from_numpy(
                action_mask[:steps]
            ),
            "vlm_action_actual_length": steps,
        }

    def _samples(self):
        """Uniformly sample frames from all training files, reproducibly.

        Select without replacement until the full split has been used;
        reshuffle for further cycles when max_samples exceeds its length.
        This prevents the sorted-prefix selection in Xiaomi JsonDataset.
        """
        if self.native_tcp:
            counts, eligible = self._native_population()
            if not len(eligible):
                raise ValueError("No verifiable native TCP starts")
            rng = random.Random(self.sampler_seed)
            selected = array('Q')
            while len(selected) < self.max_samples:
                rng.shuffle(eligible)
                take = min(self.max_samples - len(selected), len(eligible))
                selected.extend(eligible[:take])
            print(f"XR1_NATIVE_TCP_SAMPLER=PASS eligible={len(eligible)} samples={len(selected)}", flush=True)
            return FrameSampleTable(self.files, counts, selected)
        if self._motion_focus_plan is not None:
            counts = [int(self._read_json(path)["num_frames"]) for path in self.files]
            indices = self._motion_focus_plan.sampling_indices(
                self.files, counts, self._replay_root, self.max_samples
            )
            print(f"XR1_MOTION_FOCUS_SAMPLER=PASS samples={len(indices)}", flush=True)
            return FrameSampleTable(self.files, counts, indices)
        counts = []
        for path in self.files:
            num_frames = int(self._read_json(path)["num_frames"])
            counts.append(max(0, num_frames))
        population_size = sum(counts)

        if not population_size:
            raise ValueError("Doosan training paths contain no frames")

        rng = random.Random(self.sampler_seed)
        selected = []
        remaining = self.max_samples
        while remaining > 0:
            indices = list(range(population_size))
            rng.shuffle(indices)
            take = min(remaining, population_size)
            selected.extend(indices[:take])
            remaining -= take

        selected = FrameSampleTable(self.files, counts, selected)
        unique_files = len({sample["file"] for sample in selected})
        print(
            f"XR1_DOOSAN_SAMPLER=PASS seed={self.sampler_seed} "
            f"raw_frames={population_size} samples={len(selected)} "
            f"unique_episodes={unique_files}",
            flush=True,
        )
        return selected

    def _native_population(self):
        counts, eligible = [], []
        offset = 0
        for path in self.files:
            traj = self._read_json(path)
            count = int(traj["num_frames"])
            counts.append(count)
            eligible.extend((offset + np.flatnonzero(native_tcp.lengths(traj) > 0)).tolist())
            offset += count
        return counts, eligible

    @staticmethod
    def _required_frame(
        traj,
        key,
        frame,
    ):
        values = get_value(
            traj,
            key,
        )

        if values is None:
            raise ValueError(
                f"{key} is missing from trajectory"
            )

        if frame >= len(values):
            raise ValueError(
                f"{key} has only {len(values)} frames; "
                f"requested frame {frame}"
            )

        return np.asarray(
            values[frame],
            dtype=np.float32,
        )

    def _doosan_state(
        self,
        traj,
        frame,
    ):
        if self.native_tcp:
            return native_tcp.pack_state(
                self._required_frame(traj, "proprios.joint_pos", frame),
                self._required_frame(traj, "proprios.gripper", frame),
            )[None]
        wrench = None

        if self.use_wrench:
            wrench = self._required_frame(
                traj,
                "proprios.wrench",
                frame,
            )

        return compose_doosan_state(
            joint_pos=self._required_frame(
                traj,
                "proprios.joint_pos",
                frame,
            ),
            gripper=self._required_frame(
                traj,
                "proprios.gripper",
                frame,
            ),
            tcp_pos=self._required_frame(
                traj,
                "proprios.tcp_pos",
                frame,
            ),
            tcp_rotvec=self._required_frame(
                traj,
                "proprios.tcp_rotvec",
                frame,
            ),
            joint_vel=self._required_frame(
                traj,
                "proprios.joint_vel",
                frame,
            ),
            wrench=wrench,
        )

    def _doosan_action(
        self,
        traj,
        frame,
        steps,
    ):
        if self.native_tcp:
            return native_tcp.window(traj, frame, steps)
        values = get_value(
            traj,
            self.semantic_action_key,
        )

        if values is None:
            raise ValueError(
                f"{self.semantic_action_key} "
                "is missing from trajectory"
            )

        semantic = np.asarray(
            values[
                frame : frame + steps
            ],
            dtype=np.float32,
        )

        if (
            semantic.ndim != 2
            or semantic.shape[1]
            != DOOSAN_SEMANTIC_ACTION_DIM
        ):
            raise ValueError(
                f"{self.semantic_action_key} expected "
                f"shape (N,{DOOSAN_SEMANTIC_ACTION_DIM}), "
                f"got {semantic.shape}"
            )

        semantic = self._pad(
            semantic,
            steps,
        )

        return compose_doosan_action(
            delta_tcp_pos=semantic[:, 0:3],
            delta_tcp_rotvec=semantic[:, 3:6],
            gripper_target=semantic[:, 6],
        )

    # XR1_DOOSAN_OFFLINE_OPTIN_V1: fail-closed PNG cache.
    @traced('augmentation')
    def _augment(self, images):
        return super()._augment(images)

    def _images(self, traj, keys, frame):
        import os
        zip_root = os.environ.get("XR1_DOOSAN_ZIP_CACHE_ROOT")
        png_root = os.environ.get("XR1_DOOSAN_OFFLINE_FRAME_ROOT")

        if zip_root and png_root:
            raise RuntimeError(
                "Set only one Doosan offline cache root"
            )

        if zip_root:
            from mibot.data.datasets.doosan_zip_images import configure_cache, decode_images
            configure_cache(**self._zip_cache_options)
        elif png_root:
            from mibot.data.datasets.doosan_cached_images import decode_images
        else:
            from mibot.data.datasets.doosan_video_decoder import decode_images

        return decode_images(traj, keys, frame)


class DoosanValidationDataset(DoosanJsonDataset):
    """Canonical held-out frames, no random image jitter, train-only statistics.

    This separate evaluation adapter does not change training augmentation,
    frame selection, action horizon, normalization, or language policy.
    """
    def _samples(self):
        if self.native_tcp:
            counts, eligible = self._native_population()
            return FrameSampleTable(self.files, counts, eligible)
        counts = [int(self._read_json(path)['num_frames']) for path in self.files]
        return FrameSampleTable(self.files, counts, range(sum(counts)))

    def _augment(self, images):
        from mibot.utils.io import resize_image
        return [resize_image(image, factor=32, max_pixels=160000) for image in images]
