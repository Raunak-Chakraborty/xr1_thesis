"""Read only train/validation JSON and construct contiguous measured windows."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from artifacts import HERE, contained, digest, read, require, sha, verify
from geometry import inverse, measured, prefix, quat, rotate


CAMERAS = ("external_camera_2", "tcp_camera")
H = 30


@dataclass
class Episode:
    name: str
    document: dict

    def __post_init__(self):
        pr = self.document["proprios"]
        n = self.document["num_frames"]
        self.position = np.asarray(pr["tcp_pos"], dtype=np.float64)
        self.rotation = np.asarray(pr["tcp_rotvec"], dtype=np.float64)
        self.joints = np.asarray(pr["joint_pos"], dtype=np.float64)
        self.joint_velocity = np.asarray(pr["joint_vel"], dtype=np.float64)
        self.grip = np.asarray(pr["gripper"], dtype=np.float64).reshape(-1)
        require(self.position.shape == self.rotation.shape == (n, 3)
                and self.joints.shape == self.joint_velocity.shape == (n, 6) and self.grip.shape == (n,)
                and all(np.isfinite(v).all() for v in (self.position, self.rotation, self.joints, self.joint_velocity, self.grip))
                and np.isin(self.grip, [0, 1]).all(), f"Invalid proprioception: {self.name}")
        self.orientation = quat(self.rotation)
        export = self.document["xr1_export"]
        r, t = [np.asarray(export[k], dtype=np.int64)
                for k in ("reference_indices", "action_target_reference_indices")]
        require(r.shape == t.shape == (n,) and np.all(t == r + 1) and np.all(np.diff(r) > 0),
                f"Invalid episode continuity: {self.name}")
        self.links = t[:-1] == r[1:]
        self.reference_frames = r
        self.task = "/".join(Path(self.name).parts[:3])
        self.source_episode = (self.task, export.get("source_episode_index", self.name))
        releases = np.flatnonzero((self.grip[:-1] == 0) & (self.grip[1:] == 1) & self.links)
        self.release = int(releases[0]) if len(releases) == 1 else None
        self.native_length = np.zeros(n, dtype=np.int32)
        self.held_length = np.zeros(n, dtype=np.int32)
        for i in range(n - 2, -1, -1):
            if self.links[i]:
                self.native_length[i] = min(H, self.native_length[i + 1] + 1)
                if self.grip[i] == self.grip[i + 1]:
                    self.held_length[i] = min(H, self.held_length[i + 1] + 1)
        if self.release is not None:
            segment = np.flatnonzero(~self.links[:self.release] | (self.grip[:self.release] != 0))
            self.goal_start = int(segment[-1] + 1) if len(segment) else 0
        else:
            self.goal_start = None

    def support(self, frame, mask=None):
        require(0 <= frame < len(self.grip), f"Invalid frame in {self.name}: {frame}")
        native = int(self.native_length[frame])
        legacy = H if mask is None else prefix(mask[:, :6].all(axis=1))
        boundary = int(self.held_length[frame])
        return dict(native=native, historical=legacy, holding_segment=boundary, common=min(native, legacy, boundary))

    def truth(self, frame, steps):
        return measured(self.position, self.orientation, frame, steps)

    def prior(self, frame, lag=3):
        if frame < lag or not self.links[frame - lag:frame].all() or not np.all(
                self.grip[frame - lag:frame] == self.grip[frame]):
            return None
        return (self.position[frame] - self.position[frame - lag]) / lag

    def tool_velocity(self, frame, lag=3):
        """Measured past motion per frame in the tool frame, metres. Zero when no contiguous past exists."""
        steps = 0
        while (steps < lag and frame - steps > 0 and self.links[frame - steps - 1]
               and self.grip[frame - steps - 1] == self.grip[frame]):
            steps += 1
        if not steps:
            return np.zeros(3)
        return rotate(inverse(self.orientation[frame]), self.position[frame] - self.position[frame - steps]) / steps

    def goal(self, frame):
        if self.goal_start is None or not self.goal_start <= frame <= self.release:
            return None
        return rotate(inverse(self.orientation[frame]), self.position[self.release] - self.position[frame])

    def phase(self, frame):
        goal = self.goal(frame)
        if goal is None:
            return "open" if self.grip[frame] else "held_goal_unknown"
        z = goal[2] * 1000
        band = next((str(edge) for edge in (-40, -20, -10, -5, 0, 5, 10, 20, 40) if z < edge), "inf")
        return "held_axial_lt_" + band


def index(root, *, expected_val=True):
    root = Path(root)
    require(root.name in {"train", "val"}, f"Unsupported split root: {root}")
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.json"))
    expected = 255 if root.name == "train" else 34
    require(len(files) == expected, f"{root.name}: expected {expected} episodes, found {len(files)}")
    hashes = {name: sha(contained(root, name)) for name in files}
    if root.name == "val" and expected_val:
        require(hashes == read(HERE / "reference/legacy_identity.json")["validation_json_sha256"],
                "Validation corpus differs from archived source")
    return hashes


def episodes(root, hashes):
    for name, checksum in hashes.items():
        path = contained(root, name)
        verify(path, checksum)
        yield Episode(name, read(path))


def selection(path):
    verify(path, "90d90e94c370990a874dd51becf6cd1c9c8e9fb31efa608b4f1612bb6595ac96")
    value = read(path)
    windows = value["windows"]
    require(value["split"] == "val" and value["action_horizon"] == H and len(windows) == 476
            and len({w["episode_relative"] for w in windows}) == 34
            and len({(w["episode_relative"], w["frame_index"]) for w in windows}) == 305,
            "Frozen VAL476 selection differs")
    refs = read(HERE / "reference/val476_inputs.json")
    for w, ref in zip(windows, refs, strict=True):
        require(all(w[k] == ref[k] and type(w[k]) is int and w[k] >= 0
                    for k in ("sample_index", "frame_index", "seed"))
                and w["episode_relative"] == ref["episode"] and w["suite"] == ref["suite"]
                and type(w["prompt_seed"]) is int and w["prompt_seed"] >= 0, "Frozen row identity differs")
    return windows


def validate_indices(windows, by_name):
    offsets = {}
    position = 0
    for name, episode in sorted(by_name.items()):
        offsets[name] = position
        position += len(episode.grip)
    require(position == 34652, f"Frozen validation frame count differs: {position}")
    for w in windows:
        name, frame = w["episode_relative"], w["frame_index"]
        require(0 <= frame < len(by_name[name].grip) and offsets[name] + frame == w["sample_index"],
                f"Frozen sample index differs: {name} frame {frame}")


def media_inventory(by_name, converted=None):
    """Use only the exact paths recorded in each episode. No fallback or relocation."""
    if converted is not None:
        Path(converted).resolve(strict=True)
    media = {}
    for name, episode in by_name.items():
        doc = episode.document
        require(tuple(doc["xr1_export"]["camera_order"]) == CAMERAS, f"Camera order differs: {name}")
        for camera in CAMERAS:
            video, = doc["videos"][camera]
            path = Path(video["path"])
            require(path.is_absolute() and path.is_file() and path.stat().st_size > 0
                    and int(video.get("start", 0)) >= 0, f"Missing bound media: {path}")
            st = path.stat()
            media[str(path)] = [str(path.resolve()), st.st_size, st.st_mtime_ns]
    return dict(files=len(media), identity=digest(media))
