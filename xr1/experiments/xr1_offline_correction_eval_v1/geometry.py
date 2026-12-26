"""Physical trajectories in metres and radians, with xyzw unit quaternions."""
from dataclasses import dataclass

import numpy as np

from artifacts import require


HORIZONS = (3, 5, 8, 15, 30)
IDENTITY = np.array([0., 0., 0., 1.])


def quat(rotvec):
    length = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    return np.concatenate((.5 * np.sinc(length / (2 * np.pi)) * rotvec, np.cos(length / 2)), axis=-1)


def inverse(q):
    return q * [-1, -1, -1, 1]


def mul(a, b):
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    q = np.concatenate((aw * bv + bw * av + np.cross(av, bv),
                        aw * bw - np.sum(av * bv, axis=-1, keepdims=True)), axis=-1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rotate(q, vector):
    cross = 2 * np.cross(q[..., :3], vector)
    return vector + q[..., 3:] * cross + np.cross(q[..., :3], cross)


def angle(a, b):
    q = mul(a, inverse(b))
    return 2 * np.arctan2(np.linalg.norm(q[..., :3], axis=-1), np.abs(q[..., 3]))


def rotvec(q):
    q = np.where(q[..., 3:] < 0, -q, q)
    length = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    scale = np.divide(2 * np.arctan2(length, q[..., 3:]), length,
                      out=np.full_like(length, 2.), where=length > 1e-12)
    return q[..., :3] * scale


def prefix(mask):
    return int(np.logical_and.accumulate(np.asarray(mask, dtype=bool)).sum())


@dataclass(frozen=True)
class Path:
    base: np.ndarray
    orientation: np.ndarray
    anchor: np.ndarray

    @property
    def tool(self):
        return rotate(inverse(self.anchor), self.base)


def historical(actions, anchor):
    actions = np.asarray(actions, np.float64)
    orientation = [anchor]
    for step in quat(actions[:, 3:6]):
        orientation.append(mul(step, orientation[-1]))
    return Path(actions[:, :3].cumsum(axis=0), np.asarray(orientation[1:]).reshape(-1, 4), anchor)


def native(offsets, anchor):
    offsets = np.asarray(offsets, np.float64)
    return Path(rotate(anchor, offsets[:, :3]), mul(anchor, quat(offsets[:, 3:6])), anchor)


def measured(position, orientation, frame, steps):
    stop = frame + steps + 1
    return Path(position[frame + 1:stop] - position[frame], orientation[frame + 1:stop], orientation[frame])


def increments(path):
    positions = np.concatenate((np.zeros((1, 3)), path.base))
    orientations = np.concatenate((path.anchor[None], path.orientation))
    return np.diff(positions, axis=0), mul(orientations[1:], inverse(orientations[:-1]))


def target_check(action, truth, *, translation_atol=1e-8, rotation_atol=1e-7):
    np.testing.assert_allclose(action.base, truth.base, atol=translation_atol, rtol=0)
    require(np.all(angle(action.orientation, truth.orientation) <= rotation_atol),
            "Decoded target rotation differs from measured future TCP")
