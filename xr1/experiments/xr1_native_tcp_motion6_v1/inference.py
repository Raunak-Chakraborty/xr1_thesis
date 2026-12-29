"""Offline-only native input and execution-motion adapter."""
from dataclasses import dataclass

import numpy as np
import torch

from contract import require
from mibot.utils import doosan_native_tcp as nt
from mibot.utils.doosan_native_conditioning import check_batch, to_rows


@dataclass(frozen=True)
class Observation:
    tcp_position_m: tuple
    tcp_rotvec_rad: tuple
    joints_rad: tuple
    gripper: float

    @classmethod
    def from_episode(cls, episode, frame):
        pr = episode['proprios']
        return cls(tuple(pr['tcp_pos'][frame]), tuple(pr['tcp_rotvec'][frame]),
                   tuple(pr['joint_pos'][frame]), float(np.asarray(pr['gripper'][frame]).item()))


def pack(collator, messages, observation, stats, *, rows=True):
    """Pack only the vision/language turns, with state for the direct DiT input."""
    require([m['role'] for m in messages] == ['user', 'assistant'], 'Expected historical observation turns')
    batch = dict(collator.processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors='pt',
        do_resize=False, add_generation_prompt=False))
    batch.pop('attention_mask', None)
    batch['position_ids'] = collator._position_ids(batch)
    batch['action_segments'] = torch.tensor([[0, batch['input_ids'].shape[1]]])
    raw = nt.pack_state(observation.joints_rad, observation.gripper)[None, None]
    batch['state'] = torch.from_numpy(nt.normalize_state(raw, stats['q01'], stats['q99']))
    batch['action'] = torch.zeros((1, 30, 60), dtype=torch.float32)
    batch['action_mask'] = torch.from_numpy(nt.mask(30)[None])
    checked = check_batch(batch, training=False)
    return to_rows(checked) if rows else checked


def decode(normalized, observation, stats):
    """Consecutive base-frame increments compatible with the existing motion fields."""
    require(stats['schema'] == nt.SCHEMA, 'Native decoder requires native normalization')
    motion = nt.decode_base_increments(observation.tcp_position_m, observation.tcp_rotvec_rad,
                                       normalized, stats['mean'], stats['std'])
    return dict(delta_tcp_pos=motion[:, :3], delta_tcp_rotvec=motion[:, 3:6])


def load_offline(base, path, binding, step, checksum, device, *, wrapper=None, verify_base=True):
    """Load exact selected masters onto the released model for offline evaluation."""
    from checkpoint import load, restore_masters, validate
    from contract import RECIPE, verify
    from model import build

    require(all(binding.get('identity', {}).get(key) == RECIPE[key] for key in
                ('action_contract', 'state_contract', 'conditioning_contract', 'conditioning_transformers')),
            'Offline checkpoint does not use this native row conditioning contract')
    verify(path, checksum)
    ck = load(path)
    require(validate(ck, binding, optimizer=False) == step, 'Offline checkpoint step differs')
    if wrapper is None:
        wrapper = build(base, device, verify_hash=verify_base)
    restore_masters(wrapper, ck)
    return wrapper.eval()


def absolute_from_increments(motion):
    """Relative-to-anchor displacement in base coordinates and spatial quaternion."""
    position = np.cumsum(motion[:, :3], axis=0)
    q = np.array([0., 0., 0., 1.])
    rotations = []
    for increment in nt.quat(motion[:, 3:6]):
        q = nt.mul(increment, q)
        rotations.append(q)
    return position, np.stack(rotations)


def physical_metrics(pred, target):
    require(pred.shape == target.shape and pred.ndim == 2 and pred.shape[1] == 6 and len(pred) > 0
            and np.isfinite(pred).all() and np.isfinite(target).all(), 'Invalid common physical prefix')
    p, q = absolute_from_increments(pred)
    t, r = absolute_from_increments(target)
    translation = np.linalg.norm(pred[:, :3] - target[:, :3], axis=1) * 1000
    rotation = np.rad2deg(nt.angle(nt.mul(nt.quat(pred[:, 3:6]), nt.inv(nt.quat(target[:, 3:6])))))
    distance = np.linalg.norm(p - t, axis=1) * 1000
    orientation = np.rad2deg(nt.angle(nt.mul(q, nt.inv(r))))
    return dict(first5_translation_mm=float(translation[:5].mean()),
                first5_rotation_deg=float(rotation[:5].mean()),
                mean_increment_translation_mm=float(translation.mean()),
                mean_increment_rotation_deg=float(rotation.mean()),
                trajectory_translation_mm=float(distance.mean()),
                trajectory_rotation_deg=float(orientation.mean()),
                endpoint_translation_mm=float(distance[-1]), endpoint_rotation_deg=float(orientation[-1]))


def sensitivity_metrics(clean, changed, target):
    shift = physical_metrics(changed, clean)
    residual = ((target[:, :3] - clean[:, :3]).sum(axis=0))
    response = ((changed[:, :3] - clean[:, :3]).sum(axis=0))
    norm = np.linalg.norm(residual)
    return dict(response=shift,
                residual_projection_mm=float(np.dot(response, residual) / norm * 1000) if norm > 1e-9 else None,
                changed_error=physical_metrics(changed, target))


def measured_increments(episode, frame, length):
    proprio = episode['proprios']
    frames = slice(frame, frame + length + 1)
    position = np.asarray(proprio['tcp_pos'][frames], dtype=np.float64)
    rotation = nt.quat(proprio['tcp_rotvec'][frames])
    return np.column_stack((np.diff(position, axis=0), nt.log(nt.mul(rotation[1:], nt.inv(rotation[:-1])))))


def correction_metrics(pred, target, observation):
    """Assess motion in the fixed initial tool frame, using measured increments."""
    local = nt.inv(nt.quat(observation.tcp_rotvec_rad))
    pred_position, pred_rotation = absolute_from_increments(pred)
    target_position, target_rotation = absolute_from_increments(target)
    p = nt.apply(local, pred_position[-1])[:2] * 1000
    t = nt.apply(local, target_position[-1])[:2] * 1000
    r = np.rad2deg(nt.apply(local, nt.log(pred_rotation[-1])))
    u = np.rad2deg(nt.apply(local, nt.log(target_rotation[-1])))

    def direction(a, b):
        magnitude = np.linalg.norm(b)
        if magnitude < .1:
            return None, None
        projection = np.dot(a, b) / magnitude
        alignment = projection / np.linalg.norm(a) if np.linalg.norm(a) >= .1 else None
        return float(projection), None if alignment is None else float(np.clip(alignment, -1, 1))

    lateral_projection, lateral_cosine = direction(p, t)
    rotation_projection, rotation_cosine = direction(r, u)
    return dict(lateral_projection_mm=lateral_projection, lateral_cosine=lateral_cosine,
                lateral_endpoint_error_mm=float(np.linalg.norm(p - t)),
                rotation_projection_deg=rotation_projection, rotation_cosine=rotation_cosine)


def motion_events(pred, target, observation):
    """Quiet/onset and signed axis reversal diagnostics on the common prefix."""
    local = nt.inv(nt.quat(observation.tcp_rotvec_rad))

    def axes(motion):
        return np.column_stack((nt.apply(local, motion[:, :3]) * 1000,
                                np.rad2deg(nt.apply(local, motion[:, 3:]))))

    def moving(values):
        return (np.linalg.norm(values[:, :3], axis=1) >= .1) | (np.linalg.norm(values[:, 3:], axis=1) >= .1)

    a, b = axes(pred), axes(target)
    observed, predicted = moving(b), moving(a)
    first_motion = next(iter(np.flatnonzero(observed)), len(b))
    onset = None
    if 3 <= first_motion < len(b):
        predicted_onset = next(iter(np.flatnonzero(predicted)), None)
        onset = dict(measured_step=int(first_motion + 1),
                     predicted_step=None if predicted_onset is None else int(predicted_onset + 1),
                     delay_steps=None if predicted_onset is None else int(predicted_onset - first_motion))
    drift = None
    if first_motion >= 3:
        p, q = absolute_from_increments(pred[:first_motion])
        drift = dict(quiet_steps=int(first_motion), translation_mm=float(np.linalg.norm(p[-1]) * 1000),
                     rotation_deg=float(np.rad2deg(nt.angle(q[-1]))))
    measured_sign = np.sign(b) * (np.abs(b) >= .1)
    predicted_sign = np.sign(a) * (np.abs(a) >= .1)
    reversals = []
    for axis in (0, 1, 3, 4, 5):
        active = np.flatnonzero(measured_sign[:, axis])
        for before, after in zip(active[:-1], active[1:]):
            if after - before <= 3 and measured_sign[before, axis] != measured_sign[after, axis]:
                match = (predicted_sign[before, axis] == measured_sign[before, axis]
                         and predicted_sign[after, axis] == measured_sign[after, axis])
                reversals.append(dict(axis=axis, before_step=int(before + 1), after_step=int(after + 1),
                                      matched=bool(match)))
    return dict(onset=onset, quiet_drift=drift, reversals=reversals)
