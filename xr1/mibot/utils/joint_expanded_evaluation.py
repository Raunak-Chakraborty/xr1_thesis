"""Frozen joint evaluation observations and separate target-side comparison."""
import hashlib
import random

import numpy as np

from mibot.utils.doosan_joint_action import build_observation_relative_targets
from mibot.utils.doosan_joint_metrics import derivative_diagnostics, joint_metrics
from mibot.utils.doosan_joint_validity import Reason, episode_fields
from mibot.utils.joint_expanded_audit import audit_episode


def sha_tensor(tensor):
    import torch

    # NumPy cannot directly expose PyTorch BF16 storage without conversion.
    value = tensor.detach().contiguous().cpu()
    if value.dtype == torch.bfloat16:
        value = value.view(torch.uint16)
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def observation_batch(dataset, trajectory, frame, prompt_seed, processor):
    """Match the historical messages[:2] path using only the anchor observation."""
    import torch
    from mibot.utils.io import normalize_quantile

    saved = random.getstate()
    try:
        random.seed(prompt_seed)
        prompt = dataset._prompt(trajectory)
        views = dataset._images(trajectory, prompt["images"], frame)
        messages = dataset._messages(prompt["conversations"][:2], dataset._augment(views))
    finally:
        random.setstate(saved)
    if len(messages) != 2 or messages[1]["role"] != "assistant":
        raise ValueError("Invalid frozen inference prompt")
    for message in messages:
        for part in message["content"]:
            if part["type"] == "text" and any(marker in part["text"] for marker in ("<a_", "<score>", "<state>")):
                raise ValueError("Teacher-forced tokens in observation prompt")
    batch = dict(processor.apply_chat_template(
        [messages], tokenize=True, return_dict=True, return_tensors="pt",
        padding=True, images_kwargs={"do_resize": False},
    ))
    state = normalize_quantile(dataset._doosan_state(trajectory, frame), dataset.q01, dataset.q99)
    batch["state"] = torch.from_numpy(state).unsqueeze(0)
    batch["action"] = torch.zeros((1, 30, 60), dtype=torch.float32)
    batch["action_mask"] = torch.zeros_like(batch["action"], dtype=torch.int32)
    batch["action_mask"][..., :7] = 1
    batch["prefix_length"] = 0
    if batch["state"].shape != (1, 1, 60) or batch["image_grid_thw"].shape[0] != 2:
        raise ValueError("Frozen inference dimensions changed")
    return batch


def joint_target(trajectory, episode_name, frame, policy):
    n = trajectory["num_frames"]
    record = dict(relative_episode=episode_name, num_frames=n, global_offset=0)
    validity, _, _ = audit_episode(trajectory, record, policy, diagnostics=False)
    q, _, _, _, grip, labels = episode_fields(trajectory)
    raw, mask = build_observation_relative_targets(
        q, labels[:, 6], np.array([frame]), validity.observation, validity.joint, validity.gripper, n - 1,
        terminal_gripper=True, gripper_breaks=(validity.reasons & int(Reason.EXPORTED_REFERENCE_GAP)) != 0,
    )
    return q[frame].copy(), raw[0], mask[0], bool(grip[frame] == 0)


def common_masks(joint_mask, tcp_mask, raw_joint, tcp_target):
    if (joint_mask.shape != (30, 60) or joint_mask.dtype != np.bool_ or tcp_mask.shape != joint_mask.shape
            or not np.isin(tcp_mask, (0, 1)).all() or len(tcp_target) != 30 or tcp_target.shape[1] < 7):
        raise ValueError("Frozen mask or target grid differs")
    common = np.zeros_like(joint_mask)
    common[:, :6] = joint_mask[:, :6] & tcp_mask[:, :6].all(axis=1, keepdims=True)
    common[:, 6] = joint_mask[:, 6] & tcp_mask[:, 6].astype(bool)
    if not np.allclose(raw_joint[common[:, 6], 6], tcp_target[common[:, 6], 6], atol=1e-6, rtol=0):
        raise ValueError("Independent gripper targets disagree on the common mask")
    return common


def summaries(predictions, observed, raw, masks, common, held, suites):
    arrays = tuple(map(np.asarray, (predictions, observed, raw, masks, common, held)))
    pred, q, delta, joint, paired, held = arrays
    scopes = {"all": np.ones(len(pred), dtype=bool)}
    for suite in sorted(set(suites)):
        scopes[suite] = np.asarray(suites) == suite
    result = {}
    for key, select in scopes.items():
        result[key] = dict(
            joint=joint_metrics(pred[select], q[select], delta[select], joint[select], held[select]),
            common_with_historical_tcp_mask=joint_metrics(pred[select], q[select], delta[select], paired[select], held[select]),
            joint_mask_count=joint[select].sum(axis=0).tolist(),
            common_mask_count=paired[select].sum(axis=0).tolist(),
        )
    result["derivative_diagnostics"] = derivative_diagnostics(None, None, None, None, qualified_max_gap_seconds=None)
    return result


def nominal_derivatives(predicted, observed, relative, valid, period):
    """Descriptive finite differences on contiguous reference rows."""
    if not np.isfinite(period) or period <= 0:
        raise ValueError("Invalid documented nominal interval")
    observed = np.asarray(observed)
    pred = np.concatenate([observed[:, None, :], np.asarray(predicted)[..., :6]], axis=1)
    target = np.concatenate([observed[:, None, :], observed[:, None, :] + np.asarray(relative)[..., :6]], axis=1)
    mask = np.asarray(valid)[..., :6]
    mask = np.concatenate([np.isfinite(observed[:, None, :]), mask], axis=1)
    result = {"status": "documented_nominal_diagnostic_only", "nominal_interval_seconds": period}
    for kind in ("velocity_rad_s", "acceleration_rad_s2", "jerk_rad_s3"):
        mask = mask[:, 1:] & mask[:, :-1]
        pred, target = np.diff(pred, axis=1) / period, np.diff(target, axis=1) / period
        error = np.where(mask, np.abs(pred - target), 0)
        if not np.isfinite(error).all():
            raise ValueError(f"Nonfinite nominal {kind} estimate")
        counts = mask.sum(axis=(0, 1))
        mae = error.sum(axis=(0, 1)) / np.maximum(counts, 1)
        result[kind] = dict(counts=counts.tolist(), mae=[float(v) if n else None for v, n in zip(mae, counts, strict=True)])
    return result
