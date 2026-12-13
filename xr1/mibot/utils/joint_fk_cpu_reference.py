"""CPU-only Qwen reference operators for full-weight CPU qualification.

Never imported or installed by training/inference GPU entrypoints. These are
mathematical references, not a claim of Liger CUDA numerical parity.
"""
import torch
from torch import nn


class CPUReferenceRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        if hidden_states.device.type != "cpu" or self.weight.device.type != "cpu":
            raise RuntimeError("CPU-only RMSNorm reference used on non-CPU device")
        x = hidden_states.float()
        y = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (y.to(hidden_states.dtype) * self.weight).to(hidden_states.dtype)


def cpu_reference_rope(q, k, cos, sin, unsqueeze_dim=1):
    if any(t.device.type != "cpu" for t in (q, k, cos, sin)):
        raise RuntimeError("CPU-only RoPE reference used on non-CPU device")
    cos, sin = cos.unsqueeze(unsqueeze_dim).float(), sin.unsqueeze(unsqueeze_dim).float()

    def apply(x):
        if x.shape[-1] % 2:
            raise ValueError("RoPE head dimension must be even")
        xf = x.float()
        a, b = xf.chunk(2, dim=-1)
        return (xf * cos + torch.cat((-b, a), dim=-1) * sin).to(x.dtype)

    return apply(q), apply(k)


def select_probe_slot(batch, batch_size=24):
    """Deterministically pick a real sample with complete motion and nonzero H8 motion."""
    from mibot.utils.joint_fk_loss import AUX
    mask, raw = batch["action_mask"], batch[AUX[1]]
    if (mask.shape != (batch_size, 30, 60) or raw.shape != (batch_size, 3, 6)
            or batch[AUX[2]].shape != (batch_size, 4)):
        raise ValueError("Wrong full production batch before CPU probe selection")
    complete = mask[..., :6].bool().all(dim=(1, 2))
    moving = torch.isfinite(raw).all(dim=(1, 2)) & (raw[:, -1].abs().amax(dim=-1) > 0)
    slots = (complete & moving).nonzero(as_tuple=True)[0]
    if not len(slots):
        raise ValueError("No complete moving sample in the first real batch24")
    return int(slots[0])


def extract_packed_probe(batch, slot, batch_size=24):
    """Exact single-sample extraction from the production collator's packed layout.

    Compare against a separately re-collated real dataset sample before use.
    No output is a production batch24 full-model result.
    """
    from mibot.utils.joint_fk_loss import AUX
    per_sample = {"action", "action_mask", "state", "vlm_action_actual_length", *AUX}
    packed = {"input_ids", "position_ids", "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q",
              "max_length_k", "action_segments", "action_vlm_condition_segments", "pixel_values",
              "image_grid_thw", "vlm_action_target", "vlm_action_mask"}
    if set(batch) != per_sample | packed or not 0 <= slot < batch_size:
        raise ValueError("Unexpected packed CPU-probe schema or slot")
    if any(not isinstance(batch[k], torch.Tensor) or len(batch[k]) != batch_size for k in per_sample):
        raise ValueError("CPU probe per-sample alignment changed")
    offsets = batch["cu_seq_lens_q"]
    if (offsets.shape != (batch_size + 1,) or not torch.equal(offsets, batch["cu_seq_lens_k"])
            or int(offsets[0]) != 0 or int(offsets[-1]) != batch["input_ids"].shape[1]
            or not torch.equal(batch["action_segments"], torch.stack((offsets[:-1], offsets[1:]), -1))):
        raise ValueError("Packed token segments changed")
    start, end = int(offsets[slot]), int(offsets[slot + 1])
    cond = batch["action_vlm_condition_segments"][slot:slot+1]
    if int(cond[0, 0]) != start or not start < int(cond[0, 1]) <= end:
        raise ValueError("Packed conditioning segment changed")
    grids = batch["image_grid_thw"]
    if grids.shape != (2 * batch_size, 3):
        raise ValueError("Expected two views per real sample")
    patches = grids.long().prod(-1)
    if (patches <= 0).any() or int(patches.sum()) != len(batch["pixel_values"]):
        raise ValueError("Packed vision patch count changed")
    pixel_start = int(patches[:2*slot].sum())
    pixel_end = int(patches[:2*(slot+1)].sum())
    lengths = batch["vlm_action_actual_length"]
    target_start, target_end = int(lengths[:slot].sum()), int(lengths[:slot+1].sum())
    if int(lengths.sum()) != len(batch["vlm_action_target"]) or len(batch["vlm_action_mask"]) != len(batch["vlm_action_target"]):
        raise ValueError("Packed choice target count changed")
    result = {k: batch[k][slot:slot+1].clone() for k in per_sample}
    result.update(input_ids=batch["input_ids"][:, start:end].clone(),
                  position_ids=batch["position_ids"][:, :, start:end].clone(),
                  cu_seq_lens_q=offsets.new_tensor([0, end-start]),
                  cu_seq_lens_k=offsets.new_tensor([0, end-start]),
                  max_length_q=end-start, max_length_k=end-start,
                  action_segments=batch["action_segments"][slot:slot+1].clone()-start,
                  action_vlm_condition_segments=cond.clone()-start,
                  pixel_values=batch["pixel_values"][pixel_start:pixel_end].clone(),
                  image_grid_thw=grids[2*slot:2*slot+2].clone(),
                  vlm_action_target=batch["vlm_action_target"][target_start:target_end].clone(),
                  vlm_action_mask=batch["vlm_action_mask"][target_start:target_end].clone())
    return result


def cpu_probe_rows(rows, slot, *, step, device, cuda_visible, cuda_available):
    """CPU smoke-only row override; production GPU path never calls this."""
    if (step != 0 or device != "cpu" or cuda_visible != "" or cuda_available
            or type(slot) is not int or not 0 <= slot < len(rows) or len(rows) != 24):
        raise RuntimeError("CPU-only probe row override outside the bounded first CPU update")
    return rows[slot:slot+1]


def perturbation_context(batch, repeat=4):
    """Real batch24 target grid, with exactly the production repeat and action dtype."""
    from mibot.utils.joint_fk_loss import AUX, repeat_context
    action, mask = batch["action"], batch["action_mask"]
    if action.shape != (24, 30, 60) or mask.shape != action.shape or repeat != 4:
        raise ValueError("Expected actual batch24 / repeat4 calibration tensors")
    q, raw = repeat_context(batch[AUX[0]], batch[AUX[1]], repeat)
    return (action.to(torch.bfloat16).repeat_interleave(repeat, dim=0),
            mask.repeat_interleave(repeat, dim=0), q, raw)


def perturbation_gradients(objective, normalized, valid, observation, raw, residual, motion_profile):
    """The actual CPU calibration perturbation path, independently laptop-testable."""
    from mibot.utils.doosan_motion_loss import motion_multipliers
    from mibot.utils.expanded_flow import masked_flow_loss
    from mibot.utils.joint_fk_loss import output_gradient_norm
    sign = torch.where(torch.arange(6, device=normalized.device) % 2 == 0, 1, -1)
    velocity = normalized.detach().float().clone()
    velocity[:, :, :6] += residual * sign
    velocity.requires_grad_()
    focus = motion_multipliers(valid, prefix_length=0, profile=motion_profile)
    mse, _, _ = masked_flow_loss(velocity, normalized, valid, None, focus, [6, 17, 18, 19])
    loss = objective(torch.zeros_like(velocity), velocity.new_zeros((len(velocity), 1, 1)),
                     velocity, valid, observation, raw, 0)["loss_fk"]
    return dict(weighted_mse_grad=output_gradient_norm(.5*mse, velocity),
                fk_grad=output_gradient_norm(loss, velocity, retain_graph=False))
