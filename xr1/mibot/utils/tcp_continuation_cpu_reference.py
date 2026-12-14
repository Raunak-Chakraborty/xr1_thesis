"""CPU-only Qwen reference operators for full-weight CPU qualification.

Never imported or installed by training/inference GPU entrypoints. These are
mathematical references, not a claim of Liger CUDA numerical parity.
"""
import os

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


def extract_packed_probe(batch, slot, batch_size=24):
    """Exact single-sample extraction from the production collator's packed layout.

    Compare against a separately re-collated real dataset sample before use.
    No output is a production batch24 full-model result.
    """
    from mibot.utils.tcp_continuation_replay import AUX
    per_sample = {"action", "action_mask", "state", "vlm_action_actual_length", AUX}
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


def install_cpu_reference():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("CPU reference override requires a CUDA-hidden CPU process")
    from mibot.models.VLM import qwen3vl

    qwen3vl.Qwen3VLTextRMSNorm = CPUReferenceRMSNorm
    qwen3vl.apply_rotary_pos_emb = cpu_reference_rope
