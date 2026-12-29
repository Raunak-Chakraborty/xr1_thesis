"""Test-only forward and cache extraction from the qualified dense XR1.py.

Source SHA256 e57a36f658f7d37bc78f2455481154a0e450307dea619195a48c97adc1a5fcaa.
The two method bodies below retain the explicit block-causal oracle. They
run on the same weights and unchanged model modules as the candidate.
"""
import random
from contextlib import contextmanager
from types import MethodType

import torch
import torch.nn.functional as F

from mibot.utils.doosan_native_conditioning import ACTION_END as ACTION_END_ID
from mibot.utils.doosan_native_conditioning import ACTION_START as ACTION_START_ID
from mibot.utils.doosan_native_conditioning import SCORE as SCORE_ID
from mibot.utils.doosan_motion_loss import motion_multipliers
from mibot.utils.model_utils import auto_cast

FLOW_CONDITIONING = "vision_language_only_cache_packed_sdpa_v1"


@contextmanager
def oracle(model):
    """Temporarily bind the snapshot methods to the qualification model."""
    forward = model.forward
    cache = model._native_flow_cache
    model.forward = MethodType(DenseForward.forward, model)
    model._native_flow_cache = DenseForward._native_flow_cache
    try:
        yield
    finally:
        model.forward = forward
        model._native_flow_cache = cache


def dense_batch(packed):
    return dict(packed, native_conditioning_contract=FLOW_CONDITIONING)


class DenseForward:
    @staticmethod
    def _native_flow_cache(past_key_values, position_ids, segments):
        bounds = segments.tolist()
        max_length = max(end - start for start, end in bounds)
        if len(bounds) == 1:
            start, end = bounds[0]
            cache = [(k[:, :, start:end], v[:, :, start:end]) for k, v in past_key_values]
            return cache, position_ids[:, :, start:end], position_ids.new_ones((1, max_length), dtype=torch.bool)

        # Slice before padding, without materializing an all-layer copy of the
        # packed sequence (including tokens outside the conditioning prefix).
        def pack(tensor):
            return torch.cat([F.pad(tensor[..., start:end, :], (0, 0, 0, max_length - end + start))
                              for start, end in bounds])

        cache = [(pack(k), pack(v)) for k, v in past_key_values]
        positions = pack(position_ids.permute(1, 2, 0)).permute(2, 0, 1)
        lengths = segments[:, 1] - segments[:, 0]
        mask = torch.arange(max_length, device=lengths.device)[None, :] < lengths[:, None]
        return cache, positions, mask

    @auto_cast
    def forward(self, batch, return_loss=False, *, inference_noise=None):
        segments = batch.pop("action_vlm_condition_segments", None)
        if batch.pop("native_contract", None) != self.action_contract:
            raise ValueError("XR-1 batch action contract differs from model")
        conditioning = batch.pop("native_conditioning_contract", None)
        if self.action_contract and (
            conditioning != FLOW_CONDITIONING or segments is None or batch["position_ids"].shape[0] != 4
        ):
            raise ValueError("Native conditioning requires verified cache bounds and packed text positions")
        if self.action_contract and len(segments) > 1:
            # Qwen creates a DynamicCache before calling create_causal_mask.
            # With a cache present, Transformers does not infer sample boundaries
            # from the text positions. Supply the SDPA mask explicitly.
            text_positions = batch["position_ids"][0, 0]
            sample_ids = (text_positions == 0).cumsum(dim=0)
            batch["attention_mask"] = (sample_ids[:, None] == sample_ids[None, :]).tril_()[None, None]
        batch.pop("action_segments", None)
        action = batch.pop("action")
        action_mask = batch.pop("action_mask")
        state = batch.pop("state")
        if inference_noise is not None and (
            self.training or not self.action_contract or inference_noise.shape != action.shape
            or inference_noise.device != action.device or not torch.is_floating_point(inference_noise)
            or not torch.isfinite(inference_noise).all()
        ):
            raise ValueError("Fixed noise requires a finite native inference tensor matching the action shape/device")
        if self.training:
            prefix_length = random.randint(1, 6) if self.async_train and random.random() < 0.5 else 0
        else:
            prefix_length = batch.pop("prefix_length", 0)
            if self.action_contract and prefix_length:
                raise ValueError("Native inference requires a fresh observation anchor")

        batch.pop("labels", None)
        if self.training:
            actual_lengths = batch.pop("vlm_action_actual_length")
            choice_target = batch.pop("vlm_action_target")
            choice_mask = batch.pop("vlm_action_mask")
            state_embeds = self.state_projector_choice(state.flatten(0, 1))
            vlm_outputs = self.vlm(
                **batch, state_embeds=state_embeds, use_cache=True, skip_logits=True
            )
            action_choice = self.action_projector_choice(
                vlm_outputs.hidden_states[
                    (batch["input_ids"] >= ACTION_START_ID) & (batch["input_ids"] < ACTION_END_ID)
                ]
            )
            score_choice = self.score_projector_choice(
                vlm_outputs.hidden_states[batch["input_ids"] == SCORE_ID]
            )
        else:
            state_embeds = None if self.action_contract else self.state_projector_choice(state.flatten(0, 1))
            vlm_outputs = self.vlm(
                **batch, state_embeds=state_embeds, use_cache=True, skip_logits=True
            )

        if self.action_contract:
            past_key_values, position_ids, cache_mask = self._native_flow_cache(
                vlm_outputs.past_key_values, vlm_outputs.position_ids[-3:], segments
            )
        else:
            past_key_values, position_ids, cache_mask = self._unpad(
                list(vlm_outputs.past_key_values), vlm_outputs.position_ids, vlm_outputs.attention_mask, segments
            )
        batch_size, action_length, _ = action.shape
        state_length = state.shape[1]
        query_length = 1 + state_length + action_length
        prefix = action[:, :prefix_length]

        dit_position_ids = (
            torch.arange(query_length, device=action.device).view(1, 1, -1).repeat(3, batch_size, 1)
            + position_ids.max(dim=-1).values[..., None]
            + 1
        )
        if action_length > prefix_length:
            dit_position_ids[:, :, -(action_length - prefix_length) :] += 10
        cache_mask = cache_mask[:, None, :].expand(-1, query_length, -1)
        causal_mask = torch.tril(torch.ones(batch_size, query_length, query_length, device=action.device))
        if self.training and prefix_length > 2:
            causal_mask = self._random_mask_prefix(causal_mask, prefix_length, state_length)
        if self.action_contract:
            # Valid actions can only see the valid prefix. The sink guarantees
            # every query, including a padded query, has at least one key.
            causal_mask[:, :, 1 + state_length:] *= action_mask[:, None, :, 0]
        attn_mask = torch.cat([cache_mask, causal_mask], dim=-1)[:, None].bool()

        state_embed = self.state_projector(state)
        dit_position_ids = self._repeat(dit_position_ids, dim=1)
        action = self._repeat(action)
        action_mask = self._repeat(action_mask)
        prefix = self._repeat(prefix)
        state_embed = self._repeat(state_embed)
        attn_mask = self._repeat(attn_mask)
        position_embeds = self.rotary_emb(action, dit_position_ids)

        noise = torch.randn_like(action) if inference_noise is None else inference_noise.to(action.dtype)
        if self.action_contract:
            noise = noise.masked_fill(~action_mask.bool(), 0)
        kwargs = dict(
            action_mask=action_mask,
            state_embed=state_embed,
            position_embeds=position_embeds,
            past_key_values=past_key_values,
            attn_mask=attn_mask,
            prefix_length=prefix_length,
        )
        if self.training:
            timestep = ((1 - self.beta.sample((action.shape[0],)).to(action.device)) * 0.999).to(action.dtype)
            timestep = timestep[:, None, None]
            noisy_action = (1 - timestep) * noise + timestep * action
            target = action - noise
            pred = self.dit_forward(
                torch.cat([prefix, noisy_action[:, prefix_length:]], dim=1), timestep, **kwargs
            )[:, prefix_length:]
            target = target[:, prefix_length:]
            if prefix_length:
                prefix_pred = self._generate(torch.cat([prefix, noise[:, prefix_length:]], dim=1), kwargs)
                weight = (prefix_pred[:, prefix_length:] - action[:, prefix_length:]).abs()
            else:
                weight = torch.ones_like(pred)
            action_mask = action_mask[:, prefix_length:]
        else:
            return self._generate(torch.cat([prefix, noise[:, prefix_length:]], dim=1), kwargs)

        if not return_loss:
            return pred

        focus = (
            motion_multipliers(action_mask, prefix_length=prefix_length, profile=self.motion_focus_loss)
            if self.motion_focus_loss is not None else None
        )
        loss_mse, loss_freq = self.compute_flow_loss(pred, target, action_mask, weight, focus)
        loss_choice, loss_score = self.compute_choice_loss(
            action_choice, score_choice, choice_target, choice_mask, actual_lengths
        )
        loss = 0.5 * loss_mse + self.freq_coefficient * loss_freq + 0.5 * loss_choice + 0.5 * loss_score
        return {
            "loss": loss,
            "loss_mse": loss_mse,
            "loss_freq": loss_freq,
            "loss_l1": loss_choice,
            "loss_score": loss_score,
        }
