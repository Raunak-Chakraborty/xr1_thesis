"""Numerical gates on the real XR-1 forward with reduced random FP32 weights."""
import copy
from contextlib import ExitStack
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from conditioning_probe import compare_sample, distance, inspect_forward
from contract import require
from cpu_reference import import_without_liger
from data import TrainingCollator, verify_row_association
from dense_reference import dense_batch, oracle
from mibot.utils.doosan_native_conditioning import to_rows
from mibot.utils.doosan_native_tcp import SCHEMA, mask


def fixtures():
    prompts = ['Insert.', 'Move toward the lower edge.', 'Keep the connector square with the slot.',
               'Watch the wrist view while aligning the near end.', 'Use the rightmost corner as a reference.']
    sizes = [((64, 64), (64, 96)), ((96, 64), (128, 64)), ((96, 96), (64, 128)),
             ((64, 128), (128, 96)), ((128, 128), (128, 64))]
    for i, h in enumerate((30, 1, 13, 30, 7)):
        rng = np.random.default_rng(39 + i)
        base = [dict(type='image', image=Image.fromarray(rng.integers(0, 256, (y, x, 3), dtype=np.uint8)))
                for x, y in sizes[i]]
        messages = [dict(role='user', content=base + [dict(type='text', text=prompts[i] + ' /no_cot')]),
                    dict(role='assistant', content=[dict(type='text', text='<cot></cot>')]),
                    dict(role='user', content=[dict(type='text', text='Robot state: <state>')]),
                    dict(role='assistant', content=[dict(type='text', text=''.join(f'<a_{j}>' for j in range(h))
                                                        + '<score>')])]
        action, state = torch.zeros(30, 60), torch.zeros(1, 60)
        action[:h, :6] = torch.from_numpy(rng.standard_normal((h, 6))).float()
        state[0, :6] = torch.from_numpy(rng.uniform(-1, 1, 6)).float()
        state[0, 7] = (-1) ** i
        valid = torch.from_numpy(mask(h))
        yield dict(messages=messages, action=action, state=state, action_mask=valid,
                   vlm_action_target=action[:h], vlm_action_mask=valid[:h], vlm_action_actual_length=h)


def fp32_model():
    import_without_liger()
    from mibot.models.VLA import XR1

    config = XR1.Qwen3VLConfig.from_pretrained('Qwen/Qwen3-VL-4B-Instruct')
    text, vision = config.text_config, config.vision_config
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 128, 256, 3
    text.num_attention_heads = 8
    vision.hidden_size, vision.intermediate_size, vision.out_hidden_size = 64, 128, 128
    vision.depth, vision.num_heads, vision.deepstack_visual_indexes = 3, 4, [0, 1, 2]
    with patch.object(XR1.Qwen3VLConfig, 'from_pretrained', return_value=config), \
            patch.object(XR1, 'DiT', return_value=XR1.DiT(layer_num=3)):
        model = XR1.xr1(attn_implementation='sdpa', async_train=False, action_contract=SCHEMA,
                        ffn_gradient_checkpointing=False, vision_gradient_checkpointing=False).float()

    def timestep_fp32(timestep):
        i = torch.arange(model.t_embedder.frequency_embedding_size // 2, dtype=torch.float32)
        frequencies = torch.exp(-np.log(10000) * i / len(i))
        x = timestep[:, None].float() * frequencies[None]
        return model.t_embedder.mlp(torch.cat([x.cos(), x.sin()], dim=-1))[:, None]

    model.t_embedder.forward = timestep_fp32
    return model.train()


def compare_forward(model, collator, samples):
    solos = []
    for sample in samples:
        packed = collator.packed([sample])
        row, single_loss = inspect_forward(model, to_rows(packed), full_cache=True, fp32=True)
        dense, dense_loss = inspect_forward(model, packed, dense=True, full_cache=True, fp32=True)
        compare_sample(row[0], dense[0], full_cache=True)
        for key in single_loss:
            distance(single_loss[key], dense_loss[key])
        solos.append((row[0], single_loss))

    for name, indices in (('B3-focal-middle', (2, 1, 0)), ('B4-focal-first', (1, 0, 2, 3)),
                          ('B4-focal-last', (3, 0, 2, 1)), ('B4-changed-neighbors', (4, 2, 3, 1))):
        items = [samples[i] for i in indices]
        packed = collator.packed(items)
        batch = to_rows(packed)
        verify_row_association(batch, (collator([item]) for item in items))
        actual, losses = inspect_forward(model, batch, full_cache=True, fp32=True)
        dense, dense_losses = inspect_forward(model, packed, dense=True, full_cache=True, fp32=True)
        wider = to_rows(packed, pad_token=42, width=batch['input_ids'].shape[1] + 29)
        padded, padded_losses = inspect_forward(model, wider, full_cache=True, fp32=True)
        results = []
        for j, i in enumerate(indices):
            results.append(dict(row_dense=compare_sample(actual[j], dense[j], full_cache=True),
                                row_single=compare_sample(actual[j], solos[i][0], full_cache=True),
                                padding_intervention=compare_sample(padded[j], actual[j], full_cache=True)))
        for key in losses:
            distance(losses[key], dense_losses[key])
            distance(losses[key], padded_losses[key])
        steps = [samples[i]['vlm_action_actual_length'] for i in indices]
        for key in ('loss_mse', 'loss_freq', 'loss_l1', 'loss_score'):
            weights = steps if key == 'loss_mse' else [n == 30 if key == 'loss_freq' else 1 for n in steps]
            average = sum(w * solos[i][1][key] for i, w in zip(indices, weights)) / sum(weights)
            distance(losses[key], average)
        print('FP32_ROW_DENSE_SINGLE PASS', name, json.dumps(dict(
            layouts=[actual[0]['attention'][0], dense[0]['attention'][0], padded[0]['attention'][0]],
            reference_magnitudes_and_differences=results,
            aggregate_loss={key: float(loss) for key, loss in losses.items()}), sort_keys=True), flush=True)

    # Reordering a sample's two camera items must change its pre-action cache.
    changing = copy.deepcopy(samples[1])
    images = changing['messages'][0]['content']
    images[0], images[1] = images[1], images[0]
    moved, _ = inspect_forward(model, collator([changing]), fp32=True)
    require(any(not torch.equal(a[0], b[0]) for a, b in zip(moved[0]['cache'], solos[1][0]['cache'], strict=True)),
            'Swapping the two cameras did not affect the cache')


def gradients(model, collator, samples, dense):
    batch = collator.packed(samples)
    if not dense:
        batch = to_rows(batch)
    pixels = batch['pixel_values'].clone().requires_grad_()
    action = batch['action'].clone().requires_grad_()
    state = batch['state'].clone().requires_grad_()
    batch = dict(batch, pixel_values=pixels, action=action, state=state)
    b = len(samples)
    noise = torch.randn((b * 4, 30, 60), generator=torch.Generator().manual_seed(151))
    t = torch.linspace(.1, .9, b * 4)
    layer = model.vlm.model.language_model.layers[-1]
    params = dict(pixels=pixels, action=action, state=state,
                  state_aux=next(model.state_projector_choice.parameters()),
                  state_dit=next(model.state_projector.parameters()), k=layer.self_attn.k_proj.weight,
                  v=layer.self_attn.v_proj.weight, k_norm=layer.self_attn.k_norm.weight,
                  input_norm=layer.input_layernorm.weight, q_norm=layer.self_attn.q_norm.weight,
                  q=layer.self_attn.q_proj.weight, o=layer.self_attn.o_proj.weight, mlp=layer.mlp.down_proj.weight,
                  post_norm=layer.post_attention_layernorm.weight)
    predictions = []
    with ExitStack() as stack:
        stack.callback(model.action_output_layer.register_forward_hook(
            lambda module, args, output: predictions.append(output)).remove)
        stack.enter_context(patch.object(model, 'beta', SimpleNamespace(sample=lambda shape: t)))
        stack.enter_context(patch.object(torch, 'randn_like', lambda x: noise))
        if dense:
            stack.enter_context(oracle(model))
            batch = dense_batch(batch)
        result = model.forward.__wrapped__(model, dict(batch), return_loss=True)
    pred, = predictions
    flow = .5 * result['loss_mse'] + result['loss_freq']
    values = torch.autograd.grad(flow, [*params.values(), pred], allow_unused=True, retain_graph=True)
    flow_grads = dict(zip([*params, 'pred'], values, strict=True))
    for name, grad in flow_grads.items():
        expected = name not in {'state_aux', 'q', 'q_norm', 'o', 'mlp', 'post_norm'}
        require(bool(grad is not None and grad.count_nonzero()) == expected, f'Unexpected flow gradient {name}')
    for grad, valid in ((flow_grads['pred'], batch['action_mask'].repeat_interleave(4, 0)),
                        (flow_grads['action'], batch['action_mask'])):
        require(not grad[~valid.bool()].count_nonzero(), 'Inactive or padded action gradient')
    for key in ('loss_l1', 'loss_score'):
        own, direct = torch.autograd.grad(result[key], (params['state_aux'], params['state_dit']),
                                          retain_graph=True, allow_unused=True)
        require(own is not None and own.count_nonzero() and (direct is None or not direct.count_nonzero()),
                f'Auxiliary state gradient route differs for {key}')
        flow_grads[key + '_state_aux'] = own
    focal = b // 2
    own_steps = samples[focal]['vlm_action_actual_length']
    focal_grad, = torch.autograd.grad(pred[4 * focal:4 * focal + 4, :own_steps, :6].square().sum(), pixels)
    counts = batch['image_grid_thw'].prod(-1).view(-1, 2).sum(-1).tolist()
    grad_norms = [float(x.norm()) for x in focal_grad.split(counts)]
    require(all((norm > 0) == (i == focal) for i, norm in enumerate(grad_norms)), 'Focal pixel gradients crossed rows')
    print('FP32_GRADIENT_ROUTES PASS', 'dense' if dense else 'row', 'focal_pixel_norms', grad_norms,
          'weighted_flow_mse_fft', {name: None if g is None else float(g.norm()) for name, g in flow_grads.items()},
          flush=True)
    return {name: g for name, g in flow_grads.items() if g is not None and g.count_nonzero()}


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(784)
    model = fp32_model()
    collator = TrainingCollator()
    samples = list(fixtures())
    compare_forward(model, collator, samples)
    row = gradients(model, collator, samples[:3], dense=False)
    reference = gradients(model, collator, samples[:3], dense=True)
    print('FP32_DENSE_ROW_GRADIENT_PARITY PASS',
          json.dumps({k: distance(g, reference[k]) for k, g in row.items()}, sort_keys=True), flush=True)
