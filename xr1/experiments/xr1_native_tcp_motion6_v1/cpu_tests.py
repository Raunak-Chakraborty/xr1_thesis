"""Laptop tests using actual installed Torch, processor, XR-1 loss and Hybrid Muon."""
import argparse
import copy
from pathlib import Path
import tempfile

import numpy as np
import torch

from checkpoint import check_optimizer, load, payload, restore_masters, restore_rng, save, validate
from contract import require, stats
from cpu_reference import import_without_liger
from model import GROUPS, configure_scheduler, lr_factor, optimizer_for


def rejects(call):
    try:
        call()
    except (RuntimeError, ValueError):
        return
    raise AssertionError('Expected invalid input to fail closed')


def packing():
    from PIL import Image
    from unittest.mock import patch
    from transformers import Qwen3VLConfig
    from conditioning_probe import qualify_conditioning
    from data import TrainingCollator
    from inference import Observation, decode, pack, physical_metrics, sensitivity_metrics
    from mibot.models.VLA import XR1
    from mibot.utils import doosan_native_tcp as nt
    from model import INTERFACES
    from objective import component_gradients, objective_fixture

    obs = Observation((.1, .2, .5), (0., 0., 1.57), (.1, .2, .3, -.2, -.3, -.1), 0.)
    cfg = stats()
    state = torch.from_numpy(nt.normalize_state(nt.pack_state(obs.joints_rad, obs.gripper)[None],
                                                cfg['q01'], cfg['q99']))
    views = [Image.new('RGB', size, color) for size, color in zip([(512, 288), (448, 320)],
                                                                  [(90, 150, 100), (100, 40, 120)])]
    instruction = [dict(role='user', content=[dict(type='image', image=im) for im in views]
                        + [dict(type='text', text='Insert the peg. /no_cot')]),
                   dict(role='assistant', content=[dict(type='text', text='<cot></cot>')])]

    def sample(h, messages=instruction):
        action = torch.zeros(30, 60)
        action[:h, :6] = 0.1
        mask = torch.from_numpy(nt.mask(h))
        suffix = ''.join(f'<a_{i}>' for i in range(h)) + '<score>'
        state_turn = dict(role='user', content=[dict(type='text', text='Robot state: <state>')])
        return dict(messages=messages + [state_turn, dict(role='assistant',
                    content=[dict(type='text', text=suffix)])], state=state,
                    action=action, action_mask=mask, vlm_action_target=action[:h],
                    vlm_action_mask=mask[:h], vlm_action_actual_length=h)

    collator = TrainingCollator()
    batch = collator([sample(h) for h in [30] * 22 + [23, 1]])
    offline = pack(collator, instruction, obs, cfg)
    legacy = collator.processor.apply_chat_template(
        [instruction], tokenize=True, return_dict=True, return_tensors='pt',
        padding=True, images_kwargs={'do_resize': False})
    for key in ('input_ids', 'pixel_values', 'image_grid_thw'):
        torch.testing.assert_close(offline[key], legacy[key], rtol=0, atol=0)
    for row, end in enumerate(batch['native_condition_lengths']):
        torch.testing.assert_close(batch['input_ids'][row:row + 1, :end], offline['input_ids'])
        torch.testing.assert_close(batch['position_ids'][:, row:row + 1, :end], offline['position_ids'])
    torch.testing.assert_close(batch['pixel_values'][:len(offline['pixel_values'])], offline['pixel_values'])
    torch.testing.assert_close(batch['state'][:1], offline['state'], rtol=0, atol=0)
    broken = sample(23)
    broken['action_mask'][28, 1] = 1
    rejects(lambda: collator([broken]))
    from mibot.data.collate.custom_collate import CustomCollate
    from mibot.utils.doosan_native_conditioning import IMAGE, check_batch, row_geometry, to_rows
    raw = CustomCollate.__call__(collator, [sample(23)])
    raw['action_vlm_condition_segments'][0, 1] += 1
    rejects(lambda: check_batch(raw, training=True))
    invalid_messages = copy.deepcopy(instruction)
    invalid_messages[1]['content'][0]['text'] += '<state><score><a_0>'
    rejects(lambda: pack(collator, invalid_messages, obs, cfg))
    packed = collator.packed([sample(1), sample(30)])
    rejects(lambda: to_rows(packed, pad_token=IMAGE))
    rejects(lambda: to_rows(packed, width=1))
    rejects(lambda: to_rows(packed | {'native_conditioning_contract': 'vision_language_only_cache_packed_sdpa_v1'}))
    bad_positions = packed['position_ids'].clone()
    bad_positions[0, 0, -1] = 0
    rejects(lambda: to_rows(packed | {'position_ids': bad_positions}))

    decoded = decode(nt.normalize_action(np.zeros((30, 60)), cfg['mean'], cfg['std'], 30), obs, cfg)
    require(set(decoded) == {'delta_tcp_pos', 'delta_tcp_rotvec'}, 'Execution fields differ')
    motion = np.column_stack(tuple(decoded.values()))
    require(np.max(np.abs(motion)) < 1e-8, 'Zero physical path failed round trip')
    require(all(v == 0 for v in physical_metrics(motion, motion).values()), 'Common metric identity failed')
    require(sensitivity_metrics(motion, motion, motion)['residual_projection_mm'] is None, 'Zero sensitivity failed')
    print('PACK_TRAIN_INFER_CACHE_SDPA_DECODER PASS', row_geometry(batch), flush=True)
    print('ACTUAL_XR1_OBJECTIVE', objective_fixture(batch), flush=True)
    small = []
    for index, steps in enumerate((30, 7, 23)):
        messages = copy.deepcopy(instruction)
        messages[0]['content'] = [
            dict(type='image', image=Image.new('RGB', (32 * (index + 2), 64), color))
            for color in ('red', 'green', 'blue')[index:] + ('red', 'green', 'blue')[:index]
        ][:2] + [dict(type='text', text=['Insert the peg.', 'Align clockwise.', 'Approach from above.'][index])]
        small.append(sample(steps, messages))
    config = Qwen3VLConfig.from_pretrained('Qwen/Qwen3-VL-4B-Instruct')
    text = config.text_config
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 128, 256, 3
    text.num_attention_heads = 8
    vision = config.vision_config
    vision.hidden_size, vision.intermediate_size, vision.out_hidden_size = 64, 128, 128
    vision.depth, vision.num_heads, vision.deepstack_visual_indexes = 3, 4, [0, 1, 2]
    with patch.object(XR1.Qwen3VLConfig, 'from_pretrained', return_value=config), \
            patch.object(XR1, 'DiT', return_value=XR1.DiT(layer_num=3)):
        model = XR1.xr1(attn_implementation='sdpa', async_train=False, action_contract=nt.SCHEMA,
                        ffn_gradient_checkpointing=False, vision_gradient_checkpointing=False)
    import json
    print('REDUCED_XR1_ACTUAL_CONDITIONING PASS',
          json.dumps(qualify_conditioning(model, collator, small, [obs] * 3, cfg), sort_keys=True), flush=True)
    wrapper = torch.nn.Module()
    wrapper.model = model.train()
    blocks = tuple(f'model.{stack}.{i}.' for stack in
                   ('vlm.model.visual.blocks', 'vlm.model.language_model.layers', 'dit.layers') for i in (1, 2))
    for name, parameter in wrapper.named_parameters():
        selected = name.startswith(blocks + INTERFACES)
        parameter.requires_grad_(selected)
        if selected:
            parameter.data = parameter.detach().float()
    gradients = component_gradients(wrapper, collator([small[0]]),
                                    lambda name: print('REDUCED_XR1_WEIGHTED_GRADIENT', name, flush=True),
                                    blocks=blocks)
    module_norms = {name: {root: row['norm'] for root, row in result['modules'].items()}
                    for name, result in gradients.items()}
    print('REDUCED_XR1_WEIGHTED_GRADIENTS PASS', json.dumps(module_norms, sort_keys=True), flush=True)


def optimizer_replay():
    shapes = [(4, 3), (3, 2), (2,)]
    wrapper = torch.nn.Module()
    wrapper.params = torch.nn.ParameterList(torch.nn.Parameter(torch.randn(shape)) for shape in shapes)
    group_names = dict(zip(GROUPS, ([f'params.{i}'] for i in range(len(GROUPS))), strict=True))
    inv = dict(group_order=group_names, rows={f'params.{i}': {'shape': list(shape)} for i, shape in enumerate(shapes)})

    def engine():
        opt = optimizer_for({g: [p] for g, p in zip(GROUPS, wrapper.params, strict=True)})
        return opt, configure_scheduler(opt)

    def step(opt, sched):
        opt.zero_grad()
        loss = sum((p * torch.randn_like(p)).square().mean() for p in wrapper.params)
        loss.backward()
        opt.step()
        sched.step()
        return loss.detach()

    require(lr_factor(0) == 0.1 and lr_factor(500) == 1 and lr_factor(48000) == 0.25, 'LR anchor differs')
    opt, sched = engine()
    check_optimizer(opt.state_dict(), 0, inventory=inv)
    step(opt, sched)
    binding = {'test_fixture': 'native'}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'fixture.ckpt'
        save(path, payload(wrapper, opt, sched, binding, 1), inventory=inv)
        loss = step(opt, sched)
        expected = [p.detach().clone() for p in wrapper.params]
        ck = load(path)
        validate(ck, binding, check_finite=True, inventory=inv)
        for override in ({'schema': 'xr1-motion-compact-lightning-v1'}, {'sample_cursor': 25},
                         {'binding': {'test_fixture': 'historical'}}, {'step': 0}):
            rejects(lambda: validate(ck | override, binding, inventory=inv))
        restore_masters(wrapper, ck)
        opt, sched = engine()
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        restore_rng(ck['rng'])
        torch.testing.assert_close(step(opt, sched), loss, rtol=0, atol=0)
        for wanted, p in zip(expected, wrapper.params, strict=True):
            torch.testing.assert_close(p, wanted, rtol=0, atol=0)
        check_optimizer(opt.state_dict(), 2, inventory=inv, check_finite=True)
    print('ACTUAL_HYBRID_MUON_COMPACT_EXACT_REPLAY PASS', flush=True)


def relocation_fixture():
    import hashlib
    import json
    from population import episode_identity

    relative = 'part/episode_000001/episode_000001.json'
    episode = {'num_frames': 5, 'videos': {c: [{'path': f'/d03/part/episode_000001/videos/{c}.mp4'}]
               for c in ('external_camera_2', 'tcp_camera')}, 'proprios': {'test': [2, 3]}}
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder)
        originals = p / 'original'
        original = originals / relative
        original.parent.mkdir(parents=True)
        raw = json.dumps(episode).encode()
        original.write_bytes(raw)
        row = dict(source_sha256=hashlib.sha256(raw).hexdigest())
        target = p / 'relocated.json'
        relocated = copy.deepcopy(episode)
        for items in relocated['videos'].values():
            items[0]['path'] = items[0]['path'].replace('/d03/', '/claix/')
        target.write_text(json.dumps(relocated))
        _, found = episode_identity(target, relative, row, originals)
        require(found['relocation']['original_sha256'] == row['source_sha256'], 'Relocation provenance missing')
        rejects(lambda: episode_identity(target, relative, row, None))
        relocated['proprios']['test'][1] += 1
        target.write_text(json.dumps(relocated))
        rejects(lambda: episode_identity(target, relative, row, originals))
    print('RELOCATION_PROVENANCE PASS', flush=True)


def stationary_transition():
    from inference import Observation, decode
    from mibot.utils import doosan_native_tcp as nt

    frame = np.arange(31)
    onset = np.maximum(frame - 6, 0)
    pos = np.column_stack((.3 + .0002 * onset, np.full(31, .2), .4 + .0005 * onset))
    rot = np.column_stack((np.zeros(31), np.zeros(31), 1.57 + .002 * onset))
    traj = dict(num_frames=31, proprios=dict(tcp_pos=pos, tcp_rotvec=rot),
                xr1_export=dict(reference_indices=frame, action_target_reference_indices=frame + 1))
    raw = nt.window(traj, 0, 30)
    require(not raw[:6].any() and np.all(raw[6:, 2] > 0) and np.all(raw[6:, 5] > 0),
            'Stationary-to-motion labels differ from the measured poses')
    cfg = stats()
    obs = Observation(tuple(pos[0]), tuple(rot[0]), (0.,) * 6, 0.)
    normalized = nt.normalize_action(raw, cfg['mean'], cfg['std'], 30)
    motion = decode(normalized, obs, cfg)
    np.testing.assert_allclose(motion['delta_tcp_pos'], np.diff(pos, axis=0), rtol=0, atol=1e-8)
    np.testing.assert_allclose(motion['delta_tcp_rotvec'], np.diff(rot, axis=0), rtol=0, atol=1e-8)
    print('MEASURED_STATIONARY_TO_MOTION_LABEL_AND_DECODE PASS', flush=True)


def validation_metrics():
    from evaluate import episode_metric, task_of
    from inference import Observation, correction_metrics, measured_increments, motion_events

    observation = Observation((0., 0., 0.), (0., 0., 0.), (0.,) * 6, 0.)
    target = np.zeros((8, 6))
    target[3:5, 0], target[5:, 0] = .0006, -.0003
    target[3:5, 5], target[5:, 5] = .009, -.004
    episode = {'proprios': {'tcp_pos': np.vstack((np.zeros((1, 3)), np.cumsum(target[:, :3], axis=0))),
                           'tcp_rotvec': np.vstack((np.zeros((1, 3)), np.cumsum(target[:, 3:], axis=0)))}}
    measured = measured_increments(episode, 0, len(target))
    np.testing.assert_allclose(measured, target, atol=1e-12, rtol=0)
    direction = correction_metrics(target, measured, observation)
    np.testing.assert_allclose([direction['lateral_cosine'], direction['rotation_cosine']], [1., 1.])
    require(correction_metrics(-target, measured, observation)['lateral_projection_mm'] < 0,
            'Opposite lateral motion was scored as aligned')
    event = motion_events(target, measured, observation)
    require(event['onset']['delay_steps'] == 0 and event['quiet_drift']['translation_mm'] == 0
            and len(event['reversals']) == 2 and all(r['matched'] for r in event['reversals']),
            'Onset or reversal reference differs')
    zero_event = motion_events(np.zeros_like(target), measured, observation)
    require(zero_event['onset']['predicted_step'] is None and not any(r['matched'] for r in zero_event['reversals']),
            'Stationary prediction was credited for onset or reversal')
    rows = [dict(episode_relative='a', metric=x) for x in (0, 0, 0)] + [dict(episode_relative='b', metric=10)]
    result = episode_metric(rows, lambda r: r['metric'])
    require(result['episode_mean'] == 5 and result['episodes'] == 2 and result['windows'] == 4
            and result['episode_bootstrap_95'] is not None, 'Expected equal episode weighting')
    require(task_of('dataset/assembly/part/episode/example.json') == 'dataset/assembly/part',
            'Validation task grouping differs')
    print('VALIDATION_MEASURED_CORRECTION_EVENTS_AND_EPISODE_UNCERTAINTY PASS', flush=True)


def released_meta(base):
    from contract import HERE, RECIPE, read, verify
    from mibot.models.VLA.XR1 import xr1
    from model import inventory

    verify(base, RECIPE['base_sha256'])
    # Beta validates tensor values at construction. Meta tensors have no values.
    prior = torch.distributions.Distribution._validate_args
    torch.distributions.Distribution.set_default_validate_args(False)
    try:
        with torch.device('meta'):
            wrapper = torch.nn.Module()
            wrapper.model = xr1(**RECIPE['architecture'], action_contract=RECIPE['action_contract'])
    finally:
        torch.distributions.Distribution.set_default_validate_args(prior)
    released = torch.load(base, map_location='meta', mmap=True, weights_only=True)['module']
    architecture = wrapper.state_dict()
    require(set(released) == set(architecture) and
            all(p.shape == architecture[name].shape for name, p in released.items()),
            'Strict released architecture key/shape contract differs')
    actual = inventory(dict(wrapper.named_parameters(remove_duplicate=False)))
    require(actual == inventory(released) == read(HERE / 'inventory.json'), 'Native inventory differs')
    print('ACTUAL_XR1_META_ARCHITECTURE_STRICT_RELEASE_AND_INVENTORY PASS', len(released),
          actual['total_tensors'], actual['total_elements'], actual['routing_sha256'], flush=True)


def uniform_schedule(root):
    from contract import RECIPE
    from data import NativeTrainingDataset, draw, schedule_identity

    ds = NativeTrainingDataset(root, {'relocations': {}})
    ids = ds.samples.indices
    n = 289415
    require(len(ids) == RECIPE['steps'] * RECIPE['batch'], 'Sample schedule length differs')
    cycles = [set(ids[i:i + n]) for i in range(0, len(ids), n)]
    require(all(part == cycles[0] and len(part) == n for part in cycles[:-1])
            and cycles[-1] <= cycles[0] and len(cycles[-1]) == len(ids) % n, 'Uniform cycles differ')
    cursor = 17 * RECIPE['batch']
    replay = [draw(ds, i) for i in range(cursor, cursor + RECIPE['batch'])]
    require(replay == [[Path(row['file']).relative_to(root).as_posix(), row['frame_index']]
                       for row in ds.samples[cursor:cursor + RECIPE['batch']]], 'Uniform replay cursor differs')
    print('ACTUAL_NATIVE_UNIFORM_SCHEDULE PASS', len(ids), [len(p) for p in cycles], schedule_identity(ds), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--base', type=Path)
    p.add_argument('--train-root', type=Path)
    a = p.parse_args()
    require(not torch.cuda.is_available(), 'Use the laptop CUDA-hidden CPU environment')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    import_without_liger()
    from contract import processor_identity
    from evaluate import archived
    processor_identity()
    archived(a.reference)
    print('PINNED_PROCESSOR_AND_VAL476_REFERENCE PASS', flush=True)
    relocation_fixture()
    stationary_transition()
    validation_metrics()
    optimizer_replay()
    packing()
    if a.base:
        released_meta(a.base)
    if a.train_root:
        uniform_schedule(a.train_root)
