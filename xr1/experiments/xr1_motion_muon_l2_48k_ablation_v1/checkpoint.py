"""Last2-specific validation around the historical Lightning checkpoint schema."""
import math

import torch

from contract import BATCH, GROUPS, HERE, PEAKS, SEED, STEPS, WORKERS, read, require
from inventory import key_hash
from mibot.utils.claix_checkpoint import restore_rng, rng_state
from mibot.utils.doosan_replay import make_contract, validate_cursor

REPLAY = make_contract(data_horizon=STEPS, batch_size=BATCH, world_size=1,
                       sampler_seed=SEED, num_workers=WORKERS)
BINDING_KEY = 'xr1_muon48_last2'


def capture_rng():
    state = rng_state()
    kind, values, *tail = state['numpy']
    state['numpy'] = (kind, values.tolist(), *tail)
    return state


def restore_saved_rng(state):
    import numpy as np
    kind, values, *tail = state['numpy']
    restore_rng(state | {'numpy': (kind, np.array(values, dtype=np.uint32), *tail)})


def keep_epoch_open(ck, horizon):
    """Lightning closes the epoch after should_stop even with draws remaining."""
    step = ck['global_step']
    if step >= horizon:
        return
    loop = ck['loops']['fit_loop']
    epoch = loop['epoch_progress']
    active = dict(ready=1, started=1, processed=0, completed=0)
    closed = dict(ready=1, started=1, processed=1, completed=1)
    if epoch['total'] == epoch['current'] == active:
        require(ck['epoch'] == 0, 'Active fixed epoch has an unexpected epoch index')
        return  # Periodic save during on_train_batch_end.
    batches = loop['epoch_loop.batch_progress']
    consumed = dict(ready=step, started=step, processed=step, completed=step)
    opt = loop['epoch_loop.automatic_optimization.optim_progress']['optimizer']['step']
    require(epoch['total'] == epoch['current'] == closed and ck['epoch'] == 1
            and batches['total'] == batches['current'] == consumed
            and opt['total']['completed'] == opt['current']['completed'] == step
            and not batches['is_last_batch'],
            'Unrecognized early-stop boundary in Lightning checkpoint')
    # Keep the absolute completed batch/optimizer counters. Reopen epoch zero,
    # whose sampler is restored from the independently validated consumed cursor.
    epoch['total'] = dict(active)
    epoch['current'] = dict(active)
    ck['epoch'] = 0


def check_committed_loop(ck, *, resumable):
    step = ck['global_step']
    fit = ck['loops']['fit_loop']
    batches = fit['epoch_loop.batch_progress']
    opt = fit['epoch_loop.automatic_optimization.optim_progress']['optimizer']['step']
    require(batches['total'] == batches['current']
            and all(batches['total'][k] == step for k in ('ready', 'started', 'processed'))
            and opt['total']['completed'] == opt['current']['completed'] == step
            and batches['total']['completed'] in (step - 1, step),
            'Lightning loop progress disagrees with consumed draws')
    if resumable:
        require(ck['epoch'] == 0 and not batches['is_last_batch'] and batches['total']['completed'] == step,
                'Resume requires a fully committed graceful boundary in epoch zero')


def all_finite(tensors):
    # A vector norm turns NaN/Inf into a scalar without a tensor-sized mask.
    return bool(torch.stack([torch.linalg.vector_norm(t.detach().reshape(-1).float())
                             for t in tensors]).isfinite().all())


def check_optimizer(current, step, *, inventory, finite=False, peaks=PEAKS, horizon=STEPS):
    from mibot.models.runner.doosan_fresh_runner import cosine_factor

    groups = current['param_groups']
    require(tuple(g['group_name'] for g in groups) == GROUPS, 'Optimizer group order changed')
    settings = read(HERE / 'recipe.json')['optimizer']
    slots = set()
    states = []
    for i, group in enumerate(groups):
        muon = i == 0
        names = inventory['group_order'][GROUPS[i]]
        require(len(group['params']) == len(names) and group['use_muon'] is muon,
                'Optimizer group size or route changed')
        expected = dict(weight_decay=(.01, .01, 0.)[i], weight_decouple=True,
                        initial_lr=peaks[i], foreach=None)
        if muon:
            expected.update({k: settings[k] for k in ('momentum', 'nesterov', 'ns_steps',
                             'ns_method', 'use_adjusted_lr', 'ns_reset_steps', 'ns_coeffs')})
        else:
            expected.update(betas=settings['adamw_betas'], eps=settings['adamw_epsilon'])
        for key, value in expected.items():
            actual = group[key]
            if isinstance(actual, (tuple, list)):
                from contract import digest
                require(digest(actual) == digest(value), f'Optimizer {GROUPS[i]}.{key} drift: {actual}')
            else:
                require(actual == value, f'Optimizer {GROUPS[i]}.{key} drift: {actual}')
        require(math.isclose(group['lr'], peaks[i] * cosine_factor(step, 500, horizon),
                             rel_tol=1e-12, abs_tol=0), 'Cumulative optimizer LR drift')
        if not step:
            continue
        require(group['step'] == step, 'Optimizer step drift')
        for idx, name in zip(group['params'], names, strict=True):
            state = current['state'][idx]
            require(idx not in slots, f'Duplicate optimizer slot: {idx}')
            slots.add(idx)
            required = {'momentum_buffer'} if muon else {'exp_avg', 'exp_avg_sq'}
            require(set(state) == required, f'Optimizer state invalid for {name}')
            for tensor in state.values():
                require(tensor.dtype == torch.float32 and list(tensor.shape) == inventory['rows'][name]['shape'],
                        f'Optimizer moment shape/dtype invalid for {name}')
                states.append(tensor)
    require(set(current['state']) == slots, 'Optimizer state contains unbound parameters')
    if finite:
        require(all_finite(states), 'Nonfinite optimizer state')


def check_masters(state, inventory, *, finite=False):
    require(set(state) == set(inventory['rows']) and key_hash(state) == inventory['selected_keys_sha256'],
            'Checkpoint selected keys differ from Last2')
    for name, tensor in state.items():
        require(tensor.dtype == torch.float32 and list(tensor.shape) == inventory['rows'][name]['shape'],
                f'Checkpoint selected FP32 master mismatch: {name}')
    if finite:
        require(all_finite(state.values()), 'Nonfinite selected masters')


def scheduler_state(state, step):
    from mibot.models.runner.doosan_fresh_runner import cosine_factor
    require(state['last_epoch'] == step and state['_step_count'] == step + 1
            and tuple(state['base_lrs']) == PEAKS
            and tuple(state['_last_lr']) == tuple(p * cosine_factor(step, 500, STEPS) for p in PEAKS),
            'Scheduler cursor or base LR drift')


def check_checkpoint(ck, binding, *, resumable=False, finite=False, cuda=True,
                     inventory=None, inspect_optimizer=True):
    if inventory is None:
        inventory = read(HERE / 'inventory.json')['last2']
    step = ck['global_step']
    require(type(step) is int and 0 < step <= STEPS, 'Invalid completed update count')
    extra = ck[BINDING_KEY]
    require(extra['inputs'] == binding, 'Checkpoint source/recipe/input binding mismatch')
    rng = extra['rng']
    require(set(rng) == {'python', 'numpy', 'torch', 'cuda'} and rng['torch'].dtype == torch.uint8
            and len(rng['cuda']) == int(cuda) and all(t.dtype == torch.uint8 for t in rng['cuda']),
            'Checkpoint RNG missing or unexpected topology')
    meta = ck['xr1_motion_compact']
    init = dict(initialization='released_pretrained_only', pretrained_sha256=binding['base_sha256'],
                language_sha256=binding['language_sha256'], last_n=2,
                trainable_tensor_count=len(inventory['rows']),
                trainable_parameter_count=sum(r['elements'] for r in inventory['rows'].values()),
                selected_keys_sha256=inventory['selected_keys_sha256'])
    require(meta == dict(schema='xr1-motion-compact-lightning-v1', initialization=init,
                         experiment_config_sha256=binding['motion_config_sha256'],
                         routing_sha256=inventory['routing']['sha256'],
                         selected_keys_sha256=inventory['selected_keys_sha256'],
                         optimizer_kind='hybrid_muon'), 'Historical compact metadata mismatch')
    require(ck['xr1_motion_replay_contract'] == REPLAY, 'Replay contract mismatch')
    validate_cursor(ck['xr1_motion_replay'], REPLAY, checkpoint_step=step, resumable=resumable)
    check_masters(ck['state_dict'], inventory, finite=finite)
    require(len(ck['optimizer_states']) == len(ck['lr_schedulers']) == 1
            and 'fit_loop' in ck['loops'], 'Incomplete Lightning full-state checkpoint')
    if cuda:
        check_committed_loop(ck, resumable=resumable)
    scheduler_state(ck['lr_schedulers'][0], step)
    if inspect_optimizer:
        check_optimizer(ck['optimizer_states'][0], step, inventory=inventory, finite=finite)
    return step
