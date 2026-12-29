"""Native-only compact masters, Hybrid Muon state, and completed-update cursor."""
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from contract import HERE, RECIPE, read, require, sha
from model import GROUPS, lr_factor

SCHEMA = 'xr1-native-motion6-compact-v3'


def rng_state():
    import random

    kind, values, *tail = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, values.tolist(), *tail),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    import random

    random.setstate(state['python'])
    kind, values, *tail = state['numpy']
    np.random.set_state((kind, np.array(values, dtype=np.uint32), *tail))
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def finite(tensors):
    return all(bool(torch.isfinite(t).all()) for t in tensors)


def check_optimizer(state, step, *, inventory=None, check_finite=False):
    inventory = inventory or read(HERE / 'inventory.json')
    recipe = RECIPE['optimizer']
    groups = state['param_groups']
    require(len(groups) == len(GROUPS), 'Missing Hybrid Muon routes')
    slots = state['state']
    seen = set()
    for name, group in zip(GROUPS, groups, strict=True):
        muon = name == GROUPS[0]
        peak = recipe['muon_lr'] if muon else recipe['adamw_lr']
        expected = dict(group_name=name, use_muon=muon, initial_lr=peak, weight_decouple=True,
                        weight_decay=0.0 if name == GROUPS[2] else recipe['weight_decay'])
        require(all(group.get(k) == v for k, v in expected.items())
                and group.get('step', 0) == step
                and math.isclose(group['lr'], peak * lr_factor(step), rel_tol=1e-12, abs_tol=0),
                f'Hybrid Muon group or LR differs: {name}')
        if muon:
            expected = {k: recipe[k] for k in ('momentum', 'nesterov', 'ns_steps', 'ns_method',
                                               'use_adjusted_lr', 'ns_coeffs', 'ns_reset_steps')}
            require(all(group[k] == v for k, v in expected.items() if not isinstance(v, list))
                    and [list(row) for row in group['ns_coeffs']] == expected['ns_coeffs']
                    and list(group['ns_reset_steps']) == expected['ns_reset_steps'], 'Muon settings differ')
        else:
            require(list(group['betas']) == recipe['betas'] and group['eps'] == recipe['eps'], 'AdamW drift')
        for idx, parameter in zip(group['params'], inventory['group_order'][name], strict=True):
            require(idx == len(seen), 'Optimizer slot order differs')
            seen.add(idx)
            if step:
                fields = slots[idx]
                keys = {'momentum_buffer'} if muon else {'exp_avg', 'exp_avg_sq'}
                require(set(fields) == keys and all(
                    value.dtype == torch.float32 and list(value.shape) == inventory['rows'][parameter]['shape']
                    for value in fields.values()), f'Invalid optimizer slots for {parameter}')
                if check_finite:
                    require(finite(fields.values()), f'Nonfinite optimizer slot {parameter}')
    require(set(slots) == (seen if step else set()), 'Unexpected optimizer slots')


def payload(wrapper, optimizer, scheduler, binding, step):
    return dict(schema=SCHEMA, binding=binding, step=step, sample_cursor=step * RECIPE['batch'],
                masters={name: p.detach() for name, p in wrapper.named_parameters() if p.requires_grad},
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng_state())


def validate(ck, binding, *, check_finite=False, optimizer=True, inventory=None):
    require(set(ck) == {'schema', 'binding', 'step', 'sample_cursor', 'masters', 'optimizer', 'scheduler', 'rng'}
            and ck['schema'] == SCHEMA and ck['binding'] == binding, 'Native checkpoint binding differs')
    step = ck['step']
    require(type(step) is int and 1 <= step <= RECIPE['steps']
            and ck['sample_cursor'] == step * RECIPE['batch'], 'Native completed update cursor differs')
    rows = (inventory or read(HERE / 'inventory.json'))['rows']
    masters = ck['masters']
    require(set(masters) == set(rows), 'Checkpoint trainable keys differ')
    for name, p in masters.items():
        require(p.dtype == torch.float32 and list(p.shape) == rows[name]['shape'], f'Bad master {name}')
    if check_finite:
        require(finite(masters.values()), 'Nonfinite saved masters')
    sched = ck['scheduler']
    require(sched['last_epoch'] == step and sched['_step_count'] == step + 1
            and all(math.isclose(a, b * lr_factor(step), rel_tol=1e-12) for a, b in
                    zip(sched['_last_lr'], sched['base_lrs'], strict=True))
            and sched['base_lrs'] == [RECIPE['optimizer']['muon_lr']] + [RECIPE['optimizer']['adamw_lr']] * 2,
            'Scheduler state differs from completed update')
    rng = ck['rng']
    require(set(rng) == {'python', 'numpy', 'cpu', 'cuda'}
            and rng['cpu'].dtype == torch.uint8 and rng['cpu'].ndim == 1
            and all(t.dtype == torch.uint8 and t.ndim == 1 for t in rng['cuda']),
            'Checkpoint RNG state missing')
    if optimizer:
        check_optimizer(ck['optimizer'], step, inventory=inventory, check_finite=check_finite)
    return step


@torch.no_grad()
def restore_masters(wrapper, ck):
    named = dict(wrapper.named_parameters())
    for name, p in ck['masters'].items():
        named[name].copy_(p)
        require(torch.equal(named[name].cpu(), p.cpu()), f'Inexact master restore {name}')


def load(path):
    return torch.load(path, map_location='cpu', mmap=True, weights_only=True)


def save(path, ck, *, inventory=None):
    validate(ck, ck['binding'], inventory=inventory)
    fd, temp = tempfile.mkstemp(prefix='.native-checkpoint-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(ck, stream)
            stream.flush()
            os.fsync(stream.fileno())
        recovered = load(temp)
        validate(recovered, ck['binding'], inventory=inventory)
        del recovered
        checksum = sha(temp)
        os.link(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(temp).unlink()
    return checksum
