"""Released initialization, exact native scope, and historical Hybrid Muon."""
import argparse
import importlib.metadata
import re

import torch

from contract import HERE, RECIPE, digest, read, require, verify, write

GROUPS = ('muon_hidden_matrix', 'adamw_decay', 'adamw_no_decay')
BLOCKS = tuple('model.' + path + '.' for path in RECIPE['scope']['blocks'])
INTERFACES = tuple('model.' + path + '.' for path in RECIPE['scope']['interfaces'])


def selected(name):
    return name.startswith(BLOCKS + INTERFACES)


def inventory(named):
    rows = {}
    groups = {name: [] for name in GROUPS}
    for name in sorted(named):
        if not selected(name):
            continue
        p = named[name]
        if name.startswith(BLOCKS) and p.ndim == 2:
            group = GROUPS[0]
        elif p.ndim < 2 or re.search('bias|norm|ln|rotary_emb|adaln', name.lower()):
            group = GROUPS[2]
        else:
            group = GROUPS[1]
        rows[name] = dict(shape=list(p.shape), elements=p.numel(), group=group)
        groups[group].append(name)
    require(all(any(n.startswith(prefix) for n in rows) for prefix in BLOCKS + INTERFACES)
            and all(groups.values()), 'Incomplete native selected scope or route')
    return dict(rows=rows, group_order=groups,
                routing_sha256=digest([[name, row['group'], row['shape']] for name, row in rows.items()]),
                total_tensors=len(rows), total_elements=sum(row['elements'] for row in rows.values()))


def check_model(wrapper):
    named = dict(wrapper.named_parameters(remove_duplicate=False))
    expected = read(HERE / 'inventory.json')
    require(inventory(named) == expected, 'Released native scope or tensor shape differs')
    require(len({id(named[n]) for n in expected['rows']}) == len(expected['rows']),
            'Selected parameter aliases would duplicate updates')
    for name, p in named.items():
        enabled = name in expected['rows']
        require(p.requires_grad == enabled and p.dtype == (torch.float32 if enabled else torch.bfloat16)
                and (enabled or p.grad is None), f'Frozen/selected parameter drift {name}')
    return expected


def build(base, device, *, verify_hash=True):
    from mibot.models.VLA.XR1 import xr1
    from mibot.utils.doosan_native_conditioning import FLOW_CONDITIONING
    from transformers import __version__ as transformers_version

    require(RECIPE['conditioning_contract'] == FLOW_CONDITIONING, 'Native VLM flow conditioning contract differs')
    require(transformers_version == RECIPE['conditioning_transformers'], 'Row SDPA Transformers version differs')
    if verify_hash:
        verify(base, RECIPE['base_sha256'])
    wrapper = torch.nn.Module()
    wrapper.model = xr1(**RECIPE['architecture'], action_contract=RECIPE['action_contract'])
    released = torch.load(base, map_location='cpu', mmap=True, weights_only=True)
    wrapper.load_state_dict(released['module'], strict=True)
    del released
    stacks = wrapper.model
    require((len(stacks.vlm.model.visual.blocks), len(stacks.vlm.model.language_model.layers),
             len(stacks.dit.layers)) == (24, 36, 36), 'Released stack lengths differ')
    require(stacks.training_repeat == 4 and stacks.num_steps == 5 and stacks.action_shape == (30, 60)
            and stacks.n_choices == 5, 'Native runtime solver, repeat, choices or shapes drifted')
    with torch.no_grad():
        for name, p in wrapper.named_parameters():
            trainable = selected(name)
            p.requires_grad_(trainable)
            if trainable:
                p.data = p.detach().float().contiguous()
    check_model(wrapper)
    return wrapper.to(device)


def optimizer_for(groups):
    from pytorch_optimizer import Muon

    opt = RECIPE['optimizer']
    require(importlib.metadata.version('pytorch-optimizer') == opt['backend'], 'Hybrid Muon version differs')
    specs = []
    for group in GROUPS:
        use_muon = group == GROUPS[0]
        specs.append(dict(params=groups[group], group_name=group, use_muon=use_muon,
                          lr=opt['muon_lr'] if use_muon else opt['adamw_lr'],
                          weight_decay=0.0 if group == GROUPS[2] else opt['weight_decay']))
    return Muon(specs, lr=opt['muon_lr'], momentum=opt['momentum'], weight_decay=opt['weight_decay'],
                nesterov=opt['nesterov'], ns_steps=opt['ns_steps'], ns_coeffs=[tuple(row) for row in opt['ns_coeffs']],
                ns_method=opt['ns_method'], ns_reset_steps=tuple(opt['ns_reset_steps']),
                use_adjusted_lr=opt['use_adjusted_lr'], weight_decouple=opt['weight_decouple'],
                adamw_betas=tuple(opt['betas']), adamw_eps=opt['eps'])


def configure_optimizer(wrapper):
    expected = check_model(wrapper)
    named = dict(wrapper.named_parameters())
    return optimizer_for({group: [named[n] for n in expected['group_order'][group]] for group in GROUPS})


def lr_factor(step):
    from mibot.models.runner.doosan_fresh_runner import cosine_factor

    schedule = RECIPE['schedule']
    return cosine_factor(step, schedule['warmup'], RECIPE['steps'], schedule['floor'])


def configure_scheduler(optimizer):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


if __name__ == '__main__':
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('--generate', action='store_true')
    args = parser.parse_args()
    verify(args.base, RECIPE['base_sha256'])
    module = torch.load(args.base, map_location='meta', mmap=True, weights_only=True)['module']
    found = inventory(module)
    path = HERE / 'inventory.json'
    if args.generate:
        write(path, found)
    require(read(path) == found, 'Released metadata differs from native trainable inventory')
    print({k: found[k] for k in ('total_tensors', 'total_elements', 'routing_sha256')}, flush=True)
