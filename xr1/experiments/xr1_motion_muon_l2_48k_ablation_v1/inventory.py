"""Compare the historical freeze/routing code against released tensor metadata."""
import argparse
import re

import torch

from contract import AUX, BASE_SHA, GROUPS, HERE, read, require, verify_bytes, write
from mibot.utils.doosan_fresh_optimizer import route_last_n

STACKS = {'vlm.model.visual.blocks': 24, 'vlm.model.language_model.layers': 36, 'dit.layers': 36}
INTERFACES = ('state_projector', 'action_projector', 'action_output_layer',
              't_embedder', 't_projector', 'sink')
LAST1 = ('b628108cb91afc9eb570235952f9cdf670bdc73f6135e0c146f44f7b69f4a134',
         '6d9a2375435b6c7f175cc03dfd6971cb13de081fba2b2c06d830e37457891ecf')


def expected_scope(n):
    return tuple(path + '.' + str(i) for path, end in STACKS.items()
                 for i in range(end - n, end)) + INTERFACES


def key_hash(keys):
    import hashlib
    return hashlib.sha256('\n'.join(sorted(keys)).encode()).hexdigest()


def from_parameters(named, n):
    named = list(named)
    groups, routing = route_last_n(named, last_n=n)
    by_id = {id(p): name for name, p in named}
    by_group = {group: [by_id[id(p)] for p in groups[group]] for group in GROUPS}
    group_names = {name: group for group in GROUPS for name in by_group[group]}
    rows = {name: dict(shape=list(p.shape), elements=p.numel(), group=group_names[name])
            for name, p in named if p.requires_grad}
    return dict(rows=rows, group_order=by_group, selected_keys_sha256=key_hash(rows), routing=routing)


def check_model(runner):
    actual = from_parameters(runner.named_parameters(), 2)
    expected = read(HERE / 'inventory.json')['last2']
    require(actual == expected, 'Runtime XR-1 selected inventory, shape, or optimizer order drift')
    for name, param in runner.named_parameters():
        if not param.requires_grad:
            require(param.dtype == torch.bfloat16 and param.grad is None, f'Frozen tensor drift: {name}')
    for name in AUX:
        require(all(not p.requires_grad for p in getattr(runner.model, name).parameters()),
                f'Auxiliary head must be frozen: {name}')
    return actual


def model_from_metadata(module, *, materialize=()):
    root = torch.nn.Module()
    for name, tensor in module.items():
        parts = name.split('.')
        # All parameter names in the selected towers/interfaces end in weight/bias
        # except the standalone DiT modulation table. Other floating metadata is
        # included to exercise the initial freeze pass.
        if not tensor.is_floating_point():
            continue
        if name in materialize:
            tensor = torch.empty(tensor.shape, dtype=torch.float32)
        parent = root
        for part in parts[:-1]:
            if part not in parent._modules:
                parent.add_module(part, torch.nn.Module())
            parent = parent._modules[part]
        parent.register_parameter(parts[-1], torch.nn.Parameter(tensor))
    for path in STACKS:
        parent_path, _, name = ('model.' + path).rpartition('.')
        parent = root.get_submodule(parent_path)
        blocks = getattr(parent, name)
        setattr(parent, name, torch.nn.ModuleList(blocks._modules[str(i)] for i in range(STACKS[path])))
    return root


def derive(base):
    from mibot.utils.doosan_last_n import apply_last_n_policy

    module = torch.load(base, map_location='meta', mmap=True, weights_only=False)['module']
    root = model_from_metadata(module)
    result = {}
    for n, counts in ((1, (45, 141255168)), (2, (79, 271570944))):
        scope = expected_scope(n)
        independent = {}
        for name, value in module.items():
            matching = [prefix for prefix in scope if name.startswith('model.' + prefix + '.')]
            if matching:
                block = matching[0] not in INTERFACES
                no_decay = value.ndim < 2 or re.search('bias|norm|ln|rotary_emb|adaln', name.lower())
                independent[name] = dict(shape=list(value.shape), elements=value.numel(),
                                         group=GROUPS[0] if block and value.ndim == 2 else
                                         GROUPS[2] if no_decay else GROUPS[1])
        report = apply_last_n_policy(root.model, n)
        require((report['trainable_tensors'], report['trainable_parameters']) == counts,
                f'Last{n} count differs from the original policy')
        for p in root.parameters():
            p.data = p.detach().to(dtype=torch.float32 if p.requires_grad else torch.bfloat16)
        actual = from_parameters(root.named_parameters(), n)
        require(actual['rows'] == independent, f'Last{n} independent inventory comparison failed')
        from hashlib import sha256
        import json
        ordered = sorted((name, row['group'], row['shape']) for name, row in independent.items())
        require(sha256(json.dumps(ordered, separators=(',', ':')).encode()).hexdigest()
                == actual['routing']['sha256'], 'Independent routing digest differs')
        result[f'last{n}'] = actual
    first = result['last1']
    require((first['selected_keys_sha256'], first['routing']['sha256']) == LAST1, 'Last1 digest regression')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base')
    parser.add_argument('--generate', action='store_true')
    args = parser.parse_args()
    verify_bytes(args.base, BASE_SHA)
    actual = derive(args.base)
    path = HERE / 'inventory.json'
    if args.generate:
        write(path, actual)
    require(read(path) == actual, 'Released metadata inventory regression')
    for name, row in actual.items():
        print(name, row['selected_keys_sha256'], row['routing'], flush=True)
