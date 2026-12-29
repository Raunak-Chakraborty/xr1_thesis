"""Executable checks around the actual historical XR-1 objective."""
from types import SimpleNamespace

import torch

from checkpoint import finite
from contract import RECIPE, require
from model import BLOCKS, INTERFACES


def objective_fixture(batch):
    from mibot.models.VLA.XR1 import xr1

    action = batch['action']
    mask = batch['action_mask'].bool()
    b = len(action)
    require(action.shape == (b, 30, 60), 'Bad objective fixture packing')
    require(mask[:, -1, 0].any() and (~mask[:, -1, 0]).any(), 'Fixture needs short and full windows')
    repeat = RECIPE['training_repeat']
    helper = SimpleNamespace(freq_excluded_dims=[17, 18, 19], n_choices=5,
                             training=True, training_repeat=repeat)
    generator = torch.Generator().manual_seed(578)
    target = xr1._repeat(helper, action)
    active = xr1._repeat(helper, mask)
    torch.testing.assert_close(target.reshape(b, repeat, 30, 60), action[:, None].expand(-1, repeat, -1, -1))
    pred = torch.randn(target.shape, generator=generator, requires_grad=True)
    mse, freq = xr1.compute_flow_loss(helper, pred, target, active, torch.ones_like(pred))
    fmse, = torch.autograd.grad(mse, pred, retain_graph=True)
    ffreq, = torch.autograd.grad(freq, pred)
    require(not fmse[~active].count_nonzero() and not ffreq[~active].count_nonzero()
            and not ffreq[~active[:, -1, 0]].count_nonzero()
            and fmse[active].count_nonzero() and ffreq[active].count_nonzero(), 'Flow mask gradient differs')
    shifted = pred.detach().masked_fill(~active, 50)
    for old, new in zip((mse, freq), xr1.compute_flow_loss(
            helper, shifted, target, active, torch.ones_like(shifted)), strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    partial = ~active[:, -1, 0]
    _, only_partial = xr1.compute_flow_loss(helper, pred[partial], target[partial], active[partial],
                                           torch.ones_like(pred[partial]))
    partial_grad, = torch.autograd.grad(only_partial, pred)
    require(only_partial == 0 and not partial_grad.count_nonzero(), 'Partial-only FFT must have zero gradient')
    target = batch['vlm_action_target']
    choice_mask = batch['vlm_action_mask'].bool()
    choice = torch.randn(len(target), 300, generator=generator, requires_grad=True)
    score = torch.randn(b, 5, generator=generator, requires_grad=True)
    lc, ls = xr1.compute_choice_loss(helper, choice, score, target, choice_mask,
                                    batch['vlm_action_actual_length'])
    gc, = torch.autograd.grad(lc, choice)
    gs, detached = torch.autograd.grad(ls, (score, choice), allow_unused=True)
    valid = choice_mask[:, None, :].expand(-1, 5, -1)
    start = 0
    expected_choice, expected_score, winners = [], [], []
    for index, length in enumerate(batch['vlm_action_actual_length'].tolist()):
        end = start + length
        errors = (choice.detach()[start:end].reshape(length, 5, 60)[:, :, :6]
                  - target[start:end, None, :6]).abs().mean(dim=(0, 2))
        winner = int(errors.argmin())
        winners.append(winner)
        expected_choice.append(errors[winner])
        expected_score.append((score.detach()[index] - errors).square().mean())
        candidate_grads = gc[start:end].reshape(length, 5, 60)
        require(candidate_grads[:, winner].count_nonzero() and
                not candidate_grads[:, [i for i in range(5) if i != winner]].count_nonzero(),
                'Choice gradient did not select only the minimum-error candidate')
        start = end
    torch.testing.assert_close(lc, torch.stack(expected_choice).mean())
    torch.testing.assert_close(ls, torch.stack(expected_score).mean())
    require(not gc.reshape(-1, 5, 60)[~valid].count_nonzero()
            and gc.count_nonzero() and gs.count_nonzero() and detached is None
            and finite((mse, freq, lc, ls)), 'Choice or score mask/gradient differs')
    return dict(batch=b, repeat_batch=b * repeat, short_windows=int((~mask[:, -1, 0]).sum()),
                flow_mse=float(mse.detach()), frequency=float(freq.detach()),
                choice=float(lc.detach()), score=float(ls.detach()), winning_candidates=winners,
                partial_only_fft_zero=True, detached_score_target=True)


def _record_outputs(model, hooked):
    def retain(name):
        def hook(_module, _args, output):
            output.retain_grad()
            hooked[name] = output
        return hook

    return [getattr(model, name).register_forward_hook(retain(name))
            for name in ('action_output_layer', 'action_projector_choice', 'score_projector_choice')]


def _check_outputs(hooked, mask, choice_mask, *, flow, choice, score):
    for name, valid, active in (
        ('action_output_layer', mask, flow),
        ('action_projector_choice', choice_mask[:, None, :].expand(-1, 5, -1), choice),
        ('score_projector_choice', None, score),
    ):
        grad = hooked[name].grad
        require((grad is not None and bool(grad.count_nonzero())) == active, f'Wrong gradient into {name}')
        if active and valid is not None:
            require(not grad.reshape_as(valid)[~valid].count_nonzero(), f'Masked gradient into {name}')


def _forward(wrapper, batch, device):
    with torch.autocast(device, dtype=torch.bfloat16):
        output = wrapper.model(dict(batch), return_loss=True)
    require(finite(output.values()), 'Nonfinite native objective')
    weights = RECIPE['objective']
    torch.testing.assert_close(output['loss'], weights['flow_mse'] * output['loss_mse']
                               + weights['frequency'] * output['loss_freq']
                               + weights['choice'] * output['loss_l1']
                               + weights['score'] * output['loss_score'], rtol=0, atol=0)
    return output


def component_gradients(wrapper, batch, progress, *, blocks=BLOCKS, interfaces=INTERFACES):
    """Measure one weighted component at a time, retaining only scalar parameter norms."""
    import math

    mask = batch['action_mask'].bool().repeat_interleave(RECIPE['training_repeat'], 0)
    choice_mask = batch['vlm_action_mask'].bool()
    require(mask[:, -1, 0].all(), 'Real frequency gradient needs a full window')
    wrapper.zero_grad(set_to_none=True)
    hooked, norms, result = {}, {}, {}
    hooks = _record_outputs(wrapper.model, hooked)

    def measure(name):
        def collect(param):
            grad = param.grad
            require(grad.dtype == torch.float32, f'Non-FP32 gradient at {name}')
            norm = float(torch.linalg.vector_norm(grad))
            require(math.isfinite(norm), f'Nonfinite gradient at {name}')
            if name in ('model.state_projector.layers.0.weight', 'model.state_projector_choice.layers.0.weight'):
                require(not grad[:, 6].count_nonzero() and not grad[:, 8:].count_nonzero(), f'Inactive state at {name}')
            if name == 'model.action_projector.layers.0.weight':
                require(not grad[:, 6:].count_nonzero(), f'Inactive action at {name}')
            if name == 'model.action_output_layer.layers.2.weight':
                require(not grad[6:].count_nonzero(), f'Inactive output at {name}')
            if name == 'model.action_projector_choice.1.layers.0.weight':
                require(not grad.reshape(5, 60, -1)[:, 6:].count_nonzero(), f'Inactive choice at {name}')
            norms[name] = norm
            param.grad = None
        return collect

    selected = {name: p for name, p in wrapper.named_parameters() if p.requires_grad}
    components = dict(flow_mse='loss_mse', frequency='loss_freq', choice='loss_l1', score='loss_score')
    try:
        hooks.extend(param.register_post_accumulate_grad_hook(measure(name)) for name, param in selected.items())
        output = _forward(wrapper, batch, 'cpu')
        for component, key in components.items():
            flow = component in ('flow_mse', 'frequency')
            auxiliary = ('state_projector_choice', 'action_projector_choice' if component == 'choice'
                         else 'score_projector_choice')
            weighted = RECIPE['objective'][component] * output[key]
            weighted.backward(retain_graph=component != 'score')
            _check_outputs(hooked, mask, choice_mask, flow=flow, choice=component == 'choice',
                           score=component == 'score')
            by_module = {}
            for root in blocks + interfaces:
                values = {name: norms.get(name) for name in selected if name.startswith(root)}
                require(values, f'No selected parameters at {root}')
                norm = math.sqrt(sum((value or 0.) ** 2 for value in values.values()))
                if root in blocks:
                    expected = '.dit.' not in root or flow
                else:
                    interface = root.removeprefix('model.').rstrip('.')
                    expected = not interface.endswith('_choice') if flow else interface in auxiliary
                require((norm > 0) == expected, f'Unexpected {component} gradient at {root}: {norm}')
                by_module[root.removeprefix('model.').rstrip('.')] = dict(
                    norm=norm, connected_tensors=sum(value is not None for value in values.values()), tensors=values)
            final_vlm = blocks[3]
            if flow:
                routes = ('input_layernorm.', 'self_attn.k_proj.', 'self_attn.k_norm.', 'self_attn.v_proj.')
                for route in routes:
                    require(any(name.startswith(final_vlm + route) and norm > 0 for name, norm in norms.items()),
                            f'Missing {component} gradient at {final_vlm}{route}')
                for name, norm in norms.items():
                    if name.startswith(final_vlm) and not name.removeprefix(final_vlm).startswith(routes):
                        require(norm == 0., f'Flow gradient reached a downstream final VLM parameter: {name}')
            result[component] = dict(weight=RECIPE['objective'][component], weighted_loss=float(weighted.detach()),
                                     norm=math.sqrt(sum(v * v for v in norms.values())), modules=by_module)
            require(all(p.grad is None for p in wrapper.parameters()), 'Component gradients retained')
            for tensor in hooked.values():
                tensor.grad = None
            norms.clear()
            progress(component)
    finally:
        for hook in hooks:
            hook.remove()
        wrapper.zero_grad(set_to_none=True)
    return result


def update(wrapper, optimizer, scheduler, batch, device, *, gate=False, probe=False):
    from data import to_device

    batch = to_device(batch, device)
    mask = batch['action_mask'].bool().repeat_interleave(RECIPE['training_repeat'], 0)
    choice_mask = batch['vlm_action_mask'].bool()
    hooked = {}
    hooks = _record_outputs(wrapper.model, hooked) if probe else []
    optimizer.zero_grad(set_to_none=True)
    try:
        output = _forward(wrapper, batch, device)
        output['loss'].backward()
        named = dict(wrapper.named_parameters())
        active = {n: p for n, p in named.items() if p.requires_grad}
        require(all(p.grad is None for n, p in named.items() if n not in active), 'Unexpected frozen gradient')
        if gate:
            require(all(p.grad is not None and p.grad.dtype == torch.float32 for p in active.values())
                    and finite(p.grad for p in active.values()), 'Missing or nonfinite FP32 gradient')
        if probe:
            _check_outputs(hooked, mask, choice_mask, flow=True, choice=True, score=True)
            if not mask[:, -1, 0].any():
                require(output['loss_freq'] == 0, 'Partial actual window contributed to FFT')
            for root in BLOCKS + INTERFACES:
                require(any(p.grad.count_nonzero() for n, p in active.items() if n.startswith(root)),
                        f'Full-model gradient disconnected at {root}')
        norm = torch.nn.utils.clip_grad_norm_(list(active.values()), RECIPE['clip_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
    finally:
        for hook in hooks:
            hook.remove()
    return {key: float(loss.detach()) for key, loss in output.items()} | {'grad_norm_preclip': float(norm)}
