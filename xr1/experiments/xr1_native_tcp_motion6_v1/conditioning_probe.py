"""Integrated row, independent explicit dense, and single-sample qualification."""
from contextlib import ExitStack, contextmanager
import math

import numpy as np
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache

from contract import require
from dense_reference import dense_batch, oracle
from inference import pack
from mibot.utils.doosan_native_conditioning import ACTION_START, FLOW_CONDITIONING, check_batch, to_rows


def distance(actual, expected, *, exact=False, compute_dtype=None, record=False, defer=False):
    require(actual.shape == expected.shape, 'Conditioning probe shape differs')
    require(bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()), 'Nonfinite conditioning tensor')
    if exact:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return {'relative_rms': 0.0, 'relative_max': 0.0}
    dtype = expected.dtype
    compute_dtype = dtype if compute_dtype is None else compute_dtype
    actual, expected = actual.float(), expected.float()
    delta = actual - expected
    ref_rms = expected.square().mean().sqrt()
    ref_max = expected.abs().max()
    rms = delta.square().mean().sqrt() / ref_rms.clamp_min(1e-6)
    peak = delta.abs().max() / ref_max.clamp_min(1e-6)
    row = dict(relative_rms=float(rms), relative_max=float(peak), reference_rms=float(ref_rms),
               reference_max=float(ref_max), max_abs=float(delta.abs().max()), dtype=str(dtype),
               compute_dtype=str(compute_dtype))
    # FP32 stays strict. BF16 kernels are shape dependent and rounding grows with
    # depth, so BF16 only rejects gross errors here. Isolation is decided by the
    # bitwise neighbour_swap test, which uses identical shapes.
    fp32 = compute_dtype == torch.float32
    rms_limit, peak_limit = (3e-5, 1e-4) if fp32 else (.05, .10)
    row['within_nominal_bf16'] = None if fp32 else bool(rms <= .02 and peak <= .04)
    require(defer or (record and not fp32) or (rms <= rms_limit and peak <= peak_limit),
            f'Conditioning correspondence differs: {row}')
    return row


def compare_cache(actual, expected, *, exact=False, name='cache', defer=False):
    return [dict(key=distance(k, ref_k, exact=exact, defer=defer),
                 value=distance(v, ref_v, exact=exact, defer=defer))
            for (k, v), (ref_k, ref_v) in zip(actual[name], expected[name], strict=True)]


def combine_inference(batches):
    merged = {key: torch.cat([b[key] for b in batches], dim=dim)
              for key, dim in dict(input_ids=1, position_ids=2, pixel_values=0, image_grid_thw=0,
                                   state=0, action=0, action_mask=0).items()}
    ends = [0]
    for b in batches:
        ends.append(ends[-1] + b['input_ids'].shape[1])
    merged['position_ids'] = merged['position_ids'][1:]
    merged['action_segments'] = torch.tensor(list(zip(ends[:-1], ends[1:])))
    return check_batch(merged, training=False)


def inspect_forward(model, batch, *, dense=False, noise=None, full_cache=False, fp32=False, focal=None):
    """Observe production wrappers, SDPA calls, all layers, DiT and auxiliary indexing."""
    if dense:
        bounds = batch['action_segments'].tolist()
        lengths = [hi - lo for lo, hi in bounds]
        cuts = [hi - lo for lo, hi in batch['action_vlm_condition_segments'].tolist()]
        slices = [(0, lo, hi) for lo, hi in bounds]
    else:
        lengths = batch['native_row_lengths']
        cuts = batch['native_condition_lengths']
        slices = [(row, 0, hi) for row, hi in enumerate(lengths)]
    b = len(lengths)
    indices = range(b) if focal is None else focal
    captures = {i: dict(auxiliary={}) for i in indices}
    repeat = model.training_repeat if model.training else 1
    width = batch['input_ids'].shape[1]
    text_batch = 1 if dense else b
    allowed = None
    if dense and b > 1:
        seq = torch.arange(width)
        sample = torch.bucketize(seq, torch.tensor([end for _, end in bounds]), right=True)
        allowed = ((sample[:, None] == sample[None, :]) & (seq[:, None] >= seq[None, :]))[None, None]
    choices = batch['vlm_action_actual_length'].tolist() if model.training else []
    choice_offsets = [0]
    for count in choices:
        choice_offsets.append(choice_offsets[-1] + count)
    attention_calls = []
    active_text_layer = False
    original_sdpa = torch.nn.functional.scaled_dot_product_attention

    def begin_attention(module, args, kwargs):
        nonlocal active_text_layer
        require(isinstance(kwargs.get('past_key_values'), DynamicCache), 'Expected actual DynamicCache prefill')
        torch.testing.assert_close(kwargs['cache_position'], torch.arange(width))
        active_text_layer = True

    def end_attention(*args):
        nonlocal active_text_layer
        active_text_layer = False

    def sdpa(query, key, value, *args, **kwargs):
        if active_text_layer:
            mask = kwargs['attn_mask']
            causal = kwargs['is_causal']
            require(all(t.shape[0] == text_batch and t.shape[-2] == width for t in (query, key, value)),
                    'Actual language SDPA call shape differs')
            if allowed is None:
                require(mask is None and causal is True, 'Expected mask-free causal row prefill')
            else:
                require(torch.equal(mask, allowed) and causal is False, 'Explicit dense comparator mask differs')
            attention_calls.append(dict(q=list(query.shape), k=list(key.shape), mask_none=mask is None,
                                        is_causal=causal))
        return original_sdpa(query, key, value, *args, **kwargs)

    def vlm_hook(module, args, kwargs, output):
        require((kwargs.get('state_embeds') is not None) == model.training, 'Wrong VLM state input path')
        require(isinstance(output.past_key_values, DynamicCache), 'Expected DynamicCache output')
        if not dense:
            forbidden = {'attention_mask', 'cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k'}
            require(not (forbidden & set(kwargs)), 'Obsolete packing arguments reached row VLM')
        for i, captured in captures.items():
            r, lo, hi = slices[i]
            captured['positions'] = output.position_ids[:, r, lo:lo + cuts[i]].clone()
            if full_cache:
                captured['full_cache'] = [(k[r, :, lo:hi].clone(), v[r, :, lo:hi].clone())
                                          for k, v in output.past_key_values]

    def dit_hook(module, args):
        if 'cache' in next(iter(captures.values())):
            return
        hidden, cache, mask, position_embeds, _ = args
        key_count = max(cuts)
        repeat_cuts = torch.tensor(cuts).repeat_interleave(repeat)
        expected = (torch.arange(key_count) < repeat_cuts[:, None])[:, None, None, :].expand_as(
            mask[..., :key_count])
        require(torch.equal(mask[..., :key_count], expected), 'DiT cache mask or repeat4 association differs')
        for k, v in cache:
            require(k.shape[0] == v.shape[0] == b and k.shape[-2] == v.shape[-2] == key_count,
                    'DiT cache lost sample association or is not trimmed')
        for i, captured in captures.items():
            length = cuts[i]
            row = i * repeat
            for key, value in cache:
                require(not key[i, :, length:].count_nonzero() and not value[i, :, length:].count_nonzero(),
                        'DiT cache has populated invalid positions')
            captured['cache'] = [(k[i, :, :length].clone(), v[i, :, :length].clone()) for k, v in cache]
            captured['direct_state'] = hidden[row, 1].clone()
            captured['dit_rope'] = [t[row].clone() for t in position_embeds]
            captured['attention'] = attention_calls

    def aux_hook(name):
        def collect(module, args, output):
            require(model.training, 'Auxiliary VLM module ran during inference')
            require(len(output) == (sum(choices) if name == 'choice' else b), 'Auxiliary token count differs')
            for i, captured in captures.items():
                lo, hi = choice_offsets[i:i + 2] if name == 'choice' else (i, i + 1)
                captured['auxiliary'][name] = output[lo:hi].clone()
        return collect

    def flow_hook(module, args, output):
        if model.training:
            for i, captured in captures.items():
                captured['flow'] = output[i * repeat:(i + 1) * repeat].clone()

    # Supply identical per-sample draws in all layouts while retaining four
    # distinct repeats. The untouched model still does its own flow math.
    one_noise = torch.randn((repeat, 30, 60), generator=torch.Generator().manual_seed(712))
    def fixed_noise(action):
        return one_noise.to(action).repeat(b, 1, 1)

    with ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        stack.enter_context(torch.autocast('cpu', dtype=torch.bfloat16, enabled=not fp32))
        stack.enter_context(patch.object(torch.nn.functional, 'scaled_dot_product_attention', sdpa))
        if dense:
            stack.enter_context(oracle(model))
            batch = dense_batch(batch)
        for layer in model.vlm.model.language_model.layers:
            stack.callback(layer.self_attn.register_forward_pre_hook(begin_attention, with_kwargs=True).remove)
            stack.callback(layer.self_attn.register_forward_hook(end_attention).remove)
        stack.callback(model.vlm.register_forward_hook(vlm_hook, with_kwargs=True).remove)
        stack.callback(model.dit.register_forward_pre_hook(dit_hook).remove)
        stack.callback(model.action_output_layer.register_forward_hook(flow_hook).remove)
        for name, module in (('state', model.state_projector_choice),
                             ('choice', model.action_projector_choice), ('score', model.score_projector_choice)):
            stack.callback(module.register_forward_hook(aux_hook(name)).remove)
        if model.training:
            stack.enter_context(patch.object(torch, 'randn_like', fixed_noise))
            stack.enter_context(patch.object(model, 'beta', SimpleNamespace(
                sample=lambda shape: torch.linspace(.2, .8, repeat).repeat(b))))
        # CPU qualification uses the actual wrapped forward. FP32 fixtures can
        # bypass the autocast wrapper and supply a FP32 time embedder.
        forward = model.forward if not fp32 else model.forward.__wrapped__.__get__(model)
        result = forward(dict(batch), return_loss=model.training, inference_noise=noise)
        if model.training:
            losses = result
        else:
            require(not result[~batch['action_mask'].bool()].count_nonzero(), 'Inactive inference channels changed')
            for i in indices:
                captures[i]['flow'] = result[i]
    require(len(attention_calls) == len(model.vlm.model.language_model.layers), 'Missing language SDPA calls')
    return captures, losses if model.training else None


def compare_sample(candidate, reference, *, full_cache=False, defer=False):
    torch.testing.assert_close(candidate['positions'], reference['positions'], rtol=0, atol=0)
    for actual, expected in zip(candidate['dit_rope'], reference['dit_rope'], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The FP32 sink promotes the DiT input, but its values are computed in BF16.
    computed = candidate['flow'].dtype
    result = dict(layers=compare_cache(candidate, reference, defer=defer),
                  flow=distance(candidate['flow'], reference['flow'], record=True, defer=defer),
                  direct_state=distance(candidate['direct_state'], reference['direct_state'],
                                        compute_dtype=computed, defer=defer),
                  auxiliary={k: distance(v, reference['auxiliary'][k], record=True, defer=defer)
                             for k, v in candidate['auxiliary'].items()})
    if full_cache:
        result['full_layers'] = compare_cache(candidate, reference, name='full_cache', defer=defer)
    return result


def neighbour_swap(model, batch, actual, **extra):
    """Change every neighbour input at identical shapes. The focal row must stay bitwise equal."""
    patches = batch['image_grid_thw'].prod(-1).view(-1, 2).sum(-1).tolist()
    for focal in range(len(patches)):
        other = torch.arange(len(patches)) != focal
        pixels = torch.cat([x if i == focal else x.flip(0) for i, x in
                            enumerate(batch['pixel_values'].split(patches))])
        state, action = batch['state'].clone(), batch['action'].clone()
        state[other, :, :6] *= -.7
        action[other] *= -1.3
        found, _ = inspect_forward(model, dict(batch, pixel_values=pixels, state=state, action=action),
                                   full_cache=True, **extra)
        for name in ('cache', 'full_cache'):
            compare_cache(found[focal], actual[focal], exact=True, name=name)
        distance(found[focal]['flow'], actual[focal]['flow'], exact=True)
        for name, value in found[focal]['auxiliary'].items():
            distance(value, actual[focal]['auxiliary'][name], exact=True)
        require(all(not torch.equal(found[i]['flow'], actual[i]['flow']) and
                    not torch.equal(found[i]['cache'][0][1], actual[i]['cache'][0][1])
                    for i in range(len(patches)) if i != focal), 'Neighbour intervention had no effect')


def qualify_conditioning(model, collator, samples, observations, stats, *, fp32=False, defer_numeric=False):
    """Memory-bounded B3 released-weight comparisons, including dense reference."""
    if len(samples) != 3:
        raise ValueError('Released conditioning probe needs three actual samples')
    packed_solo = [collator.packed([s]) for s in samples]
    packed_all = collator.packed(samples)
    rows = to_rows(packed_all)
    require(len(set(rows['native_row_lengths'])) == 3, 'Released conditioning probe needs unequal full lengths')
    offline = [pack(collator, s['messages'][:2], obs, stats, rows=False)
               for s, obs in zip(samples, observations, strict=True)]
    noise = torch.randn((1, 30, 60), generator=torch.Generator().manual_seed(483))
    comparisons = {}
    attention = {}
    train_infer = []
    baseline = {}
    inference_motion = {}
    for mode, solos, packed in (('train', packed_solo, packed_all), ('infer', offline, combine_inference(offline))):
        training = mode == 'train'
        model.train(training)
        if defer_numeric:
            print('NATIVE_CPU_CONDITIONING', 'fp32' if fp32 else 'mixed_bf16', mode, flush=True)
        extra = {'fp32': fp32} if training else {'fp32': fp32, 'noise': noise.expand(3, -1, -1)}
        actual, losses = inspect_forward(model, to_rows(packed), full_cache=True, **extra)
        neighbour_swap(model, to_rows(packed), actual, **extra)
        reference, dense_losses = inspect_forward(model, packed, dense=True, full_cache=True, **extra)
        attention[mode] = actual[0]['attention']
        compared = {}
        for i, placement in enumerate(('first', 'middle', 'last')):
            single, _ = inspect_forward(model, to_rows(solos[i]), full_cache=True, fp32=fp32,
                                        **({} if training else {'noise': noise}))
            compared[placement] = dict(row_alone=compare_sample(actual[i], single[0], full_cache=True, defer=defer_numeric),
                                       row_dense=compare_sample(actual[i], reference[i], full_cache=True, defer=defer_numeric))
            if not training and defer_numeric:
                from inference import decode, physical_metrics
                def motion(item):
                    fields = decode(item['flow'].float().numpy(), observations[i], stats)
                    return np.column_stack((fields['delta_tcp_pos'], fields['delta_tcp_rotvec']))
                paths = dict(row=motion(actual[i]), solo=motion(single[0]), dense=motion(reference[i]))
                compared[placement]['physical'] = {name: physical_metrics(paths['row'], paths[name])
                                                   for name in ('solo', 'dense')}
                inference_motion[placement] = {name: path.tolist() for name, path in paths.items()}
            if i == 0:
                baseline[mode] = single[0]
        if training:
            compared['losses'] = {k: distance(v, dense_losses[k],
                                             compute_dtype=torch.float32 if fp32 else torch.bfloat16,
                                             defer=defer_numeric) for k, v in losses.items()}
        comparisons[mode] = compared
        del actual, reference, single

    for i, (tr, inf) in enumerate(zip(packed_solo, offline, strict=True)):
        end = rows['native_condition_lengths'][i]
        for key in ('input_ids', 'position_ids'):
            torch.testing.assert_close(tr[key][..., :end], inf[key], rtol=0, atol=0)
        for key in ('state', 'pixel_values', 'image_grid_thw'):
            torch.testing.assert_close(tr[key], inf[key], rtol=0, atol=0)
        train_infer.append(end)
    training, inferred = baseline['train'], baseline['infer']
    torch.testing.assert_close(training['positions'], inferred['positions'], rtol=0, atol=0)
    for a, b in zip(training['dit_rope'], inferred['dit_rope'], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    correspondence = compare_cache(training, inferred, defer=defer_numeric)

    changed_obs = replace(observations[0], joints_rad=tuple(x + .4 for x in observations[0].joints_rad),
                          gripper=1. - observations[0].gripper)
    changed = pack(collator, samples[0]['messages'][:2], changed_obs, stats)
    inferred_state, _ = inspect_forward(model, changed, noise=noise, fp32=fp32)
    compare_cache(inferred_state[0], inferred, exact=True)
    require(not torch.equal(inferred_state[0]['direct_state'], inferred['direct_state'])
            and not torch.equal(inferred_state[0]['flow'], inferred['flow']), 'DiT lost its direct state pathway')

    model.train()
    train_batch = to_rows(packed_solo[0])
    other_state, _ = inspect_forward(model, train_batch | {'state': changed['state']}, fp32=fp32)
    compare_cache(other_state[0], training, exact=True)
    for name in ('state', 'choice', 'score'):
        require(not torch.equal(other_state[0]['auxiliary'][name], training['auxiliary'][name]),
                f'Auxiliary {name} has no numerical state response')
    other_ids = train_batch['input_ids'].clone()
    index, = (other_ids[0] == ACTION_START).nonzero().flatten()
    other_ids[0, index] = ACTION_START + 59
    other_aux, _ = inspect_forward(model, train_batch | {'input_ids': other_ids}, fp32=fp32)
    compare_cache(other_aux[0], training, exact=True)
    distance(other_aux[0]['flow'], training['flow'], exact=True)
    require(not torch.equal(other_aux[0]['auxiliary']['choice'], training['auxiliary']['choice']),
            'Auxiliary perturbation did not reach the choice head')
    return dict(train_infer_layers=correspondence, conditioning_tokens=train_infer,
                full_lengths=list(rows['native_row_lengths']), conditioning_contract=FLOW_CONDITIONING,
                placements={key: {mode: compared[key] for mode, compared in comparisons.items()}
                            for key in ('first', 'middle', 'last')},
                losses=comparisons['train']['losses'], position_ids_exact=True, row_attention_exact=True,
                neighbour_swap_exact=True,
                dense_reference_compared=True, auxiliary_excluded=True, cache_state_invariant=True,
                direct_state_response=True, auxiliary_state_response=True, fixed_noise_seed=483,
                actual_language_sdpa_calls=attention, inference_motion=inference_motion)


@contextmanager
def fp32_released_reference(model):
    """CPU oracle: promote the *same* stored weights, not a different checkpoint.

    No optimiser exists yet. The caller verifies every parameter hash after
    restoration. Match the production timestep formula without its BF16 cast,
    and bypass only the wrapper's input cast via inspect_forward(fp32=True).
    """
    require(all(p.device.type == 'cpu' and p.dtype in (torch.float32, torch.bfloat16)
                for p in model.parameters()), 'Expected mixed-precision CPU released weights')
    params = [(p, p.dtype) for p in model.parameters()]
    buffers = []
    for name, buf in model.named_buffers():
        parent, _, leaf = name.rpartition('.')
        module = model.get_submodule(parent) if parent else model
        buffers.append((module, leaf, buf.detach().clone()))
    def timestep_fp32(timestep):
        half = model.t_embedder.frequency_embedding_size // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32,
                                                                device=timestep.device) / half)
        args = timestep[:, None].float() * frequencies[None]
        return model.t_embedder.mlp(torch.cat([args.cos(), args.sin()], dim=-1))[:, None]
    try:
        model.float()
        require(all(p.dtype == torch.float32 for p in model.parameters()), 'FP32 oracle promotion failed')
        with patch.object(model.t_embedder, 'forward', timestep_fp32):
            yield
    finally:
        with torch.no_grad():
            for p, dtype in params:
                if p.dtype != dtype:
                    p.data = p.detach().to(dtype)
            for module, leaf, original in buffers:
                setattr(module, leaf, original)


def summarize_numeric(report, *, fp32):
    """Collect every layout metric before deciding; exact tests are separate.

    FP32 keeps the strict 3e-5 / 1e-4 limits for the independent dense oracle,
    train/infer correspondence, losses, and every flow, state and auxiliary
    output. Only the row-alone K/V comparison uses 3e-4 / 3e-3: it also changes
    the vision tower's batch shape, and threaded FP32 kernels round by shape.
    Job 7122230 measured 3.2e-5 / 3.2e-4 there. In a reduced model, structural
    defects gave at least 3e-2 / 4e-2 and a wrong RMSNorm epsilon 2.7e-3 / 1e-2.
    Exceedances of the strict limits stay listed.
    Isolation is decided by the bitwise neighbour_swap test, never by this.
    BF16 cache RMS keeps the 5% bound; other BF16 differences are reported.
    """
    rows = []
    def walk(value, path=()):
        if isinstance(value, dict):
            if all(key in value for key in ('relative_rms', 'relative_max', 'reference_rms')):
                rows.append(('/'.join(path), value))
            else:
                for key, child in value.items():
                    walk(child, path + (str(key),))
        elif isinstance(value, list):
            for i, child in enumerate(value):
                walk(child, path + (str(i),))
    walk(report)
    require(bool(rows), 'No numeric comparison metrics')
    def describe(pair):
        path, value = pair
        return dict(path=path, **value)
    def is_cache(pair):
        return bool(set(pair[0].split('/')) & {'layers', 'full_layers', 'train_infer_layers'})
    caches = [p for p in rows if is_cache(p)]
    require(bool(caches), 'No cache comparison metrics')
    strict, shape_changed = (3e-5, 1e-4), (3e-4, 3e-3)
    def exceeds(pair, limits):
        return pair[1]['relative_rms'] > limits[0] or pair[1]['relative_max'] > limits[1]
    def is_row_alone_cache(pair):
        return 'row_alone' in pair[0].split('/') and is_cache(pair)
    extra, motion_agrees = {}, True
    if fp32:
        failures = [p for p in rows if exceeds(p, shape_changed if is_row_alone_cache(p) else strict)]
        motion = {f'{place}/{layout}/{key}': value for place, modes in report['placements'].items()
                  for layout, metrics in modes['infer']['physical'].items() for key, value in metrics.items()}
        worst_motion = max(motion, key=motion.get)
        motion_agrees = motion[worst_motion] <= 1e-3
        extra = dict(row_alone_cache_limits=shape_changed, decoded_motion_limit_mm_deg=1e-3,
                     worst_decoded_motion={worst_motion: motion[worst_motion]},
                     strict_exceedances=[describe(p) for p in rows if exceeds(p, strict)])
    else:
        failures = [p for p in caches if p[1]['relative_rms'] > .05]
    peaks = [p for p in caches if p[1]['relative_max'] > .10]
    return dict(passed=not failures and motion_agrees, metrics=len(rows), cache_metrics=len(caches),
                rms_limit=3e-5 if fp32 else .05, peak_limit=1e-4 if fp32 else None,
                worst_rms=describe(max(rows, key=lambda p:p[1]['relative_rms'])),
                worst_peak=describe(max(rows, key=lambda p:p[1]['relative_max'])),
                worst_cache_rms=describe(max(caches, key=lambda p:p[1]['relative_rms'])),
                worst_cache_peak=describe(max(caches, key=lambda p:p[1]['relative_max'])),
                failures=[describe(p) for p in failures], bf16_peak_review_count=0 if fp32 else len(peaks),
                bf16_peak_review=[describe(p) for p in peaks] if not fp32 else [], **extra)


def qualify_released_conditioning(model, collator, samples, observations, stats, *, directory):
    """Run both precisions on the real samples; never relabel a failed check."""
    from inference import physical_metrics
    from contract import write_receipt
    import gc
    bf16 = qualify_conditioning(model, collator, samples, observations, stats, defer_numeric=True)
    bf16_summary = summarize_numeric(bf16, fp32=False)
    write_receipt(directory / 'conditioning_bf16.json', dict(report=bf16, summary=bf16_summary))
    gc.collect()
    with fp32_released_reference(model):
        fp32 = qualify_conditioning(model, collator, samples, observations, stats,
                                    fp32=True, defer_numeric=True)
    fp32_summary = summarize_numeric(fp32, fp32=True)
    write_receipt(directory / 'conditioning_fp32.json', dict(report=fp32, summary=fp32_summary))
    across = {place: {layout: physical_metrics(np.asarray(bf16['inference_motion'][place][layout]),
                                              np.asarray(fp32['inference_motion'][place][layout]))
                      for layout in ('row', 'solo', 'dense')}
              for place in ('first', 'middle', 'last')}
    bf16.update(fp32_reference=fp32, precision_audit=dict(bf16=bf16_summary, fp32=fp32_summary,
                 cross_precision_physical=across, bf16_peak_requires_review=bool(bf16_summary['bf16_peak_review_count'])),
                released_fp32_reference_verified=fp32_summary['passed'],
                bf16_cache_rms_within_limit=bf16_summary['passed'])
    print('NATIVE_CPU_PRECISION_SUMMARY', {p: {k: v for k, v in a.items() if k in
          ('passed', 'metrics', 'worst_cache_rms', 'worst_cache_peak', 'bf16_peak_review_count')}
          for p, a in (('bf16', bf16_summary), ('fp32', fp32_summary))}, flush=True)
    return bf16
