"""Validate native packed inputs and build independent causal prefill rows."""
from itertools import groupby

import torch

from mibot.utils.doosan_native_tcp import SCHEMA

FLOW_CONDITIONING = 'vision_language_only_cache_row_sdpa_v2'
IM_START = 151644
IMAGE = 151655
VIDEO = 151656
VISION_START = 151652
VISION_END = 151653
SCORE = 151669
STATE = 151670
ACTION_START = STATE + 1
ACTION_END = ACTION_START + 60
# Ordinary Qwen vocabulary token. It never participates in special-token scatter.
PAD = 0


def check_batch(batch, *, training):
    """Check the processor output, then install per-sample text positions and cache bounds."""
    starts = batch['action_segments'].tolist()
    ids = batch['input_ids'][0]
    positions = batch['position_ids']
    action, mask, state = (batch[k] for k in ('action', 'action_mask', 'state'))
    b = len(starts)
    if (not b or batch['input_ids'].shape != (1, len(ids)) or positions.shape != (3, 1, len(ids))
            or positions.dtype != torch.long or bool((positions < 0).any())
            or action.shape != (b, 30, 60) or mask.shape != action.shape
            or state.shape != (b, 1, 60) or batch['image_grid_thw'].shape != (b * 2, 3)):
        raise ValueError('Native packed batch shapes differ')
    if batch.get('prefix_length', 0) != 0:
        raise ValueError('Native motion6 uses synchronous observation-anchored chunks')
    lengths = batch['vlm_action_actual_length'] if training else mask.new_full((b,), 30)
    valid = torch.arange(30, device=mask.device)[None, :] < lengths[:, None]
    expected = valid[:, :, None] & (torch.arange(60, device=mask.device) < 6)
    if (not bool(((lengths >= 1) & (lengths <= 30)).all())
            or not torch.equal(mask, expected) or bool(action[~expected].count_nonzero())
            or bool(state[..., 6].count_nonzero()) or bool(state[..., 8:].count_nonzero())
            or not bool(torch.isfinite(action).all() & torch.isfinite(state).all())):
        raise ValueError('Native action or state mask differs')
    if training and (not torch.equal(batch['vlm_action_target'], action[valid])
                     or not torch.equal(batch['vlm_action_mask'], mask[valid])):
        raise ValueError('Native choice targets differ from the valid flow prefix')

    available = ids.tolist()
    grids = batch['image_grid_thw'].tolist()
    if any(t != 1 or h < 2 or w < 2 or h % 2 or w % 2 for t, h, w in grids):
        raise ValueError('Native image grids require one image and 2x2 spatial merge per camera')
    if batch['pixel_values'].shape[0] != sum(t * h * w for t, h, w in grids):
        raise ValueError('Native camera patches do not match image grids')
    text_pos = []
    cache = []
    upstream = batch['action_vlm_condition_segments'].tolist() if training else starts
    previous_end = 0
    rows = zip(starts, upstream, lengths.tolist(), strict=True)
    for row, ((start, end), (cache_start, cache_end), steps) in enumerate(rows):
        if not (start == previous_end and start < end <= len(ids)):
            raise ValueError('Native packed samples overlap or leave gaps')
        sample = available[start:end]
        turns = [j for j, token in enumerate(sample) if token == IM_START]
        state_positions = [j for j, token in enumerate(sample) if token == STATE]
        aux = [token for token in sample if token == SCORE or ACTION_START <= token < ACTION_END]
        if training:
            want = list(range(ACTION_START, ACTION_START + steps)) + [SCORE]
            if (len(turns) != 4 or len(state_positions) != 1 or aux != want
                    or not turns[2] < state_positions[0] < turns[3] < sample.index(ACTION_START)
                    or (cache_start, cache_end) != (start, start + turns[2])):
                raise ValueError('Native flow boundary must precede the state and auxiliary turns')
        elif len(turns) != 2 or state_positions or aux:
            raise ValueError('Native inference requires vision/language-only VLM input')
        # Qwen flattens its image-placeholder mask in row-major order. Each
        # of the two runs must consume exactly its matching grid and pixels.
        vl = sample[:cache_end - start]
        views = [k for k, token in enumerate(vl) if token == VISION_START]
        expected_views = [t * h * w // 4 for t, h, w in grids[2 * row:2 * row + 2]]
        if (len(views) != 2 or sample.count(VISION_START) != 2 or sample.count(VISION_END) != 2
                or VIDEO in sample or [len(list(run)) for token, run in groupby(sample) if token == IMAGE]
                != expected_views or any(vl[k + 1:k + n + 2] != [IMAGE] * n + [VISION_END]
                                         for k, n in zip(views, expected_views))):
            raise ValueError('Native camera placeholders differ from the ordered vision/language grids')
        text_pos.extend(range(end - start))
        cache.append((cache_start, cache_end))
        previous_end = end
    if previous_end != len(ids):
        raise ValueError('Unbound native packed tokens')
    # Channel zero records the validated sample-local text order. The other
    # channels retain the collator's original multimodal RoPE geometry.
    checked = dict(batch)
    checked['position_ids'] = torch.cat((positions.new_tensor(text_pos).view(1, 1, -1), positions))
    checked['action_vlm_condition_segments'] = positions.new_tensor(cache)
    checked['native_contract'] = SCHEMA
    checked['native_conditioning_contract'] = FLOW_CONDITIONING
    return checked


def to_rows(batch, *, pad_token=PAD, width=None):
    """Convert validated packed samples, leaving pixels and targets in place.

    Called on CPU before worker transfer. The optional pad settings exercise
    causal suffix invariance in qualification.
    """
    if (batch.get('native_contract') != SCHEMA or batch.get('native_conditioning_contract') != FLOW_CONDITIONING
            or not isinstance(pad_token, int) or not 0 <= pad_token < IM_START):
        raise ValueError('Native row conversion requires validated input and an ordinary vocabulary pad token')
    bounds = batch['action_segments'].tolist()
    condition_bounds = batch['action_vlm_condition_segments'].tolist()
    ids, positions = batch['input_ids'], batch['position_ids']
    if positions.shape != (4, *ids.shape) or ids.shape[0] != 1 or not bounds:
        raise ValueError('Native row conversion requires four-channel packed positions')
    lengths = tuple(end - start for start, end in bounds)
    width = max(lengths) if width is None else width
    if width < max(lengths):
        raise ValueError('Native row conversion cannot truncate samples')
    tokens = ids.new_full((len(bounds), width), pad_token)
    rope = positions.new_zeros((4, len(bounds), width))
    # The text channel is also monotonic across the padding suffix. This
    # prefill uses DynamicCache and never infers packed boundaries from RoPE.
    text = torch.arange(width, device=positions.device)
    rope[0] = text
    prefixes = []
    previous_end = 0
    for row, ((start, end), (begin, cut), length) in enumerate(zip(bounds, condition_bounds, lengths, strict=True)):
        if (start != previous_end or not start == begin < cut <= end <= ids.shape[1]
                or not torch.equal(positions[0, 0, start:end], text[:length])):
            raise ValueError('Native packed text order or conditioning bounds changed')
        tokens[row, :length] = ids[0, start:end]
        rope[1:, row, :length] = positions[1:, 0, start:end]
        prefixes.append(cut - start)
        previous_end = end
    if previous_end != ids.shape[1]:
        raise ValueError('Native packed input contains unbound tokens')
    removed = {'action_segments', 'action_vlm_condition_segments', 'attention_mask',
               'cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k'}
    result = {key: value for key, value in batch.items() if key not in removed}
    return dict(result, input_ids=tokens, position_ids=rope, native_row_lengths=lengths,
                native_condition_lengths=tuple(prefixes))


def row_geometry(batch):
    lengths = batch['native_row_lengths']
    count, width = batch['input_ids'].shape
    total = sum(lengths)
    row_positions = count * width ** 2
    return dict(full_lengths=list(lengths), conditioning_lengths=list(batch['native_condition_lengths']),
                rows=count, width=width, valid_tokens=total, padded_tokens=count * width,
                padding_tokens=count * width - total, padding_fraction=1 - total / (count * width),
                sum_sample_squared=sum(n ** 2 for n in lengths), row_dense_positions=row_positions,
                packed_dense_positions=total ** 2, row_to_packed_dense_ratio=row_positions / total ** 2)
