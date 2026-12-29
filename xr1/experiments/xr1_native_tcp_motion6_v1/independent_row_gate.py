"""Independent final-v1 isolation gate with only the native row metadata adapter changed. CPU only, no weights, no data.
Usage: python -B xr1_isolation_gate.py /path/to/worktree   (the directory that contains xr1/)
Runs the real xr1.forward in FP32 with a small random-weight model. Checks structure, not policy quality."""
import sys, types, os, random
import torch
TREE = sys.argv[1]
sys.path.insert(0, TREE + '/xr1'); sys.path.insert(0, TREE + '/xr1/experiments/xr1_native_tcp_motion6_v1')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from cpu_reference import import_without_liger
import_without_liger()
from transformers import Qwen3VLConfig
from mibot.models.VLA import XR1 as X
from mibot.data.collate.custom_collate import CustomCollate
from mibot.utils.doosan_native_conditioning import check_batch, to_rows
from mibot.utils import doosan_native_tcp as nt
LAYERS = 4
def tiny(*a, **k):
    c = Qwen3VLConfig(); t, v = c.text_config, c.vision_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 256, 512, LAYERS
    t.num_attention_heads = t.num_key_value_heads = 8; t.head_dim = 128
    t.rope_scaling = {'rope_type': 'default', 'mrope_section': [24, 20, 20], 'mrope_interleaved': True}
    v.hidden_size, v.intermediate_size, v.num_heads, v.depth, v.out_hidden_size = 64, 128, 4, 4, 256
    v.deepstack_visual_indexes = [0, 1, 2]
    return c
X.Qwen3VLConfig = types.SimpleNamespace(from_pretrained=tiny)
_D = X.DiT.__init__; X.DiT.__init__ = lambda self, layer_num=LAYERS, hidden_size=1024: _D(self, layer_num, hidden_size)
torch.manual_seed(0); torch.distributions.Distribution.set_default_validate_args(False)
model = X.xr1(ffn_gradient_checkpointing=False, vision_gradient_checkpointing=False, attn_implementation='sdpa',
              async_train=False, action_contract=nt.SCHEMA).float().train()
import inspect
raw_forward = inspect.unwrap(X.xr1.forward)                         # bypass BF16 cast; keep everything else
model.t_embedder.forward = lambda t, m=model.t_embedder: m.mlp(torch.cat([f(t[:, None].float() * torch.exp(-9.210340371976184 * torch.arange(128) / 128)[None]) for f in (torch.cos, torch.sin)], -1))[:, None]
IMS, IME, IMG, VS, VE, STATE, SCORE = 151644, 151645, 151655, 151652, 151653, 151670, 151669
GR = [(1, 18, 32), (1, 20, 28)]; npx = sum(h * w for _, h, w in GR)
helper = types.SimpleNamespace(processor=types.SimpleNamespace(image_processor=types.SimpleNamespace(merge_size=2)))
def sample(seed, steps=30, extra=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.zeros(1, 60); s[0, :6] = torch.rand(6, generator=g) * 2 - 1; s[0, 7] = -1
    a = torch.zeros(30, 60); a[:steps, :6] = torch.randn(steps, 6, generator=g)
    return dict(px=torch.randn(npx, 1536, generator=g), s=s, a=a, h=steps, extra=extra)
def pack(samples):
    ids, pos, segs, cond, off = [], [], [], [], 0
    for s in samples:
        t = [IMS, 872, 198]
        for g in GR: t += [2, VS] + [IMG] * (g[1] * g[2] // 4) + [VE]
        t += [100] * (3 + s['extra']) + [IME, 198, IMS, 77091, 198, 9, IME, 198]
        t += [IMS, 872, 198, 55, STATE, IME, 198, IMS, 77091, 198] + [STATE + 1 + i for i in range(s['h'])] + [SCORE, IME, 198]
        turns = [i for i, token in enumerate(t) if token == IMS]
        assert len(turns) == 4
        cond.append((off, off + turns[2]))
        t = torch.tensor(t)[None]; ids.append(t); segs.append((off, off + t.shape[1])); off += t.shape[1]
        pos.append(CustomCollate._position_ids(helper, {'input_ids': t, 'image_grid_thw': torch.tensor(GR)}))
    act = torch.stack([s['a'] for s in samples]); m = torch.stack([torch.from_numpy(nt.mask(s['h'])) for s in samples])
    v = m[:, :, 0].bool()
    r = dict(input_ids=torch.cat(ids, 1), position_ids=torch.cat(pos, 2), action_segments=torch.tensor(segs),
             pixel_values=torch.cat([s['px'] for s in samples]), image_grid_thw=torch.tensor(GR).repeat(len(samples), 1),
             state=torch.stack([s['s'] for s in samples]), action=act, action_mask=m, vlm_action_target=act[v],
             vlm_action_mask=m[v], vlm_action_actual_length=torch.tensor([s['h'] for s in samples]))
    r.update(action_vlm_condition_segments=torch.tensor(cond),
             cu_seq_lens_q=torch.tensor([0] + [e for _, e in segs]),
             cu_seq_lens_k=torch.tensor([0] + [e for _, e in segs]),
             max_length_q=max(e-b for b,e in segs), max_length_k=max(e-b for b,e in segs))
    return to_rows(check_batch(r, training=True))
# deterministic per-sample noise/time so that packed and solo runs are comparable
def run(samples, focus):
    k = len(samples); f = samples[focus]
    def noise_like(x):
        n = torch.randn(4, 30, 60, generator=torch.Generator().manual_seed(7)).repeat(x.shape[0] // 4, 1, 1); return n
    rl, beta = torch.randn_like, model.beta
    torch.randn_like = noise_like
    model.beta = types.SimpleNamespace(sample=lambda shape: torch.tensor([.2, .4, .6, .8]).repeat(shape[0] // 4))
    cap = {}
    hooks = [getattr(model, n).register_forward_hook(lambda m, i, o, n=n: cap.__setitem__(n, o)) for n in ('action_output_layer', 'score_projector_choice')]
    b = pack(samples); px = b['pixel_values'].clone().requires_grad_(True); st = b['state'].clone().requires_grad_(True)
    b['pixel_values'], b['state'] = px, st
    try: raw_forward(model, b, return_loss=True)
    finally:
        torch.randn_like, model.beta = rl, beta
        for h in hooks: h.remove()
    return cap['action_output_layer'][4 * focus:4 * focus + 4, :f['h'], :6], cap['score_projector_choice'][focus], px, st
F = sample(3, 23, 2); solo, score0, _, _ = run([F], 0)
ok = True
for name, others, pos in (('first', [11, 12, 13], 0), ('middle', [11, 12, 13], 2), ('last', [11, 12, 13], 3), ('last, other neighbours', [21, 22, 23], 3)):
    S = [sample(i, 30, i % 3) for i in others]; S.insert(pos, F)
    out, score, px, st = run(S, pos)
    d = float((out - solo).abs().max() / solo.abs().max()); ds = float((score - score0).abs().max() / score0.abs().max())
    g = torch.autograd.grad(out.square().sum(), px)[0]; per = [float(g[i * npx:(i + 1) * npx].norm()) for i in range(4)]
    leak = max(p for i, p in enumerate(per) if i != pos)
    good = d < 1e-4 and ds < 1e-4 and leak == 0 and per[pos] > 0; ok &= good
    print(f'{name:24s} flow diff vs alone {d:.2e}  aux-score diff {ds:.2e}  foreign pixel grad {leak:.2e}  own {per[pos]:.2e}  {"PASS" if good else "FAIL"}')
# state shortcut path check: does the flow loss reach the auxiliary state projector?
out, *_ = run([F, sample(5)], 0)
g = torch.autograd.grad(out.square().sum(), next(model.state_projector_choice.parameters()), allow_unused=True)[0]
state_ok = g is None or not bool(g.count_nonzero())
ok &= state_ok
print('flow gradient into state_projector_choice:', 'ZERO_OR_NONE' if state_ok else 'NONZERO (FAIL)')
last = model.vlm.model.language_model.layers[-1]
out, *_ = run([F, sample(5)], 0)
gs = torch.autograd.grad(out.square().sum(), [last.self_attn.k_proj.weight, last.self_attn.v_proj.weight, last.self_attn.q_proj.weight, last.self_attn.o_proj.weight, last.mlp.down_proj.weight], allow_unused=True)
routes = {n: bool(g is not None and g.count_nonzero()) for n, g in zip(('K', 'V', 'Q', 'O', 'MLP'), gs)}
print('last VLM layer, flow gradient reaches:', routes)
ok &= routes == {'K': True, 'V': True, 'Q': False, 'O': False, 'MLP': False}
print('ISOLATION_GATE', 'PASS' if ok else 'FAIL', flush=True)

sys.exit(0 if ok else 1)
