"""Opt-in, fixed-layout XR-1 inference acceleration.

Extracted from the validated five-step, full-horizon Phase 18 reference path.
No weights, ROS, robot interfaces, normalization changes, or global class patches.
One engine per exclusively owned eval model and processor, one request at a time.
A failed graph invocation poisons the engine: restart the owning process. Never
retry an eager forward in a potentially invalid CUDA context.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import pathlib
import threading
import time
import textwrap
import types

MODEL_SHA = 'e7c1aeecaebe6d07d8d03806cd92c5715e8f3cb210b5869cf2b2830e1fd75e2d'
VISION_SHA = '8a969ce19b67cb35979d1e17d9244a1a168b9aa0e84c688c89dc47668beec852'
LANGUAGE_SHA = '67ad8b289c25aa5891eb2aea0a083be8e7af3ea1c303f7d397227cb2240fe6ff'
ATTENTION_SHA = '22d72419e32ec188829080f75f363113e70cd259238da3d3fbc92e0fc8cb8ee2'
GRID = [[1, 18, 32], [1, 20, 28]]
CAMERA_ORDER = ('external_camera_2', 'tcp_camera')


class GraphContractError(RuntimeError):
    """Unsupported geometry, source or graph execution contract."""


def need(ok, msg):
    if not ok:
        raise GraphContractError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require_camera_order(order):
    need(tuple(order) == CAMERA_ORDER, 'E_CAMERA_ORDER')


def _source_hash(fn):
    return sha(inspect.getsource(inspect.unwrap(fn)).encode())


def _fixed_attention(original):
    """Only replace the proven lengths.tolist() operation, not attention math."""
    fn = inspect.unwrap(original)
    source = inspect.getsource(fn)
    need(sha(source.encode()) == ATTENTION_SHA, 'E_ATTENTION_SOURCE_DRIFT')
    tree = ast.parse(textwrap.dedent(source))
    fd = tree.body[0]
    need(isinstance(fd, ast.FunctionDef) and not fd.decorator_list and not fn.__code__.co_freevars, 'E_ATTENTION_FUNCTION')
    assignments = [n for n in ast.walk(fd) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'lengths' for t in n.targets)]
    expected = ast.parse('cu_seqlens[1:] - cu_seqlens[:-1]', mode='eval').body
    need(len(assignments) == 1 and ast.dump(assignments[0].value) == ast.dump(expected), 'E_ATTENTION_LENGTHS')
    calls = [n for n in ast.walk(fd) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'tolist' and isinstance(n.func.value, ast.Name) and n.func.value.id == 'lengths' and not n.args and not n.keywords]
    need(bool(calls), 'E_ATTENTION_TOLIST')
    class Replace(ast.NodeTransformer):
        def visit_Call(self, node):
            if node in calls:
                return ast.copy_location(ast.List(elts=[ast.Constant(576), ast.Constant(560)], ctx=ast.Load()), node)
            return self.generic_visit(node)
    tree = ast.fix_missing_locations(Replace().visit(tree))
    ns = {}
    exec(compile(tree, inspect.getsourcefile(fn), 'exec'), fn.__globals__, ns)
    return ns[fd.name]


def _tensor_graph(fn, label):
    """Private input storage; replay fresh tensors and clone every output."""
    import torch
    from torch.utils._pytree import tree_flatten, tree_unflatten
    cache = {}
    def wrapper(*a, **kw):
        need(torch.is_inference_mode_enabled(), 'E_GRAPH_REQUIRES_INFERENCE_MODE')
        need(torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16, 'E_GRAPH_AUTOCAST')
        leaves, spec = tree_flatten((a, kw))
        def leafsig(x):
            if isinstance(x, torch.Tensor):
                need(x.is_cuda, 'E_NONCUDA_GRAPH_INPUT_' + label)
                return ('tensor', tuple(x.shape), tuple(x.stride()), str(x.dtype), str(x.device))
            need(x is None or type(x) in (int, float, bool, str), 'E_NONSTATIC_GRAPH_LEAF_' + label)
            return ('literal', type(x).__name__, x)
        signature = [leafsig(x) for x in leaves]
        if not cache:
            need(torch.cuda.mem_get_info()[0] >= 2 * 2**30, 'E_GRAPH_FREE_LT2GIB_' + label)
            started = time.perf_counter()
            static = [x.detach().clone(memory_format=torch.preserve_format) if isinstance(x, torch.Tensor) else x for x in leaves]
            sa, sk = tree_unflatten(static, spec)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                for _ in range(3):
                    fn(*sa, **sk)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                with torch.cuda.graph(graph, stream=stream):
                    value = fn(*sa, **sk)
            out_leaves, out_spec = tree_flatten(value)
            need(all(isinstance(x, torch.Tensor) for x in out_leaves), 'E_GRAPH_NON_TENSOR_OUTPUT_' + label)
            cache.update(signature=signature, spec=spec, static=static, stream=stream, graph=graph, out_leaves=out_leaves, out_spec=out_spec, capture_ms=(time.perf_counter()-started)*1000, replays=0)
        need(cache['signature'] == signature and cache['spec'] == spec, 'E_GRAPH_LAYOUT_CHANGED_' + label)
        for dst, src in zip(cache['static'], leaves):
            if isinstance(src, torch.Tensor):
                dst.copy_(src)
        cache['graph'].replay()
        cache['replays'] += 1
        return tree_unflatten([x.clone() for x in cache['out_leaves']], cache['out_spec'])
    return wrapper, cache


class DirectProcessor:
    """One validated prompt/image geometry; always process the current pixels."""
    def __init__(self, processor):
        self.template = processor.apply_chat_template
        self.ip = processor.image_processor
        self.key = None
        self.static = None
        self.calls = 0

    def __call__(self, *a, **kw):
        import torch
        from PIL import Image
        images = []
        def parse(x, collected):
            if isinstance(x, Image.Image):
                collected.append(x)
                return ('PIL', x.mode, x.size)
            if isinstance(x, dict):
                return tuple((k, parse(v, collected)) for k, v in sorted(x.items()))
            if isinstance(x, (tuple, list)):
                return tuple(parse(v, collected) for v in x)
            need(x is None or isinstance(x, (str, int, float, bool)), 'E_PROMPT_UNEXPECTED_OBJECT')
            return x
        kw_images = []
        key = (parse(a, images), parse(kw, kw_images))
        need(len(images) == 2 and not kw_images, 'E_DIRECT_IMAGE_COUNT')
        need(self.key is None or key == self.key, 'E_PROMPT_OR_IMAGE_GEOMETRY_CHANGED')
        def clone(v):
            return v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        if self.key is None:
            # Deep-copy before template; the original processor can mutate messages.
            full = dict(self.template(*copy.deepcopy(a), **copy.deepcopy(kw)))
            static = {k: clone(v) for k, v in full.items() if k not in ('pixel_values', 'image_grid_thw')}
        else:
            static = self.static
        fresh = dict(self.ip(images=images, do_resize=False, return_tensors='pt'))
        need(set(fresh) == {'pixel_values', 'image_grid_thw'}, 'E_DIRECT_IMAGE_PROCESSOR_KEYS')
        need(fresh['image_grid_thw'].tolist() == GRID, 'E_FIXED_GRID_VALUE_CHANGED')
        need(tuple(fresh['pixel_values'].shape) == (1136,1536), 'E_PIXEL_LAYOUT')
        result = {**{k: clone(v) for k, v in static.items()}, **fresh}
        need(tuple(result['input_ids'].shape) == (1,362), 'E_PROMPT_TOKEN_LAYOUT')
        if self.key is None:
            need(set(full) == set(result), 'E_PROCESSOR_KEYS')
            for k, v in full.items():
                q = result[k]
                if isinstance(v, torch.Tensor):
                    need(isinstance(q, torch.Tensor) and v.dtype == q.dtype and torch.equal(v, q), 'E_PROCESSOR_PARITY_' + k)
                else:
                    need(v == q, 'E_PROCESSOR_PARITY_' + k)
            self.key, self.static = key, static
        self.calls += 1
        return result


class FixedGraphEngine:
    """Explicit opt-in. Owns exactly one prompt/layout and one CUDA stream.

    Call run(original_predict, observation), with the original prediction path
    retaining normalization, image resizing, noise draw and denormalization.
    run_eager permits controlled parity comparisons on the same private model.
    Never call the model/processor concurrently outside this engine. Changed
    prompt/layout is an explicit rejection; no automatic recapture/fallback.
    """
    def __init__(self, model, processor, camera_order):
        import torch
        import torch.nn.functional as F
        from collections import Counter
        require_camera_order(camera_order)
        need(torch.cuda.device_count() == 1, 'E_SINGLE_VISIBLE_GPU_REQUIRED')
        need(not model.training and model.num_steps == 5, 'E_MODEL_MODE_OR_FLOW_STEPS')
        need(not any(p.requires_grad for p in model.parameters()), 'E_MODEL_NOT_FROZEN')
        inventory = Counter()
        for p in model.parameters():
            inventory[str(p.dtype)] += p.numel()
        need(dict(inventory) == {'torch.bfloat16':4971967488, 'torch.float32':141255168}, 'E_PARAMETER_PRECISION_INVENTORY')
        need(sha(pathlib.Path(inspect.getsourcefile(type(model))).read_bytes()) == MODEL_SHA, 'E_MODEL_SOURCE_DRIFT')
        self.model, self.processor = model, processor
        self._lock = threading.Lock()
        self._poisoned = False
        self._stream = None
        self._patches = []
        self._caches = {}
        self.direct = DirectProcessor(processor)
        visual = model.vlm.model.visual
        language = model.vlm.model.language_model
        old_visual = visual.forward
        old_language = language.forward
        need(_source_hash(old_visual) == VISION_SHA, 'E_VISUAL_FORWARD_SOURCE_DRIFT')
        need(_source_hash(old_language) == LANGUAGE_SHA, 'E_LANGUAGE_SOURCE_DRIFT')
        eager_inner = model._generate
        geom = {}
        expected_grid = GRID
        def vision_geometry(grid_thw, hidden_states):
            # Validation occurs outside the captured graph.
            vals=grid_thw.detach().cpu().tolist()
            need(vals==expected_grid,'E_FIXED_GRID_VALUE_CHANGED')
            sig=(tuple(grid_thw.shape),str(grid_thw.dtype),str(grid_thw.device),
                 tuple(hidden_states.shape),str(hidden_states.dtype),
                 torch.is_autocast_enabled('cuda'),str(torch.get_autocast_dtype('cuda')))
            if not geom:
                pos=visual.fast_pos_embed_interpolate(grid_thw)
                rotary=visual.rot_pos_emb(grid_thw).reshape(hidden_states.shape[0],-1)
                emb=torch.cat((rotary,rotary),dim=-1)
                cu=torch.repeat_interleave(grid_thw[:,1]*grid_thw[:,2],grid_thw[:,0]).cumsum(dim=0,dtype=torch.int32)
                cu=F.pad(cu,(1,0),value=0)
                geom.update(signature=sig, pos=pos, position=(emb.cos(),emb.sin()), cu=cu,
                            grid=vals, lengths=(576,560), calls=0)
            need(sig==geom['signature'],'E_FIXED_GRID_LAYOUT_CHANGED')
            geom['calls']+=1
        def vision_math(hidden_states, **kwargs):
            # Original forward arithmetic/order, excluding only fixed geometry computation.
            hidden_states=visual.patch_embed(hidden_states)
            hidden_states=hidden_states+geom['pos']
            hidden_states=hidden_states.reshape(hidden_states.shape[0],-1)
            deepstack_feature_lists=[]
            for layer_num,blk in enumerate(visual.blocks):
                hidden_states=blk(hidden_states,cu_seqlens=geom['cu'],
                                  position_embeddings=geom['position'],**kwargs)
                if layer_num in visual.deepstack_visual_indexes:
                    deepstack_feature=visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(layer_num)](hidden_states)
                    deepstack_feature_lists.append(deepstack_feature)
            return visual.merger(hidden_states),deepstack_feature_lists
        lang_fn=inspect.unwrap(old_language)
        gl=lang_fn.__globals__
        DynamicCache=gl['DynamicCache']; create_causal_mask=gl['create_causal_mask']; Output=gl['BaseModelOutputWithPast']
        lang_sig=inspect.signature(old_language)
        old_deep=language._deepstack_process
        lang_meta={}
        def body(emb, mask, text_pos, cache_pos, rotary, deep, idx, extra):
            cache=DynamicCache(config=language.config)
            h=emb
            for layer_idx,layer in enumerate(language.layers):
                h=layer(h,attention_mask=mask,position_ids=text_pos,past_key_values=cache,
                        cache_position=cache_pos,position_embeddings=rotary,**extra)
                if deep is not None and layer_idx<len(deep):
                    flat=h.reshape(-1,h.shape[-1]); v=deep[layer_idx].to(h.device,h.dtype)
                    flat=flat.clone(); flat.index_copy_(0,idx,flat.index_select(0,idx)+v)
                    h=flat.reshape_as(h)
            h=language.norm(h)
            pairs=tuple(tuple(x) for x in cache)
            need(len(pairs)==len(language.layers) and all(len(p)==2 for p in pairs),'E_LANG_CACHE_LAYOUT')
            return h,pairs
        body_graph,body_cache=_tensor_graph(body,'language_decoder')
        self._caches['language']=body_cache
        def candidate(*a,**kw):
            bound=lang_sig.bind(*a,**kw);bound.apply_defaults();b=bound.arguments
            incoming=b['past_key_values']; need(b['use_cache'] is True,'E_LANGUAGE_USE_CACHE')
            need(incoming is None or (type(incoming) is DynamicCache and incoming.get_seq_length()==0),'E_LANGUAGE_NONEMPTY_CACHE')
            need((b['input_ids'] is None)!=(b['inputs_embeds'] is None),'E_LANGUAGE_INPUT_LAYOUT')
            emb=b['inputs_embeds'] if b['inputs_embeds'] is not None else language.embed_tokens(b['input_ids'])
            cp=b['cache_position']
            if cp is None: cp=torch.arange(emb.shape[1],device=emb.device)
            pos=b['position_ids']
            if pos is None:pos=cp.view(1,1,-1).expand(3,emb.shape[0],-1)
            elif pos.ndim==2:pos=pos[None,...].expand(3,emb.shape[0],-1)
            if pos.ndim==3 and pos.shape[0]==4:text_pos=pos[0];pos=pos[1:]
            else:text_pos=pos[0]
            visual_mask=b['visual_pos_masks'];deep=b['deepstack_visual_embeds'];extra=b.get('kwargs',{})
            need(emb.shape[:2]==(1,362),'E_LANGUAGE_EMBED_SHAPE')
            need((deep is None)==(visual_mask is None),'E_LANGUAGE_DEEPSTACK_LAYOUT')
            need(all(v is None or isinstance(v,(bool,int,float,str)) for v in extra.values()),'E_LANGUAGE_EXTRA_UNSUPPORTED')
            geometry=(b['attention_mask'],cp,pos,text_pos,visual_mask)
            def same(x,y):
                if isinstance(x,torch.Tensor):return isinstance(y,torch.Tensor) and x.dtype==y.dtype and x.device==y.device and torch.equal(x,y)
                return x is None and y is None
            if not lang_meta:
                mask=create_causal_mask(config=language.config,input_embeds=emb,attention_mask=b['attention_mask'],cache_position=cp,past_key_values=DynamicCache(config=language.config),position_ids=text_pos)
                need(mask is None or isinstance(mask,torch.Tensor),'E_LANGUAGE_MASK_TYPE')
                rotary=language.rotary_emb(emb,pos)
                idx=visual_mask.to(emb.device).reshape(-1).nonzero().flatten() if visual_mask is not None else torch.empty(0,dtype=torch.long,device=emb.device)
                # Validate the exact local DeepStack operation before using indexed form.
                if deep is not None:
                    for v in deep:
                        need(v.shape==(idx.numel(),emb.shape[-1]),'E_DEEPSTACK_SHAPE')
                        expected=old_deep(emb.clone(),visual_mask,v)
                        flat=emb.reshape(-1,emb.shape[-1]).clone();flat.index_copy_(0,idx,flat.index_select(0,idx)+v.to(emb.device,emb.dtype))
                        need(torch.equal(expected,flat.reshape_as(emb)),'E_DEEPSTACK_PARITY')
                lang_meta.update(geometry=tuple(x.clone() if isinstance(x,torch.Tensor) else x for x in geometry),mask=mask,rotary=rotary,idx=idx,extra=dict(extra),emb_sig=(tuple(emb.shape),emb.dtype,emb.device))
            need(all(same(x,y) for x,y in zip(geometry,lang_meta['geometry'])) and extra==lang_meta['extra'] and (tuple(emb.shape),emb.dtype,emb.device)==lang_meta['emb_sig'],'E_LANGUAGE_GEOMETRY_CHANGED')
            if deep is not None:need(all(v.shape==(lang_meta['idx'].numel(),emb.shape[-1]) for v in deep),'E_LANGUAGE_DEEPSTACK_SHAPE_CHANGED')
            h,pairs=body_graph(emb,lang_meta['mask'],text_pos,cp,lang_meta['rotary'],deep,lang_meta['idx'],extra)
            cache=incoming if incoming is not None else DynamicCache(config=language.config)
            for i,(k,v) in enumerate(pairs):cache.update(k,v,i)
            return Output(last_hidden_state=h,past_key_values=cache)
        # Attention changes are instance-local and restored after each prediction.
        patched_classes = {}
        for block in visual.blocks:
            attn = getattr(block, 'attn', None)
            need(attn is not None, 'E_VISION_ATTENTION_MISSING')
            if type(attn) not in patched_classes:
                patched_classes[type(attn)] = _fixed_attention(attn.forward)
            self._patches.append((attn, 'forward', attn.forward, types.MethodType(patched_classes[type(attn)], attn)))
        need(bool(self._patches), 'E_VISION_ATTENTION_PATCH_MISSING')
        vision_graph, vision_cache = _tensor_graph(vision_math, 'vision_math')
        self._caches['vision'] = vision_cache
        def captured_visual(hidden_states, grid_thw, **kwargs):
            vision_geometry(grid_thw, hidden_states)
            return vision_graph(hidden_states, **kwargs)
        dit_graph, dit_cache = _tensor_graph(eager_inner, 'five_step_dit')
        self._caches['dit'] = dit_cache
        def replay(noise, kwargs):
            need(model.num_steps == 5, 'E_FLOW_STEPS_CHANGED')
            need(tuple(noise.shape) == (1,30,60) and kwargs['prefix_length'] == 0, 'E_FULL_NOISE_OR_PREFIX')
            q = 1 + kwargs['state_embed'].shape[1] + 30
            mask = kwargs['attn_mask']
            need(mask.ndim == 4 and mask.shape[-2] == q and mask.shape[-1] >= q, 'E_CAUSAL_MASK_LAYOUT')
            if not dit_cache:
                causal = mask[..., mask.shape[-1]-q:]
                expected = torch.ones((q,q), device=mask.device, dtype=torch.bool).tril()
                need(torch.equal(causal, expected.expand_as(causal)), 'E_NOT_CAUSAL')
                need(all(p.shape[-2] == q for p in kwargs['position_embeds']), 'E_ROPE_LAYOUT')
            result = dit_graph(noise, kwargs)
            need(tuple(result.shape) == (1,30,60), 'E_GENERATED_HORIZON')
            return result
        self._patches.extend([
            (visual, 'forward', old_visual, captured_visual),
            (language, 'forward', old_language, candidate),
            (model, '_generate', eager_inner, replay),
            (processor, 'apply_chat_template', self.direct.template, self.direct),
        ])

    def _invoke(self, optimized, predict, *args, **kwargs):
        import torch
        need(self._lock.acquire(blocking=False), 'E_CONCURRENT_MODEL_REQUEST')
        installed = []
        try:
            need(not self._poisoned, 'E_ENGINE_POISONED_RESTART_PROCESS')
            need(not self.model.training and self.model.num_steps == 5, 'E_MODEL_MODE_OR_FLOW_STEPS')
            if optimized:
                stream = torch.cuda.current_stream()
                need(self._stream is None or stream == self._stream, 'E_CUDA_STREAM_CHANGED')
                self._stream = stream
                # No other code may patch or invoke these private instances.
                for obj, name, original, replacement in self._patches:
                    need(getattr(obj, name) == original, 'E_RUNTIME_METHOD_DRIFT_' + name)
                    setattr(obj, name, replacement)
                    installed.append((obj, name, original))
            return predict(*args, **kwargs)
        except BaseException:
            self._poisoned = True
            raise
        finally:
            try:
                for obj, name, original in reversed(installed):
                    setattr(obj, name, original)
            finally:
                self._lock.release()

    def run(self, predict, *args, **kwargs):
        return self._invoke(True, predict, *args, **kwargs)

    def run_eager(self, predict, *args, **kwargs):
        return self._invoke(False, predict, *args, **kwargs)

    def metrics(self):
        return {'poisoned': self._poisoned, 'processor_calls':self.direct.calls,
                'graphs': {k: {x:v[x] for x in ('capture_ms','replays') if x in v} for k,v in self._caches.items()}}
