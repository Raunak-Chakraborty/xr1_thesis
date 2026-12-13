"""Numerical FK and continuation state tests with CPU tensors."""
import copy
import math
import unittest

import numpy as np
import torch

from mibot.utils import joint_fk_contract as c
from mibot.utils import joint_fk_checkpoint as ck
from mibot.utils.cosine_warmup import cosine_factor
from mibot.utils.doosan_action_contract import ACTION_EPS
from mibot.utils.doosan_checkpoint_dispatch import reject_expanded_joint_checkpoint
from mibot.utils.doosan_fk import CalibratedChain
from mibot.utils.doosan_replay import checkpoint_cursor
from mibot.utils.joint_expanded_checkpoint import (
    META_KEY, ORDER_KEY, RNG_KEY, TENSOR_HASHES, binding as old_binding, tensor_checksums,
)
from mibot.utils.joint_fk_loss import CartesianObjective, ROWS, TorchChain, repeat_context, robust
from mibot.utils.joint_fk_replay import BoundedSampler
from mibot.utils.tcp_expanded_checkpoint import replay_contract
from test_joint_expanded_numpy import action_contract


def chain_fixture(*, link=True):
    frames = np.broadcast_to(np.eye(4), (6, 4, 4)).copy()
    if link:
        frames[2, :3, 3] = [.4, .11, -.07]
        frames[4, :3, 3] = [.13, 0, .04]
        frames[3, :3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    return CalibratedChain(np.eye(4), frames, [[0, 0, 1]]*6, [1]*6, [0]*6, np.eye(4), np.eye(4))


class NumericalTests(unittest.TestCase):
    def test_exact_rotation_and_fp64_independent_numpy_parity_gradcheck(self):
        angles = torch.zeros(6, dtype=torch.float64)
        angles[0] = math.pi / 2
        expected = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float64)
        torch.testing.assert_close(TorchChain(chain_fixture(link=False))(angles)[:3, :3], expected, atol=1e-14, rtol=0)
        ref = chain_fixture()
        fn = TorchChain(ref)
        q = torch.tensor(np.random.default_rng(42).uniform(-4, 4, size=(24, 6)), requires_grad=True)
        results = fn(q)
        torch.testing.assert_close(results.detach(), torch.from_numpy(ref(q.detach().numpy())), atol=1e-12, rtol=0)
        torch.testing.assert_close(fn(q.float()).double(), results, atol=2e-6, rtol=0)
        self.assertTrue(torch.autograd.gradcheck(fn, (q[:2],), fast_mode=False))

    def test_zero_and_near_pi_chordal_derivative(self):
        fn = TorchChain(chain_fixture(link=False))
        for theta in (0., math.pi - 1e-7, math.pi):
            q = torch.tensor([theta, 0., 0., 0., 0., 0.], dtype=torch.float64, requires_grad=True)
            z = (fn(q)[:3, :3] - torch.eye(3)).square().sum() / 2
            value = robust(z)
            self.assertTrue(torch.isfinite(value))
            value.backward()
            self.assertTrue(torch.isfinite(q.grad).all())
            self.assertLess(float(q.grad[0].abs()), 1e-6)

    def test_raw_direct_observation_offsets_repeat_and_fp32_clean_math(self):
        n = 8
        q, delta = repeat_context(torch.arange(12, dtype=torch.float64).reshape(2, 6)/100,
                                  torch.arange(36, dtype=torch.float64).reshape(2, 3, 6)/500, 4)
        torch.testing.assert_close(q[:4], q[:1].expand(4, -1))
        self.assertFalse(torch.equal(q[3], q[4]))
        center = torch.arange(30, dtype=torch.float32)[:, None].expand(30, 60) * .001
        scale = torch.full((30, 60), .125)
        obj = CartesianObjective(chain_fixture(), center, scale, {"position": [.01]*3, "orientation": [.01]*3}, .02)
        truth = torch.zeros(n, 30, 60)
        truth[:, ROWS, :6] = ((delta - center[list(ROWS), :6]) / (scale[list(ROWS), :6] + ACTION_EPS)).float()
        rng = torch.Generator().manual_seed(7)
        noise = torch.randn(n, 30, 60, generator=rng)
        t = torch.linspace(.2, .95, n).view(n, 1, 1)
        v = (truth - noise).detach().requires_grad_()
        mask = torch.zeros_like(v, dtype=torch.bool)
        mask[..., :7] = True
        xt = t*truth + (1-t)*noise
        with torch.autocast("cpu", dtype=torch.bfloat16):
            row = obj(xt, t, v, mask, q, delta, 499)
        self.assertEqual(row["loss_fk"].dtype, torch.float32)
        self.assertLess(float(row["loss_fk"].detach()), 1e-10)
        self.assertAlmostEqual(float(row["fk_weight"]), .01)
        row["loss_fk"].backward()
        self.assertTrue(torch.isfinite(v.grad).all())
        self.assertFalse(v.grad[..., 6:].any())
        with torch.no_grad():
            bad = obj(xt, t, v + .25, mask, q, delta, 999)
        self.assertGreater(float(bad["loss_fk"]), .01)
        self.assertAlmostEqual(float(bad["fk_weight"]), .02)

    def test_mask_holes_nonfinite_valid_values_and_graph_connected_empty(self):
        obj = CartesianObjective(chain_fixture(), torch.zeros(30, 60), torch.ones(30, 60),
                                 dict(position=[.2]*3, orientation=[.2]*3), .05)
        mask = torch.ones((2, 30, 60), dtype=torch.bool)
        mask[0, 2, 4] = False
        pred = torch.zeros_like(mask, dtype=torch.float32)
        pred[0] = float("nan")
        pred.requires_grad_()
        q = torch.zeros(2, 6, dtype=torch.float64)
        q[0] = float("inf")
        delta = torch.zeros(2, 3, 6, dtype=torch.float64)
        delta[0] = float("nan")
        xt = pred.detach().clone()
        t = torch.zeros(2, 1, 1)
        t[0] = float("inf")
        good = obj(xt, t, pred, mask, q, delta, 0)
        self.assertEqual([int(good[f"fk_h{h}_eligible"]) for h in c.HORIZONS], [1, 1, 1])
        self.assertTrue(all(torch.isfinite(x) for x in good.values()))
        good["loss_fk"].backward()
        self.assertTrue(torch.equal(pred.grad, torch.zeros_like(pred)))
        pred.grad = None
        empty = obj(xt, t, pred, torch.zeros_like(mask), q, delta, 0)
        empty["loss_fk"].backward()
        self.assertEqual(float(empty["loss_fk"].detach()), 0)
        self.assertTrue(torch.equal(pred.grad, torch.zeros_like(pred)))
        mask[0, 2, 4] = True
        with self.assertRaises(FloatingPointError):
            obj(xt, t, pred, mask, q, delta, 0)

    def test_bounded_sampler_uses_permuted_positions_and_true_loader_length(self):
        values = torch.arange(144) * 3 + 99
        sampler = BoundedSampler(values, 24, 120)
        loader = torch.utils.data.DataLoader(values, sampler=sampler, batch_size=24)
        permutation = torch.randperm(len(values), generator=torch.Generator().manual_seed(42))
        self.assertEqual(len(loader), 4)
        torch.testing.assert_close(torch.cat(list(loader)), values[permutation[24:120]])
        self.assertFalse(torch.equal(values[24:120], torch.cat(list(loader))))
        with self.assertRaises(ValueError):
            sampler.set_epoch(1)
        self.assertEqual(c.cursor(0)["parent_equivalent_step"], 12000)
        self.assertEqual(c.cursor(0)["parent_draw_offset"], 288000)
        self.assertEqual(c.cursor(12000)["parent_draw_offset"], 576000)
        final = c.cursor(20000)
        self.assertEqual((final["parent_draw_offset"], final["local_draw_offset"], final["parent_equivalent_step"]),
                         (768000, 480000, 32000))
        self.assertEqual(c.CHECKPOINT_STEPS, tuple(range(2000, 20001, 2000)))
        self.assertEqual(len(BoundedSampler(range(c.POPULATION))) // c.BATCH, 20000)
        with self.assertRaisesRegex(RuntimeError, "cursor"):
            c.cursor(20001)
        self.assertEqual(cosine_factor(0, c.WARMUP, c.STEPS), .1)
        self.assertEqual(cosine_factor(250, c.WARMUP, c.STEPS), 1.)
        self.assertGreater(cosine_factor(12000, c.WARMUP, c.STEPS), .25)
        self.assertEqual(cosine_factor(20000, c.WARMUP, c.STEPS), .25)
        param = torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.SGD([{"params": [param], "lr": c.MUON_LR},
                                     {"params": [torch.nn.Parameter(torch.ones(()))], "lr": c.ADAMW_LR}])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_factor(step, c.WARMUP, c.STEPS))
        for _ in range(c.STEPS):
            optimizer.step()
            scheduler.step()
        self.assertEqual(scheduler.last_epoch, c.STEPS)
        self.assertEqual(scheduler.get_last_lr(), [6.25e-6, 1.875e-6])


    def test_exact_zero_control_in_original_forward_scalar_assembly(self):
        # Execute the real decorated forward with a tiny synthetic backbone.
        import ast
        from pathlib import Path
        from types import SimpleNamespace
        from mibot.utils.expanded_flow import masked_flow_loss
        from mibot.utils.joint_expanded_loss import JointEndpointObjective
        from mibot.utils.model_utils import auto_cast

        path = Path(__file__).resolve().parents[1] / "mibot/models/VLA/XR1.py"
        source = ast.parse(path.read_text())
        model_class = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "xr1")
        methods = [node for node in model_class.body if isinstance(node, ast.FunctionDef)
                   and node.name in ("forward", "_repeat", "_unpad", "compute_choice_loss")]

        class Fixture(torch.nn.Module):
            training_repeat = 4
            async_train = False
            motion_focus_loss = None
            freq_coefficient = 1.
            n_choices = 2

            def __init__(self):
                super().__init__()
                self.slope = torch.nn.Parameter(torch.tensor(.17))
                self.beta = torch.distributions.Beta(.7, .8)
                std = torch.zeros(30, 60)
                std[:, :7] = 1
                self.reference = JointEndpointObjective(torch.zeros(30, 60), std)
                self.reference.step = c.PARENT_STEP
                self.cartesian = None

            @staticmethod
            def state_projector_choice(state):
                return state[:, :2]

            def vlm(self, *, input_ids, state_embeds, **kwargs):
                n = input_ids.shape[1]
                hidden = state_embeds[:1, None].expand(1, n, 2)
                cache = hidden[:, None]
                return SimpleNamespace(hidden_states=hidden, past_key_values=[(cache, cache)],
                                       position_ids=torch.arange(n)[None, None].expand(3, 1, n),
                                       attention_mask=torch.ones_like(input_ids, dtype=torch.bool))

            def action_projector_choice(self, hidden):
                return hidden[:, :1].expand(-1, 120) + self.slope

            def score_projector_choice(self, hidden):
                return hidden + self.slope

            state_projector = rotary_emb = staticmethod(lambda *args: args[0])

            def dit_forward(self, noisy, timestep, **kwargs):
                return noisy * self.slope

            @staticmethod
            def compute_flow_loss(pred, target, mask, weight, focus):
                return masked_flow_loss(pred, target, mask, None, focus, [6])[:2]

            def additional_training_loss(self, noisy, t, pred, action, mask, prefix, choice, score):
                terms = self.reference(noisy, t, pred, action, mask, prefix)
                if self.cartesian is not None:
                    q = torch.zeros(len(pred), 6, dtype=torch.float64)
                    delta = torch.zeros(len(pred), 3, 6, dtype=torch.float64)
                    terms.update(self.cartesian(noisy, t, pred, mask, q, delta, 999))
                return terms

        ns = dict(torch=torch, F=torch.nn.functional, auto_cast=auto_cast, ACTION_START_ID=100,
                  ACTION_END_ID=131, SCORE_ID=200)
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), ns)
        for node in methods:
            setattr(Fixture, node.name, ns[node.name])
        model = Fixture()
        action = torch.zeros(1, 30, 60)
        mask = torch.zeros_like(action, dtype=torch.int32)
        mask[..., :7] = 1
        batch = dict(input_ids=torch.tensor([[*range(100, 130), 200]]), action=action, action_mask=mask,
                     state=torch.ones(1, 1, 60), vlm_action_actual_length=torch.tensor([30]),
                     vlm_action_target=action[0], vlm_action_mask=mask[0])
        torch.manual_seed(77)
        control = model(dict(batch), return_loss=True)
        reference = (.5*control["loss_mse"] + control["loss_freq"] + .5*control["loss_l1"] +
                     .5*control["loss_score"] + control["endpoint_weight"]*control["loss_endpoint"])
        self.assertTrue(torch.equal(control["loss"], reference))
        self.assertNotIn("loss_fk", control)
        control_gradient = torch.autograd.grad(control["loss"], model.slope)[0]
        rng = torch.random.get_rng_state()
        torch.manual_seed(77)
        model.cartesian = CartesianObjective(chain_fixture(), torch.zeros(30, 60), torch.ones(30, 60),
                                             {"position": [.2]*3, "orientation": [.2]*3}, .02)
        fk = model(dict(batch), return_loss=True)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertTrue(torch.equal(fk["loss"], control["loss"] + fk["fk_weight"]*fk["loss_fk"]))
        self.assertFalse(torch.equal(torch.autograd.grad(fk["loss"], model.slope)[0], control_gradient))


class CheckpointTests(unittest.TestCase):
    def test_full_state_rejection_and_old_new_old_persistent(self):
        p = c.parent
        name, group = "model.weight", "adamw_decay"
        order = [[group, [name]]]
        spec = dict(parameter_order=order, groups=[dict(group_name=group, use_muon=False, lr=c.ADAMW_LR)])
        step = 1
        lr = c.ADAMW_LR * cosine_factor(step, c.WARMUP, c.STEPS)
        report = dict(policy=p.PRIMARY, inventory_sha256="b"*64, routing_sha256="e"*64, selected_keys_sha256="f"*64,
                      rows=[dict(name=name, shape=[2, 2], group=group)])
        old_recipe = dict(schema="xr1-joint-expanded-recipe-v2", experiment=p.EXPERIMENT,
                          policy=p.PRIMARY, action_contract=action_contract(), source_sha256="a"*64,
                          base_sha256=p.BASE_SHA, model_architecture_sha256="b"*64, async_train=False,
                          endpoint=p.ENDPOINT, optimizer_contract_sha256=p.digest(spec), effective_config_sha256="d"*64)
        old = old_binding(old_recipe, report, "d"*64)
        meta = {**old, "schema": ck.SCHEMA, "experiment": c.EXPERIMENT, "run_id": "joint-fk-001"}
        rng = {"python": (None,)*3, "numpy": (None,)*5, "torch": torch.get_rng_state(), "cuda": []}
        loop = {"fit_loop": {"epoch_loop.automatic_optimization.optim_progress":
                {"optimizer": {"step": {"total": {"completed": step}}}}}}
        st = {name: torch.full((2, 2), 2.)}
        opt = dict(param_groups=[dict(group_name=group, use_muon=False, lr=lr, initial_lr=c.ADAMW_LR,
                                      params=[0], step=step)],
                   state={0: dict(exp_avg=torch.zeros(2, 2), exp_avg_sq=torch.zeros(2, 2))})
        child = {ck.META_KEY: meta, "global_step": step, "state_dict": st, "loops": loop, "optimizer_states": [opt],
                 "lr_schedulers": [{"last_epoch": step, "_last_lr": [lr]}],
                 "joint_fk_cursor": c.cursor(step), "joint_fk_rng": rng, "joint_fk_optimizer_order": order,
                 "joint_fk_tensor_sha256": tensor_checksums(st)}
        self.assertEqual(ck.validate_checkpoint(child, meta, report, optimizer_spec=spec, cuda_rng_devices=0), step)
        final = copy.deepcopy(child)
        final["global_step"] = c.STEPS
        final["joint_fk_cursor"] = c.cursor(c.STEPS)
        completed = final["loops"]["fit_loop"]["epoch_loop.automatic_optimization.optim_progress"]
        completed["optimizer"]["step"]["total"]["completed"] = c.STEPS
        lr_end = c.ADAMW_LR * .25
        final["lr_schedulers"] = [dict(last_epoch=c.STEPS, _last_lr=[lr_end])]
        final["optimizer_states"][0]["param_groups"][0].update(step=c.STEPS, lr=lr_end)
        self.assertEqual(ck.validate_checkpoint(final, meta, report, optimizer_spec=spec, cuda_rng_devices=0), 20000)
        for cursor in (c.cursor(12000), dict(c.cursor(20000), parent_draw_offset=576000)):
            final["joint_fk_cursor"] = cursor
            with self.assertRaisesRegex(RuntimeError, "cursor"):
                ck.validate_checkpoint(final, meta, report, optimizer_spec=spec, cuda_rng_devices=0)
        for key in ("joint_fk_cursor", "lr_schedulers", "joint_fk_tensor_sha256"):
            tampered = copy.deepcopy(child)
            del tampered[key]
            with self.assertRaises((KeyError, RuntimeError)):
                ck.validate_checkpoint(tampered, meta, report, optimizer_spec=spec, cuda_rng_devices=0)
        with self.assertRaises(ValueError):
            reject_expanded_joint_checkpoint(child)
        old_state = {name: torch.ones(2, 2)}
        contract = replay_contract()
        parent_ckp = {META_KEY: old, "global_step": step, "state_dict": old_state, "loops": loop, "optimizer_states": [opt],
                      "lr_schedulers": [{"last_epoch": step}], "xr1_motion_replay_contract": contract,
                      "xr1_motion_replay": checkpoint_cursor(contract, step), RNG_KEY: rng, ORDER_KEY: order,
                      TENSOR_HASHES: tensor_checksums(old_state)}
        restore = ck.PersistentContinuationRestore(lambda _: torch.nn.Linear(2, 2, bias=False), "cpu",
                                                   lambda _: {p.PRIMARY: report}, cuda_rng_devices=0)
        a = restore.switch(parent_ckp, old, report, optimizer_spec=spec)
        self.assertIs(restore.switch(child, meta, report, optimizer_spec=spec), a)
        torch.testing.assert_close(a.weight, st[name])
        self.assertIs(restore.switch(parent_ckp, old, report, optimizer_spec=spec), a)
        torch.testing.assert_close(a.weight, old_state[name])
        with self.assertRaises(ValueError):
            restore.switch(child, old, report, optimizer_spec=spec)


class CPUReferenceOperatorTests(unittest.TestCase):
    def test_rmsnorm_rope_reference_forward_backward(self):
        from mibot.utils.joint_fk_cpu_reference import CPUReferenceRMSNorm, cpu_reference_rope
        x = torch.tensor([[[[1., 2., 3., 4.]]]], dtype=torch.bfloat16, requires_grad=True)
        norm = CPUReferenceRMSNorm(4)
        y = norm(x)
        expected = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
        self.assertTrue(torch.equal(y, expected))
        y.float().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(norm.weight.grad).all())
        q = x.detach().clone().requires_grad_()
        k = (2 * x.detach()).requires_grad_()
        cos, sin = torch.zeros(1, 1, 4), torch.ones(1, 1, 4)
        a, b = cpu_reference_rope(q, k, cos, sin)
        self.assertTrue(torch.equal(a, torch.tensor([[[[-3., -4., 1., 2.]]]], dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(b, 2*a))
        (a.float().sum() + b.float().sum()).backward()
        self.assertTrue(torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all())


class BoundedCPUProbeTests(unittest.TestCase):
    @staticmethod
    def packed_fixture():
        from mibot.utils.joint_fk_loss import AUX
        n = c.BATCH
        lengths = torch.arange(n, dtype=torch.int32) % 4 + 8
        offsets = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)))
        grids = torch.tensor([[1, 1, i % 3 + 1] for i in range(2*n)])
        n_patches = int(grids.prod(-1).sum())
        action = torch.arange(n*30*60, dtype=torch.float32).reshape(n, 30, 60) / 10000
        mask = torch.zeros_like(action, dtype=torch.int32)
        mask[..., :7] = 1
        mask[0, 7:, :6] = 0  # first sample cannot be a full-motion probe
        choice_rows = mask.bool().any(-1)
        raw = torch.arange(n*3*6, dtype=torch.float64).reshape(n, 3, 6)/1000
        raw[1] = 0  # second sample is stationary
        return dict(input_ids=torch.arange(int(offsets[-1]))[None],
                    position_ids=torch.arange(3*int(offsets[-1])).reshape(3, 1, -1),
                    cu_seq_lens_q=offsets, cu_seq_lens_k=offsets.clone(),
                    max_length_q=int(lengths.max()), max_length_k=int(lengths.max()),
                    action_segments=torch.stack((offsets[:-1], offsets[1:]), -1).long(),
                    action_vlm_condition_segments=torch.stack((offsets[:-1], offsets[1:]-1), -1).long(),
                    image_grid_thw=grids, pixel_values=torch.arange(n_patches*4).reshape(-1,4).float(),
                    action=action, action_mask=mask, state=torch.arange(n*60).reshape(n,1,60).float(),
                    vlm_action_actual_length=choice_rows.sum(1), vlm_action_target=action[choice_rows],
                    vlm_action_mask=mask[choice_rows], **{
                        AUX[0]:torch.arange(n*6,dtype=torch.float64).reshape(n,6)/100,
                        AUX[1]:raw, AUX[2]:torch.arange(n*4).reshape(n,4)})

    def test_select_extract_all_slots_and_negative_guards(self):
        from mibot.utils.joint_fk_cpu_reference import select_probe_slot, extract_packed_probe, cpu_probe_rows
        from mibot.utils.joint_fk_loss import AUX
        batch = self.packed_fixture()
        self.assertEqual(select_probe_slot(batch), 2)
        for slot in range(c.BATCH):
            probe = extract_packed_probe(batch, slot)
            start,end = batch["action_segments"][slot].tolist()
            self.assertTrue(torch.equal(probe["input_ids"], batch["input_ids"][:, start:end]))
            self.assertTrue(torch.equal(probe["position_ids"], batch["position_ids"][:,:,start:end]))
            self.assertEqual(probe["cu_seq_lens_q"].tolist(), [0,end-start])
            self.assertEqual(probe["action_segments"].tolist(), [[0,end-start]])
            self.assertEqual(probe["action_vlm_condition_segments"].tolist(), [[0,end-start-1]])
            patch_begin = int(batch["image_grid_thw"][:slot*2].prod(-1).sum())
            patch_end = int(batch["image_grid_thw"][:(slot+1)*2].prod(-1).sum())
            self.assertTrue(torch.equal(probe["pixel_values"], batch["pixel_values"][patch_begin:patch_end]))
            self.assertTrue(torch.equal(probe[AUX[2]], batch[AUX[2]][slot:slot+1]))
            self.assertEqual(len(probe["vlm_action_target"]), int(batch["vlm_action_actual_length"][slot]))
        broken = dict(batch, pixel_values=batch["pixel_values"][:-1])
        with self.assertRaisesRegex(ValueError, "patch count"):
            extract_packed_probe(broken, 2)
        broken = dict(batch, action_segments=batch["action_segments"].flip(0))
        with self.assertRaisesRegex(ValueError, "segments"):
            extract_packed_probe(broken, 2)
        rows = np.arange(c.BATCH*6).reshape(c.BATCH,6)
        np.testing.assert_array_equal(cpu_probe_rows(rows, 2, step=0, device="cpu", cuda_visible="", cuda_available=False), rows[2:3])
        for changes in (dict(step=1), dict(device="cuda"), dict(cuda_visible="0"), dict(cuda_available=True)):
            kwargs = dict(step=0, device="cpu", cuda_visible="", cuda_available=False) | changes
            with self.assertRaises(RuntimeError):
                cpu_probe_rows(rows, 2, **kwargs)

    def test_actual_production_collator_code_with_fixture_processor(self):
        # Execute the real collator even on a laptop without Transformers.
        # Only the processor boundary is a synthetic fixture; no model/weights.
        import importlib.util
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from mibot.utils.joint_fk_cpu_reference import extract_packed_probe
        from mibot.utils.joint_fk_loss import AUX

        class Processor:
            tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: [151669,151670,151671,151730])
            image_processor = SimpleNamespace(merge_size=1)

            def apply_chat_template(self, messages, **kwargs):
                slot = messages[0]["slot"]
                grids = torch.tensor([[1, 1, slot % 3 + 1], [1, 1, (slot+1) % 4 + 1]])
                counts = grids.prod(-1).tolist()
                tokens = [151644] + [151655]*counts[0] + [151644] + [151655]*counts[1]
                tokens += [151644, 151670, 151644, 151671, 151672, 151669]
                pixels = torch.arange(sum(counts)*4).reshape(-1,4).float()+slot*100
                return dict(input_ids=torch.tensor([tokens]), pixel_values=pixels, image_grid_thw=grids)

        path = Path(__file__).resolve().parents[1] / "mibot/data/collate/custom_collate.py"
        spec = importlib.util.spec_from_file_location("cpu_probe_real_collator_fixture", path)
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(
                AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: Processor()))}):
            spec.loader.exec_module(mod)
            pack = mod.CustomCollate(strict_samples=True, expected_views=2)
        fixture = self.packed_fixture()
        samples = []
        for i in range(c.BATCH):
            action, mask = fixture["action"][i], fixture["action_mask"][i]
            valid = mask.bool().any(-1)
            samples.append(dict(messages=[{"slot": i}], action=action, action_mask=mask,
                                state=fixture["state"][i], vlm_action_target=action[valid],
                                vlm_action_mask=mask[valid], vlm_action_actual_length=int(valid.sum()),
                                **{k:fixture[k][i] for k in AUX}))
        full = pack(samples)
        for slot in range(c.BATCH):
            single, direct = extract_packed_probe(full, slot), pack([samples[slot]])
            self.assertEqual(set(single), set(direct))
            for k, v in direct.items():
                if isinstance(v, torch.Tensor):
                    self.assertTrue(torch.equal(v, single[k]), k)
                else:
                    self.assertEqual(v, single[k], k)

    def test_batch24_repeat4_real_shape_output_objective_gradients(self):
        from mibot.utils.joint_fk_cpu_reference import perturbation_context, perturbation_gradients
        from mibot.utils.joint_fk_loss import AUX, output_gradient_norm
        from mibot.utils.expanded_flow import masked_flow_loss
        from mibot.utils.doosan_motion_loss import motion_multipliers, validate_motion_profile
        batch = self.packed_fixture()
        action, mask, q, raw = perturbation_context(batch)
        self.assertEqual(tuple(action.shape), (96,30,60))
        self.assertEqual(action.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(q[8:12], batch[AUX[0]][2:3].expand(4,-1)))
        obj = CartesianObjective(chain_fixture(), torch.zeros(30,60), torch.ones(30,60),
                                 dict(position=[.1]*3, orientation=[.1]*3), .05)
        for error in (.01, 1.):
            measured = perturbation_gradients(obj, action, mask, q, raw, error,
                                              validate_motion_profile(c.parent.MOTION))
            self.assertTrue(all(math.isfinite(x) and x > 0 for x in measured.values()))
            v = action.float().clone()
            v[:, :, :6] += error
            v.requires_grad_()
            focus = motion_multipliers(mask, prefix_length=0, profile=validate_motion_profile(c.parent.MOTION))
            mse, frequency, _ = masked_flow_loss(v, action, mask, None, focus, [6,17,18,19])
            fk = obj(torch.zeros_like(v), v.new_zeros((len(v),1,1)), v, mask, q, raw, 0)["loss_fk"]
            self.assertGreater(output_gradient_norm(.5*mse, v), 0)
            self.assertGreater(output_gradient_norm(fk, v), 0)
            (.5*mse + frequency + .05*fk).backward()
            self.assertTrue(torch.isfinite(v.grad).all())
