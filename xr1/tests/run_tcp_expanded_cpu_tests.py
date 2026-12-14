#!/usr/bin/env python3
"""CPU-only suites. Framework reports full-stack skips separately from Torch fixtures."""
import argparse
import ast
import copy
import importlib
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "xr1"))
from mibot.utils import tcp_expanded_contract as c

MODEL_FILE = ROOT / "xr1/mibot/models/VLA/XR1.py"


class NumpyTests(unittest.TestCase):
    def test_reference_and_geodesic(self):
        sys.path.insert(0, str(c.KIT / "reference/evaluator"))
        from metrics import selftest, rotation_path, row_metrics
        selftest()
        self.assertAlmostEqual(rotation_path(np.array([[0, 0, np.pi]]), np.zeros((1, 3)))[-1], 180)
        pred = np.zeros((30, 60))
        mask = np.ones_like(pred, dtype=bool)
        mask[2, 0] = False
        truth = pred.copy()
        truth[2] = np.nan
        self.assertEqual(row_metrics(pred, truth, mask)["valid_contiguous_motion_rows"], 2)

    def test_independent_flow_and_normalization_oracle(self):
        clean = np.arange(60, dtype=np.float64).reshape(1, 10, 6)
        noise = clean[::-1] + 42
        t = np.array([0.0, 0.5, 0.999999])[:, None, None]
        x = (1 - t) * noise + t * clean
        v = clean - noise
        np.testing.assert_allclose(x + (1 - t) * v, np.broadcast_to(clean, x.shape))
        scale = np.arange(60).reshape(10, 6) / 100 + 1e-6
        mean = np.linspace(-1, 1, 60).reshape(10, 6)
        physical = clean * scale + mean
        np.testing.assert_allclose((physical - mean) / scale, clean, atol=1e-10)
        self.assertGreater(np.linalg.norm(scale[2:10, 3:6]), np.linalg.norm(scale[:8, 3:6]))

    def test_source_for_legacy_and_december(self):
        from tools.prepare_tcp_expanded import verify_source
        verify_source()
        if not (ROOT / ".git").exists():
            self.skipTest("Git comparison ran on the reviewed checkout; snapshot is checked by PACKAGE.sha256")
        parent = subprocess.check_output(["git", "show", f"{c.PARENT}:xr1/mibot/models/VLA/XR1.py"]).decode()
        dec = subprocess.check_output(["git", "show", f"{c.DECEMBER}:xr1/mibot/models/VLA/XR1.py"]).decode()
        source = MODEL_FILE.read_text()
        self.assertIn("noisy_action = (1 - timestep) * noise + timestep * action", parent)
        self.assertIn("target = action - noise", dec)
        self.assertIn("contiguous.min()", dec)
        self.assertNotIn("contiguous.min()", source)
        for method in ("generate", "_generate", "compute_flow_loss", "dit_forward", "_repeat"):
            self.assertEqual(ast.dump(method_ast(parent, method)), ast.dump(method_ast(source, method)))

    def test_archived_data_provenance(self):
        hist = c.KIT / "historical"
        ref = c.manifest(hist / "stage3_artifacts.sha256")
        self.assertEqual(ref["train_only.sbatch"], c.sha(hist / "historical_train_only.sbatch"))
        self.assertEqual(ref["schedules/natural/sample_global_indices.npy"], c.SCHEDULE_SHA)
        rows = c.read(hist / "train_episode_inventory.json")
        masks = c.read(ROOT / "xr1/experiments/motion_focus_v1/motion_focus_manifest.json")["train_episode_records"]
        self.assertEqual(len(rows), 255)
        self.assertEqual(sum(r["num_frames"] for r in rows), 289703)
        self.assertEqual(sum(len(r["invalid_action_indices"]) - 1 for r in masks), 27)
        self.assertEqual([(r["relative_episode"], r["num_frames"], r["global_offset"]) for r in masks],
                         [(r["relative_episode"], r["num_frames"], r["global_offset"]) for r in rows])
        self.assertFalse(any("test" in Path(r["relative_episode"]).parts for r in rows))

    def test_receipt_checksum_exclusive(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "receipt.json"
            c.exclusive_json(path, {"sealed_test_opened": False})
            with self.assertRaises(FileExistsError):
                c.exclusive_json(path, {"sealed_test_opened": True})
            c.write_sidecar(path)
            self.assertEqual(c.verify_sidecar(path), path)
            path.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
                c.verify_sidecar(path)

    def test_historical_evidence_is_separate_from_explicit_new_async(self):
        from unittest.mock import patch
        from tools.prepare_tcp_expanded import effective_evidence, new_effective_config

        model = {"model": {"async_train": False}, "data": {}}
        with tempfile.TemporaryDirectory() as work, patch.object(c, "HIST", Path(work)):
            path = Path(work) / "effective_model_data_config.json"
            c.exclusive_json(path, model)
            self.assertIsNone(effective_evidence(model, "Current inherited async is false"))
            observed = f"EFFECTIVE_MODEL_DATA_CONFIG_SHA256={c.sha(path)}"
            self.assertEqual(effective_evidence(model, observed)["sha256"], c.sha(path))
            different = {"model": {"async_train": True}, "data": {}}
            with self.assertRaisesRegex(RuntimeError, "differs"):
                effective_evidence(different, observed)
        old = {"model": {"type": "DoosanFreshMotionRunner", "params": {
            "model": {"async_train": True}, "motion_experiment": {}}}, "data": {}}
        with patch.object(c, "validate_model_data") as validate:
            config = new_effective_config(old)
        validate.assert_called_once_with(config)
        self.assertIs(old["model"]["params"]["model"]["async_train"], True)
        self.assertIs(config["model"]["params"]["model"]["async_train"], False)
        self.assertEqual(config["model"]["type"], c.RUNNER_TYPE)
        self.assertEqual(config["trainer"]["stop_after_seconds"], 83700)


def method_ast(source, name, class_name="xr1"):
    model = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == name)


def methods(source, names):
    # Execute exact method bodies using synthetic upstream dependencies. Token, vision
    # and checkpoint integration are exercised separately in the qualified environment.
    import torch
    from mibot.utils.doosan_motion_loss import masked_weighted_mean, motion_multipliers

    namespace = dict(torch=torch, F=torch.nn.functional, random=random, ACTION_START_ID=9, ACTION_END_ID=10,
                     SCORE_ID=11, masked_weighted_mean=masked_weighted_mean,
                     motion_multipliers=motion_multipliers)
    for name in names:
        fn = method_ast(source, name)
        fn.decorator_list = []
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "<XR1 source method>", "exec"), namespace)
    return {name: namespace[name] for name in names}


class TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.set_num_threads(1)

    def test_selected_gradient_gate_accepts_connected_zero(self):
        from types import SimpleNamespace

        t = self.torch
        path = ROOT / "xr1/mibot/models/runner/doosan_tcp_expanded_runner.py"
        hook = method_ast(path.read_text(), "on_before_optimizer_step", c.RUNNER_TYPE)
        namespace = dict(torch=t, c=c, DIAGNOSTIC_STEPS=(0, 15, 63))
        exec(compile(ast.Module(body=[hook], type_ignores=[]), str(path), "exec"), namespace)
        check = namespace[hook.name]
        param = t.nn.Parameter(t.ones(2))
        runner = SimpleNamespace(selected_parameters=(("choice", param),), global_step=0)
        param.grad = t.zeros_like(param)
        check(runner, None)
        self.assertEqual(runner.startup_gradient_norms.tolist(), [0])
        param.grad[:] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            check(runner, None)
        param.grad = None
        with self.assertRaisesRegex(RuntimeError, "Missing required supervised gradient"):
            check(runner, None)

    def test_reconstruct_and_near_zero_rotation_gradients(self):
        from mibot.utils.tcp_expanded_loss import reconstruct_clean, so3_exp
        t = self.torch
        actions = t.rand(3, 5, 6)
        noise = t.randn_like(actions)
        timestep = t.tensor([0.0, 0.45, 0.999999])[:, None, None]
        velocity = (actions - noise).detach().requires_grad_()
        clean = reconstruct_clean((1 - timestep) * noise + timestep * actions, timestep, velocity)
        t.testing.assert_close(clean, actions)
        clean.sum().backward()
        t.testing.assert_close(velocity.grad, (1 - timestep).expand_as(velocity))
        omega = t.tensor([[0.0, 0.0, 0.0], [1e-10, 0.0, 0.0]], requires_grad=True)
        so3_exp(omega)[:, 1, 2].sum().backward()
        self.assertTrue(t.isfinite(omega.grad).all())
        t.testing.assert_close(omega.grad[:, 0], -t.ones(2))
        a, b = so3_exp(t.tensor([[0.4, 0.0, 0.0], [0.0, 0.5, 0.0]]))
        self.assertFalse(t.allclose(a @ b, b @ a))

    def test_suffix_scaling_and_internal_masks(self):
        from mibot.utils.tcp_expanded_loss import trajectory_losses
        t = self.torch
        mean = t.zeros(30, 60)
        std = t.ones_like(mean) * 0.02
        std[4:12, 0] = t.linspace(0.01, 0.03, 8)
        noisy = t.zeros(8, 26, 60)
        velocity = t.zeros_like(noisy)
        truth = t.zeros_like(noisy)
        mask = t.zeros_like(noisy, dtype=t.bool)
        mask[..., :7] = True
        mask[:, 2, 1] = False
        mask[:, 3, 3] = False
        truth[:, 2, 1] = float("nan")
        truth[:, 3, 3] = float("inf")
        velocity[:, :8, 0] = 1
        velocity.requires_grad_()
        truth[:, :, 6] = 1  # Release labels are excluded from the new motion objective.
        step = t.zeros(8, 1, 1)
        trans, rot, counts = trajectory_losses(noisy, step, velocity, truth, mask, mean, std, 4)
        scale = std[4:12, 0].numpy() + 1e-6
        ratio = np.array([scale[:h].sum() / np.linalg.norm(scale[:h]) for h in (3, 5, 8)])
        self.assertAlmostEqual(float(trans), float(np.mean((ratio - .5) / 2)), places=5)
        self.assertEqual(float(rot), 0)
        self.assertEqual(int(counts["trajectory_h3_rotation_windows"]), 8)
        self.assertEqual(int(counts["trajectory_h5_rotation_windows"]), 0)
        self.assertEqual(int(counts["trajectory_h8_translation_axes"]), 16)
        (trans + rot).backward()
        self.assertTrue(t.isfinite(velocity.grad).all())
        self.assertEqual(int(t.count_nonzero(velocity.grad[:, :, 6])), 0)
        self.assertEqual(int(t.count_nonzero(velocity.grad[:, 2, 1])), 0)
        blank = t.zeros_like(mask)
        zero_translation, zero_rotation, _ = trajectory_losses(noisy, step, velocity, truth, blank, mean, std, 4)
        self.assertEqual(float(zero_translation + zero_rotation), 0)
        self.assertEqual(int(t.count_nonzero(t.autograd.grad(zero_translation + zero_rotation, velocity)[0])), 0)

    def test_trajectory_rotation_against_independent_numpy_chord(self):
        from mibot.utils.tcp_expanded_loss import trajectory_losses
        import importlib.util
        spec = importlib.util.spec_from_file_location("tcp_ref_metrics", c.KIT / "reference/evaluator/metrics.py")
        metrics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metrics)
        t = self.torch
        noisy = t.zeros(1, 30, 60)
        target = t.zeros_like(noisy)
        std = t.ones(30, 60) * 0.02
        v = t.zeros_like(noisy)
        v[0, :2, 3:6] = t.tensor([[8, 0, 0], [0, 9, 0]])
        target[0, :2, 3:6] = v[0, :2, 3:6].flip(0)
        v.requires_grad_()
        mask = t.ones_like(noisy, dtype=t.bool)
        _, rot, _ = trajectory_losses(noisy, t.zeros(1, 1, 1), v, target, mask, t.zeros_like(std), std, 0)
        theta = np.deg2rad(metrics.rotation_path(v.detach().numpy()[0, :2, 3:6] * 0.020001,
                                                  target.numpy()[0, :2, 3:6] * 0.020001)[-1])
        values = [(2*np.sin(theta/2)/(0.020001*np.sqrt(3*h)))**2 for h in (3, 5, 8)]
        self.assertAlmostEqual(float(rot), np.mean(np.sqrt(1 + np.array(values)) - 1), places=6)
        self.assertTrue(t.isfinite(t.autograd.grad(rot, v)[0]).all())

    def test_frequency_no_leakage_and_gripper_remains_supervised(self):
        from mibot.utils.tcp_expanded_loss import masked_flow_loss
        t = self.torch
        initial = t.zeros(2, 30, 60)
        truth = t.zeros_like(initial)
        mask = t.zeros_like(initial, dtype=t.bool)
        mask[..., :7] = True
        mask[:, 7, 0] = False
        mask[1, 26:, :6] = False
        initial[:, 5, 0] = 3
        initial[:, 5, 1] = 1
        truth[:, :, 6] = 1
        raw_weight = t.ones_like(initial)
        output = []
        for invalid in (0.0, float("nan"), float("inf")):
            pred = t.where(mask, initial, invalid).requires_grad_()
            target = t.where(mask, truth, invalid)
            result = masked_flow_loss(pred, target, mask, t.where(mask, raw_weight, invalid), None, [17, 18, 19])
            mse, frequency, counts = result
            grad, = t.autograd.grad(mse + frequency, pred)
            output.append((mse, frequency, counts, grad))
            self.assertEqual(int(counts), 5)
            self.assertGreater(float(frequency), 0)
            self.assertTrue(t.isfinite(grad).all())
            self.assertEqual(int(t.count_nonzero(grad[~mask])), 0)
            self.assertNotEqual(int(t.count_nonzero(grad[..., 6])), 0)
        for result in output[1:]:
            for a, b in zip(output[0], result, strict=True):
                t.testing.assert_close(a, b, atol=0, rtol=0)
        pred = initial.clone().requires_grad_()
        pred.data[0, 0, 0] = float("inf")
        with self.assertRaises(FloatingPointError):
            masked_flow_loss(pred, truth, mask, raw_weight, None, [])

    def test_choice_mask_invariance_and_old_behavior(self):
        import types
        t = self.torch
        source = MODEL_FILE.read_text()
        choice = methods(source, ["compute_choice_loss"])["compute_choice_loss"]
        plain = types.SimpleNamespace(n_choices=5)
        opted = types.SimpleNamespace(n_choices=5, tcp_expanded_objective=True)
        t.manual_seed(7)
        pred = t.rand(3, 5, 60)
        target = t.rand(3, 60)
        score = t.rand(2, 5)
        mask = t.zeros(3, 60, dtype=t.bool)
        mask[:, :7] = True
        lengths = t.tensor([2, 1])
        baseline = choice(plain, pred.flatten(1), score, target, mask, lengths)
        p = t.where(mask[:, None], pred, float("nan")).requires_grad_()
        s = score.clone().requires_grad_()
        current = choice(opted, p.flatten(1), s, t.where(mask, target, float("inf")), mask, lengths)
        for a, b in zip(baseline, current, strict=True):
            t.testing.assert_close(a, b, atol=0, rtol=0)
        grads = t.autograd.grad(sum(current), (p, s))
        self.assertTrue(all(t.isfinite(g).all() for g in grads))
        self.assertEqual(int(t.count_nonzero(grads[0].masked_select(~mask[:, None].expand_as(p)))), 0)

    def test_exact_parent_forward_with_repeats_and_optional_prefix(self):
        from unittest.mock import patch
        from mibot.utils.tcp_expanded_loss import ExpandedObjective
        t = self.torch
        names = ["forward", "_repeat", "compute_flow_loss", "compute_choice_loss"]
        current = methods(MODEL_FILE.read_text(), names)
        if (ROOT / ".git").exists():
            previous = methods(subprocess.check_output(
                ["git", "show", f"{c.PARENT}:xr1/mibot/models/VLA/XR1.py"]).decode(), names)
        else:
            previous = None

        class VLMResult:
            hidden_states = t.ones(1, 4, 2)
            past_key_values = []
            position_ids = t.zeros(3, 2, 2, dtype=t.long)
            attention_mask = t.ones(2, 2, dtype=t.bool)

        class FakeBase:
            training = True
            training_repeat = 4
            n_choices = 5
            motion_focus_loss = (2.0, 1.25, 0.75)
            freq_coefficient = 1.0
            freq_excluded_dims = [17, 18, 19]
            beta = type("FixedT", (), {"sample": lambda self, shape: t.full(shape, .4)})()

            def __init__(self, async_train):
                self.async_train = async_train
                self.forward_calls = self.generations = 0

            def _unpad(self, k, p, a, segments):
                return k, p, a

            def rotary_emb(self, *args):
                return None

            def _random_mask_prefix(self, mask, *_):
                return mask

            def state_projector_choice(self, state):
                return state

            def state_projector(self, state):
                return state

            def action_projector_choice(self, inputs):
                return inputs[:, :1].repeat(1, 300)

            def score_projector_choice(self, inputs):
                return inputs[:, :1].repeat(1, 5)

            def vlm(self, **kwargs):
                return VLMResult()

            def dit_forward(self, action, step, **kwargs):
                self.forward_calls += 1
                self.delivery = (step.shape, tuple(action.shape), kwargs["prefix_length"])
                return action * 0.1

            def _generate(self, noise, kwargs):
                self.generations += 1
                return noise

        old = type("Old", (FakeBase,), previous or current)
        new = type("New", (FakeBase,), current)
        batch = dict(input_ids=t.tensor([[9, 11, 9, 11]]), action=t.ones(2, 30, 60),
                     state=t.zeros(2, 1, 60), action_mask=t.ones(2, 30, 60, dtype=t.int32),
                     vlm_action_actual_length=t.tensor([1, 1]), vlm_action_target=t.ones(2, 60),
                     vlm_action_mask=t.ones(2, 60, dtype=t.int32))
        for async_train in (False, True):
            with patch("random.random", return_value=.1), patch("random.randint", return_value=4):
                first, second = old(async_train), new(async_train)
                t.manual_seed(1)
                one = first.forward(dict(batch), return_loss=True)
                t.manual_seed(1)
                two = second.forward(dict(batch), return_loss=True)
                for key in one:
                    t.testing.assert_close(one[key], two[key], atol=0, rtol=0)
                second.tcp_expanded_objective = ExpandedObjective(t.zeros(30, 60), t.ones(30, 60), maximum=0)
                t.manual_seed(1)
                zero = second.forward(dict(batch), return_loss=True)
                self.assertNotIn("loss_trajectory", zero)
                t.testing.assert_close(zero["loss_mse"], two["loss_mse"], atol=0, rtol=0)
                self.assertEqual(second.delivery, (t.Size([8, 1, 1]), (8, 30, 60), 4 if async_train else 0))
                self.assertEqual(second.forward_calls, 2)
                self.assertEqual(second.generations, 2 if async_train else 0)
                second.tcp_expanded_objective.observe_eligibility = True
                t.manual_seed(1)
                observed = second.forward(dict(batch), return_loss=True)
                self.assertNotIn("loss_trajectory", observed)
                self.assertEqual(observed["trajectory_h8_rotation_windows"].dtype, t.int64)
                self.assertEqual(int(observed["trajectory_h8_rotation_windows"]), 8)
                second.tcp_expanded_objective.maximum = .1
                second.tcp_expanded_objective.step = 2000
                t.manual_seed(1)
                weighted = second.forward(dict(batch), return_loss=True)
                self.assertIn("loss_trajectory", weighted)
                t.testing.assert_close(weighted["loss"], zero["loss"] + .1*weighted["loss_trajectory"])

    def test_sampler_order_and_terminal_mask(self):
        from tools.prepare_tcp_expanded import permutation_identity
        from mibot.utils.doosan_motion_focus import MotionFocusPlan
        values = np.arange(48, dtype=np.int64)[::-1]
        one = permutation_identity(values)
        self.assertEqual(one, permutation_identity(values))
        self.assertNotEqual(one["positions_sha256"], one["global_indices_sha256"])
        plan = MotionFocusPlan.__new__(MotionFocusPlan)
        with tempfile.TemporaryDirectory() as directory:
            plan._root = Path(directory)
            path = plan._root / "train.json"
            path.touch()
            plan.records = {path.name: dict(num_frames=6, invalid_action_indices=[2, 5])}
            mask = plan.apply_action_mask(path, 1, 5, np.ones((30, 60), dtype=np.int32))
        np.testing.assert_array_equal(mask[1, :7], [0, 0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(mask[4, :7], [0, 0, 0, 0, 0, 0, 1])

    def test_policy_exact_boundary_and_legacy_group_routing(self):
        from mibot.utils.tcp_expanded_policy import POLICIES, apply_policy, describe_policy, promote_selected
        from mibot.utils.doosan_fresh_optimizer import route_last_n

        t = self.torch
        module = t.nn.Module
        linear = lambda: t.nn.Linear(2, 2, dtype=t.bfloat16)
        model = module()
        model.vlm, model.dit = module(), module()
        model.vlm.model = module()
        visual, lang = module(), module()
        model.vlm.model.visual, model.vlm.model.language_model = visual, lang
        visual.blocks, lang.layers, model.dit.layers = (
            t.nn.ModuleList(linear() for _ in range(k)) for k in (24, 36, 36))
        visual.merger, visual.deepstack_merger_list = linear(), t.nn.ModuleList([linear()])
        lang.norm = t.nn.LayerNorm(2, dtype=t.bfloat16)
        lang.embed_tokens = linear()
        model.vlm.lm_head = lang.embed_tokens
        for name in ("state_projector", "action_projector", "action_output_layer", "t_embedder", "t_projector", "sink",
                     "state_projector_choice", "action_projector_choice", "score_projector_choice"):
            setattr(model, name, linear())
        params = dict(model.named_parameters(remove_duplicate=False))
        base = apply_policy(model, "last1_original")
        for policy in POLICIES:
            selected = apply_policy(model, policy)
            self.assertTrue(base <= selected)
            self.assertFalse(any("deepstack" in n or "embed_tokens" in n or "lm_head" in n for n in selected))
        selected = apply_policy(model, c.PRIMARY)
        promote_selected(model, selected)
        report = describe_policy(params, c.PRIMARY, total_elements=sum(p.numel() for p in model.parameters()),
                                 aliases=[["vlm.lm_head.weight", "vlm.model.language_model.embed_tokens.weight"]])
        _, baseline_route = route_last_n([("model." + n, p) for n, p in model.named_parameters()], last_n=2)
        self.assertEqual(report["routing_sha256"], baseline_route["sha256"])
        self.assertEqual(next(row["group"] for row in report["rows"] if row["name"] == "model.dit.layers.34.weight"),
                         "muon_hidden_matrix")
        model.action_projector_choice.weight = visual.deepstack_merger_list[0].weight
        with self.assertRaises(RuntimeError):
            apply_policy(model, c.PRIMARY)

    def test_checkpoints_and_persistent_restore(self):
        from mibot.utils.tcp_expanded_checkpoint import (
            META_KEY, PersistentExpandedRestore, install_partial_state, replay_contract, validate_checkpoint)
        from mibot.utils.doosan_replay import checkpoint_cursor
        t = self.torch

        class Toy(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = t.nn.Parameter(t.tensor([2.0], dtype=t.bfloat16))
                self.z = t.nn.Parameter(t.tensor([3.0], dtype=t.bfloat16))

            def forward(self):
                return self.w.float() + self.z.float()

        def report(name, label):
            return dict(policy=label, inventory_sha256=label, selected_keys_sha256=label, routing_sha256=label,
                        rows=[dict(name=f"model.{name}", shape=[1], group="adamw_decay")])

        def ck(weights, name, label):
            meta = dict(policy=label, base_sha256="base", architecture_sha256="arch")
            return meta, {META_KEY: meta, "global_step": 2, "state_dict": {f"model.{name}": t.tensor([weights])},
                          "optimizer_states": [{"param_groups": [{"params": [0], "step": 2,
                          "group_name": "adamw_decay", "use_muon": False}],
                          "state": {0: {"exp_avg": t.zeros(1), "exp_avg_sq": t.zeros(1)}}}],
                          "lr_schedulers": [{"last_epoch": 2}], "loops": {"fit_loop": {
                              "epoch_loop.automatic_optimization.optim_progress": {
                                  "optimizer": {"step": {"total": {"completed": 2}}}}}},
                          "xr1_tcp_optimizer_order": [["adamw_decay", [f"model.{name}"]]],
                          "xr1_motion_replay_contract": replay_contract(),
                          "xr1_tcp_rng": dict(python=random.getstate(), numpy=np.random.get_state(),
                                              torch=t.get_rng_state(), cuda=[t.get_rng_state()]),
                          "xr1_motion_replay": checkpoint_cursor(replay_contract(), 2)}

        first, second = report("w", c.PRIMARY), report("z", "test_inventory")
        a_meta, a = ck(10.0, "w", c.PRIMARY)
        _, b = ck(20.0, "w", c.PRIMARY)
        z_meta, z = ck(30.0, "z", "test_inventory")
        builds = []
        def base_factory(meta):
            builds.append(meta)
            return Toy()
        restore = PersistentExpandedRestore(base_factory, "cpu", lambda _: {c.PRIMARY: first, "test_inventory": second})
        vals = [float(restore.switch(x, a_meta, first)()) for x in (a, b, a)]
        self.assertEqual(vals, [13, 23, 13])
        self.assertEqual(len(builds), 1)
        self.assertEqual(float(restore.switch(z, z_meta, second)()), 32)
        self.assertEqual(float(restore.switch(a, a_meta, first)()), 13)
        self.assertEqual(len(builds), 3)
        self.assertEqual(validate_checkpoint(a, a_meta, first, resumable=True), 2)
        for bad in (t.tensor([float("nan")]), t.ones(1, dtype=t.bfloat16), t.zeros(2)):
            broken = copy.deepcopy(a)
            broken["state_dict"]["model.w"] = bad
            with self.assertRaises(RuntimeError):
                restore.switch(broken, a_meta, first)
        broken = copy.deepcopy(a)
        broken.pop(META_KEY)
        with self.assertRaises(RuntimeError):
            validate_checkpoint(broken, a_meta, first)
        broken = copy.deepcopy(a)
        broken["optimizer_states"][0]["state"][0]["exp_avg"][0] = float("inf")
        with self.assertRaisesRegex(RuntimeError, "Nonfinite optimizer"):
            validate_checkpoint(broken, a_meta, first)
        wrapper = t.nn.Module()
        wrapper.model = Toy()
        wrapper.model.w.data = wrapper.model.w.float()
        wrapper.model.z.requires_grad_(False)
        install_partial_state(wrapper, first["rows"])
        self.assertEqual(set(wrapper.state_dict()), {"model.w"})
        wrapper.load_state_dict(b["state_dict"])
        self.assertEqual(float(wrapper.model()), 23)
        self.assertEqual(set(Toy().state_dict()), {"w", "z"})


class FullFramework(unittest.TestCase):
    def test_real_optimizer_one_update(self):
        import torch
        from mibot.utils.tcp_expanded_policy import build_optimizer, describe_policy, optimizer_contract, BASE_ROOTS, POLICIES
        from mibot.utils.tcp_expanded_checkpoint import validate_optimizer_state

        params = {name + ".weight": torch.nn.Parameter(torch.ones(2, 2))
                  for name in BASE_ROOTS + POLICIES[c.PRIMARY]}
        report = describe_policy(params, c.PRIMARY, total_elements=sum(p.numel() for p in params.values()), aliases=[])
        optimizer = build_optimizer([("model." + n, p) for n, p in params.items()], c.PRIMARY, report)
        config = optimizer_contract(optimizer)
        self.assertEqual(config["backend"], "pytorch-optimizer==4.1.0")
        historical = c.read(c.KIT / "historical/provenance.json")["checkpoint_optimizer_groups"]
        units = [{k: v for k, v in g.items() if k not in ("step", "initial_lr", "lr", "parameter_tensor_count")}
                 | {"lr": g["initial_lr"]} for g in historical]
        self.assertEqual(config["groups"], units)
        obj = sum(p.square().sum() for p in params.values())
        obj.backward()
        optimizer.step()
        ids = {id(p): "model." + n for n, p in params.items()}
        order = {g["group_name"]: [ids[id(p)] for p in g["params"]] for g in optimizer.param_groups}
        validate_optimizer_state(optimizer.state_dict(), order, report["rows"], 1, check_values=True)
        self.assertTrue(all(not torch.equal(p, torch.ones_like(p)) for p in params.values()))

    def test_registry_and_real_forward_imports(self):
        from mibot.models.runner.doosan_tcp_expanded_runner import DoosanTCPExpandedRunner
        from mibot.models.runner.doosan_compact_runner import DoosanCompactRunner
        from mibot.models.runner.doosan_fresh_runner import DoosanFreshMotionRunner
        from mibot.models import MIMODEL
        self.assertIs(MIMODEL.get("DoosanTCPExpandedRunner"), DoosanTCPExpandedRunner)
        self.assertTrue(issubclass(DoosanTCPExpandedRunner, DoosanCompactRunner))
        self.assertIs(MIMODEL.get("DoosanFreshMotionRunner"), DoosanFreshMotionRunner)

    def test_lightning_step_logging_and_numbered_and_graceful_saves(self):
        import torch
        from lightning import Trainer
        from lightning.pytorch.callbacks import Callback, ModelCheckpoint
        from lightning.pytorch.loggers import CSVLogger
        from torch.utils.data import DataLoader
        from mibot.models.runner.doosan_tcp_expanded_runner import DoosanTCPExpandedRunner
        from mibot.utils.tcp_expanded_checkpoint import install_partial_state, validate_checkpoint
        from mibot.utils.tcp_expanded_loss import ExpandedObjective
        from mibot.utils.tcp_expanded_policy import BASE_ROOTS, POLICIES, build_optimizer, describe_policy, optimizer_contract

        class Fixture(torch.nn.Module):
            freq_coefficient = 1.0

            def __init__(self):
                super().__init__()
                self.tcp_expanded_objective = ExpandedObjective(torch.zeros(30, 60), torch.ones(30, 60))
                self.calls = 0
                for root in BASE_ROOTS + POLICIES[c.PRIMARY]:
                    names = root.split(".")
                    module = self
                    for part in names[:-1]:
                        if part not in module._modules:
                            module.add_module(part, torch.nn.Module())
                        module = module.get_submodule(part)
                    module.add_module(names[-1], torch.nn.Linear(2, 2, bias=False))
                self.action_projector_choice.weight.detach().zero_()

            def forward(self, batch, return_loss=False):
                self.calls += 1
                action = batch.pop("action")
                mask = batch.pop("action_mask")
                weight = self.action_projector_choice.weight
                shared = sum(p.sum() for p in self.parameters() if p is not weight)
                flow = (shared + 0 * weight.sum()).expand_as(action)
                choice, score = shared * 2, shared * 3
                losses = dict(loss_mse=flow.square().mean(), loss_freq=flow.abs().mean(),
                              loss_l1=choice.square(), loss_score=score.square())
                objective = self.tcp_expanded_objective
                losses.update(objective(torch.zeros_like(action), torch.zeros(len(action), 1, 1),
                                        flow, action, mask, 0))
                if objective.diagnostic:
                    objective.probes = {"flow": flow, "choice": choice, "score": score}
                losses.update(loss=.5*losses["loss_mse"] + losses["loss_freq"]
                              + .5*losses["loss_l1"] + .5*losses["loss_score"],
                              supervised_gripper_rows=mask[..., 6].sum())
                return losses

        class Runner(DoosanTCPExpandedRunner):
            def configure_model(self):
                self.model = model
                install_partial_state(self, report["rows"])

        class ObserveBatch(Callback):
            observed = 0

            def on_train_batch_end(self, trainer, runner, outputs, batch, batch_idx):
                self.observed += 1
                self.assertions(outputs, batch, runner)

        model = Fixture()
        named = dict(model.named_parameters())
        report = describe_policy(named, c.PRIMARY, total_elements=sum(p.numel() for p in named.values()), aliases=[])
        backend = build_optimizer([("model." + n, p) for n, p in named.items()], c.PRIMARY, report)
        opt = optimizer_contract(backend)
        recipe = dict(policy=c.PRIMARY, async_train=False, semantics={},
                      **{key: "fixture" for key in ("source_sha256", "base_sha256", "schedule_sha256",
                                                  "normalizations", "train_inventory_sha256",
                                                  "model_architecture_sha256", "trajectory_source_sha256",
                                                  "optimizer_contract_sha256", "effective_config_sha256")})
        runner = Runner(dict(compact_fp32=dict(last_n=1, **{k: v for k, v in
                             c.read(c.KIT / "historical/provenance.json")["replay"].items() if k != "schema"}),
                             tcp_expanded=dict(recipe=recipe, inventory=report,
                                               effective_config_sha256="fixture", optimizer_contract=opt)))
        callback = ObserveBatch()

        def verify_batch(outputs, batch, runner):
            self.assertIn("action", batch)
            self.assertEqual(outputs["trajectory_h8_translation_axes"].dtype, torch.int64)
            self.assertEqual(int(outputs["trajectory_h8_translation_axes"]), 3)
            grad = runner.model.action_projector_choice.weight.grad
            self.assertIsNotNone(grad)
            self.assertEqual(int(torch.count_nonzero(grad)), 0)

        callback.assertions = verify_batch
        batch = dict(input_ids=torch.ones(5, dtype=torch.int64), action=torch.ones(30, 60),
                     action_mask=torch.ones(30, 60, dtype=torch.bool))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            numbered = ModelCheckpoint(dirpath=root, filename="motion-{step:06d}", auto_insert_metric_name=False,
                                       save_top_k=-1, save_last="link", every_n_train_steps=1, save_on_train_epoch_end=False)
            logger = CSVLogger(root, name="metrics", flush_logs_every_n_steps=1)
            trainer = Trainer(accelerator="cpu", devices=1, max_steps=2, callbacks=[numbered, callback],
                              logger=logger, log_every_n_steps=1, enable_progress_bar=False,
                              enable_model_summary=False, gradient_clip_val=1.0, default_root_dir=root)
            trainer.fit(runner, train_dataloaders=DataLoader([batch, batch, batch], batch_size=1))
            self.assertEqual(callback.observed, model.calls)
            self.assertEqual(callback.observed, 2)
            self.assertTrue((root / "last.ckpt").is_symlink())
            graceful = root / "graceful.ckpt"
            trainer.save_checkpoint(graceful, weights_only=False)
            for path, step in ((root / "motion-000001.ckpt", 1), (graceful, 2)):
                saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
                self.assertEqual(validate_checkpoint(saved, runner.checkpoint_binding, report,
                                                     names_by_group=runner.optimizer_order, cuda_rng_devices=0), step)
            metrics = (Path(logger.log_dir) / "metrics.csv").read_text()
            self.assertIn("train/trajectory_h8_translation_axes", metrics)
            self.assertIn("train/loss_trajectory", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["numpy", "framework"], required=True)
    parser.add_argument("--require-full", action="store_true")
    args = parser.parse_args()
    loader = unittest.defaultTestLoader
    pending = []
    if args.suite == "numpy":
        suite = loader.loadTestsFromTestCase(NumpyTests)
    else:
        try:
            import torch
        except ModuleNotFoundError:
            print("FRAMEWORK_SUITE=PENDING missing Torch")
            return 2
        suite = loader.loadTestsFromTestCase(TorchTests)
        for name in ("lightning", "mmengine", "pytorch_optimizer", "transformers.models.qwen3_vl"):
            try:
                importlib.import_module(name)
            except (ImportError, RuntimeError) as error:
                pending.append(f"{name}: {error}")
        if not pending:
            suite.addTests(loader.loadTestsFromTestCase(FullFramework))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if pending:
        print("FULL_FRAMEWORK=PENDING " + "; ".join(pending))
    return 0 if result.wasSuccessful() and (not args.require_full or not pending) else 1


if __name__ == "__main__":
    sys.exit(main())
