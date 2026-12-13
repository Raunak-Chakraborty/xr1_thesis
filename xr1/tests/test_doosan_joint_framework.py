"""Real Torch/loader/collator tests with synthetic pixels and a tiny backbone."""
import random
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from mibot.data.collate.custom_collate import CustomCollate, IMAGE_ID, IM_START_ID, SCORE_ID, STATE_ID
from mibot.data.datamodule.doosan_datamodule import shutdown_loader
from mibot.data.datasets.doosan_joint_dataset import DoosanJointJsonDataset, episode_sample_targets
from mibot.data.datasets.doosan_json_dataset import DoosanJsonDataset, FrameSampleTable
from mibot.models.VLA.XR1 import xr1
from mibot.models.VLA.XR1_joint import xr1_joint_relative
from mibot.models.runner.doosan_compact_runner import DoosanCompactRunner
from mibot.models.runner.base_runner import BaseRunner
from mibot.utils.doosan_action_contract import ActionContract
from mibot.utils.doosan_checkpoint_dispatch import validate_optimizer_state, validate_partial_tensors
from mibot.utils.doosan_fresh_optimizer import create_motion_optimizer
from mibot.utils.doosan_joint_validity import JointValidityPlan
from mibot.utils.doosan_replay import RankOffsetSampler, seed_worker, stable_sample_seed
from tools.xr1_joint_loader_gate import batch_fingerprint, validate_batch
from tools.run_joint_relative_longrun import optimizer_qualification


class FixtureDataset(DoosanJointJsonDataset):
    """Use actual dataset assembly, with immutable synthetic inputs in memory."""
    def __init__(self):
        n = 36
        q = np.arange(n)[:, None] ** 2 * np.arange(1, 7)[None, :] / 1024
        grip = np.r_[np.zeros(n - 1), 1.]
        labels = np.zeros((n, 7))
        labels[:, 0] = .003
        labels[:-1, 6] = grip[1:]
        labels[-1, 6] = 1
        self.traj = {
            "num_frames": n, "proprios": {"joint_pos": q.tolist(), "joint_vel": (q / 2).tolist(),
                                         "tcp_pos": (q[:, :3] / 4).tolist(), "tcp_rotvec": (q[:, 3:6] / 4).tolist(),
                                         "gripper": grip.tolist()},
            "actions": {"semantic": labels.tolist()},
            "external_camera_2": [{"path": "synthetic-external"}],
            "tcp_camera": [{"path": "synthetic-wrist"}],
            "instruction": {"general": [{"images": ["external_camera_2", "tcp_camera"],
                                         "conversations": [{"from": "human", "value": "<image><image> task"},
                                                           {"from": "gpt", "value": "instruction"}]}]},
        }
        obs, motion, gripper = np.ones((3, n), dtype=bool)
        motion[3] = False
        gripper[4] = False
        motion[-1] = gripper[-1] = False
        self._validity = JointValidityPlan(obs, motion, gripper, np.zeros(n, "u2"), np.zeros(n, "i4"))
        self.record = {"first_keep": 1, "end_exclusive": n, "num_frames": n, "global_offset": 0}
        self.samples = FrameSampleTable(["/fixture/train/e.json"], [n], ([1, *range(5, 35)] * 4)[:120])
        self.action_length, self.use_wrench, self.semantic_action_key = 30, False, "actions.semantic"
        self.mean = np.zeros((30, 60), dtype=np.float32)
        self.std = self.mean.copy()
        self.std[:, :7] = 1
        self.q01 = np.zeros((1, 60), dtype=np.float32)
        self.q99 = np.ones((1, 60), dtype=np.float32)
        self.deterministic_replay, self.sampler_seed, self._replay_root = True, 42, "/fixture/train"
        self._motion_focus_plan = None

    def _record(self, path):
        return self.record

    def _read_json(self, path):
        return self.traj

    def _images(self, traj, keys, frame):
        pix = np.arange(64 * 64 * 3, dtype=np.uint8).reshape((64, 64, 3))
        return [Image.fromarray(np.roll(pix, frame, axis=i)) for i, _ in enumerate(keys)]


class FixtureProcessor:
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: [151669, 151670, 151671, 151730])
    image_processor = SimpleNamespace(merge_size=1)

    def apply_chat_template(self, messages, **kwargs):
        pixels = [np.asarray(c["image"]).copy() for m in messages for c in m["content"] if c["type"] == "image"]
        rows = [int(i) for i in re.findall(r"<a_(\d+)>", messages[-1]["content"][0]["text"])]
        tokens = [IM_START_ID, IMAGE_ID, IMAGE_ID, IM_START_ID, STATE_ID, IM_START_ID,
                  *(STATE_ID + 1 + row for row in rows), SCORE_ID]
        return dict(input_ids=torch.tensor([tokens]), pixel_values=torch.tensor(np.stack(pixels)),
                    image_grid_thw=torch.ones((len(pixels), 3), dtype=torch.long))


def collator():
    with patch("mibot.data.collate.custom_collate.AutoProcessor.from_pretrained", return_value=FixtureProcessor()):
        return CustomCollate(strict_samples=True, expected_views=2)


class TinyVLM(nn.Module):
    def forward(self, *, input_ids, state_embeds, **kwargs):
        length = input_ids.shape[1]
        shape = (1, 1, length, 2)
        hidden = state_embeds[:1, None, :].expand(1, length, -1)
        return SimpleNamespace(hidden_states=hidden, past_key_values=[(hidden.new_zeros(shape), hidden.new_zeros(shape))],
                               position_ids=torch.arange(length).view(1, 1, -1).expand(3, 1, -1),
                               attention_mask=torch.ones_like(input_ids, dtype=torch.bool))


def tiny_build(model):
    model.vlm = TinyVLM()
    model.state_projector_choice = nn.Linear(60, 2).to(torch.bfloat16)
    model.action_projector_choice = nn.Linear(2, 60 * model.n_choices).to(torch.bfloat16)
    model.score_projector_choice = nn.Linear(2, model.n_choices).to(torch.bfloat16)
    model.state_projector = nn.Linear(60, 2).to(torch.bfloat16)
    model.rotary_emb = lambda *args: ()
    model.fixture_scale = nn.Parameter(torch.tensor(.17))


def tiny_dit(model, noisy_action, timestep, *, action_mask, prefix_length, **kwargs):
    output = noisy_action * action_mask * model.fixture_scale
    if prefix_length:
        output = torch.cat((torch.zeros_like(output[:, :prefix_length]), output[:, prefix_length:]), dim=1)
    return output


class JointFrameworkTests(unittest.TestCase):
    def test_dataset_collator_state_images_and_horizon_tokens(self):
        ds = FixtureDataset()
        joint = ds[0]
        random.seed(stable_sample_seed(ds.samples[0]["file"], 1, ds._replay_root, 42))
        legacy = DoosanJsonDataset._getitem_unseeded(ds, 0)
        self.assertTrue(torch.equal(legacy["state"], joint["state"]))
        for old_turn, new_turn in zip(legacy["messages"][:-1], joint["messages"][:-1], strict=True):
            self.assertEqual(len(old_turn["content"]), len(new_turn["content"]))
            for old, new in zip(old_turn["content"], new_turn["content"], strict=True):
                if old["type"] == "image":
                    np.testing.assert_array_equal(np.asarray(old["image"]), np.asarray(new["image"]))
                else:
                    self.assertEqual(old, new)
        self.assertNotEqual(float(joint["action"][0, 0]), float(legacy["action"][0, 0]))
        self.assertTrue(joint["action_mask"][:2, :6].all())
        self.assertFalse(joint["action_mask"][2:, :6].any())
        self.assertTrue(joint["action_mask"][2, 6])
        self.assertFalse(joint["action_mask"][3].any())
        self.assertIn("<a_2><a_4>", joint["messages"][-1]["content"][0]["text"])
        release = ds[30]
        self.assertEqual(release["vlm_action_actual_length"], 1)
        self.assertTrue(release["action_mask"][0, :7].all())
        self.assertFalse(release["action_mask"][1:].any())
        raw, mask = episode_sample_targets(ds.traj, 35, 35, ds._validity)
        self.assertFalse(mask.any())
        self.assertFalse(raw.any())
        batch = collator()([joint, release] * 12)
        validate_batch(batch)

    def test_actual_dataloader_sampler_and_four_workers(self):
        ds = FixtureDataset()
        fingerprints = []
        for workers in (0, 4):
            sampler = DistributedSampler(ds, num_replicas=1, rank=0, shuffle=True, seed=42)
            perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(42)).tolist()
            self.assertEqual(list(RankOffsetSampler(sampler, 24, batch_size=24)), perm[24:])
            loader = DataLoader(ds, batch_size=24, sampler=RankOffsetSampler(sampler, 0, batch_size=24),
                                collate_fn=collator(), num_workers=workers, worker_init_fn=seed_worker,
                                generator=torch.Generator().manual_seed(42),
                                **({"prefetch_factor": 2, "in_order": True, "timeout": 60} if workers else {}))
            iterator = iter(loader)
            try:
                batch = next(iterator)
                validate_batch(batch)
                fingerprints.append(batch_fingerprint(batch))
            finally:
                shutdown_loader(loader, iterator)
        self.assertEqual(*fingerprints)

    def test_masked_forward_shared_losses_and_finite_gradients(self):
        ds = FixtureDataset()
        batch = collator()([ds[0], ds[30]])
        settings = dict(freq_excluded_dims=[6, 17, 18, 19], freq_coefficient=1.0,
                        motion_focus_loss={"first_5": 2.5, "next_5": 1.5, "remaining_20": .75})
        with patch.object(xr1, "_build_model", tiny_build), patch.object(xr1, "dit_forward", tiny_dit):
            model = xr1_joint_relative(action_contract=ActionContract(*["a" * 64] * 5).to_dict(), **settings)
            baseline = xr1(**settings)
            self.assertEqual({k: v.shape for k, v in model.state_dict().items()},
                             {k: v.shape for k, v in baseline.state_dict().items()})
            outputs = []
            for dirty in (False, True):
                fresh = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
                if dirty:
                    fresh["action"][~fresh["action_mask"].bool()] = float("nan")
                    fresh["vlm_action_target"][~fresh["vlm_action_mask"].bool()] = float("inf")
                random.seed(1)
                torch.manual_seed(303)
                model.zero_grad(set_to_none=True)
                result = model(fresh, return_loss=True)
                self.assertGreater(model._alignment_proposed_prefix, 0)
                self.assertEqual(model._alignment_effective_prefix, 0)
                self.assertEqual(int(result["freq_eligible_channels"]), 0)
                result["loss"].backward()
                grad = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
                self.assertTrue(grad and all(torch.isfinite(g).all() for g in grad.values()))
                outputs.append((result, grad))
            for clean, dirty in zip(outputs[0], outputs[1], strict=True):
                self.assertEqual(set(clean), set(dirty))
                for key in clean:
                    torch.testing.assert_close(clean[key], dirty[key], atol=0, rtol=0)

            full = collator()([ds[1]])
            for wanted in range(7):
                seed = next(s for s in range(200) if proposed(s) == wanted)
                random.seed(seed)
                torch.manual_seed(303)
                result = model(full, return_loss=True)
                self.assertEqual(model._alignment_effective_prefix, wanted)
                self.assertEqual(int(result["freq_eligible_channels"]), 6 * 4)

    def test_strict_frequency_and_empty_gradients(self):
        model = object.__new__(xr1_joint_relative)
        pred = torch.zeros((2, 24, 60), requires_grad=True)
        target = torch.ones_like(pred)
        mask = torch.zeros_like(pred, dtype=torch.bool)
        mask[..., :7] = True
        mask[0, 7, 0] = False
        mask[1, :-1, :6] = False
        target[~mask] = float("nan")
        weight = torch.ones_like(pred)
        weight[~mask] = float("inf")
        mse, freq = model.compute_flow_loss(pred, target, mask, weight)
        self.assertEqual(int(model._frequency_coverage[0]), 5)
        self.assertEqual(int(model._frequency_coverage[1]), 12)
        (mse + freq).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertFalse(pred.grad[~mask].any())
        empty = torch.zeros_like(mask)
        mse, freq = model.compute_flow_loss(pred, target, empty, weight)
        self.assertEqual(float(mse), 0)
        self.assertEqual(float(freq), 0)
        self.assertTrue(freq.requires_grad)

    def test_effective_runner_seed_site(self):
        runner = object.__new__(DoosanCompactRunner)
        BaseRunner.__init__(runner, {})
        runner._trainer = SimpleNamespace(global_step=17)
        runner._resume_step = 0
        runner._replay_contract = {"data_horizon": 30, "world_size": 1}
        expected = random.Random(900100 + 997 * 17).random()
        with patch.object(BaseRunner, "training_step", side_effect=lambda *a: {"loss": torch.tensor(random.random())}):
            self.assertAlmostEqual(float(DoosanCompactRunner.training_step(runner, {}, 0)["loss"]), expected, places=7)

    def test_partial_master_validation_and_real_muon_fallback_state(self):
        parameters = {
            "model.dit.layers.35.matrix": nn.Parameter(torch.ones(8, 8)),
            "model.head.weight": nn.Parameter(torch.ones(8, 8)),
            "model.head.bias": nn.Parameter(torch.ones(8)),
        }
        state = {key: p.detach().clone() for key, p in parameters.items()}
        validate_partial_tensors(state, parameters)
        name = "model.head.bias"
        for invalid in (torch.ones(8, dtype=torch.bfloat16), torch.ones(9), torch.full((8,), float("nan"))):
            with self.assertRaises(ValueError):
                validate_partial_tensors({**state, name: invalid}, parameters)
        with self.assertRaises(ValueError):
            validate_partial_tensors({name: state[name]}, parameters)
        optimizer, _ = create_motion_optimizer(parameters.items(), last_n=1, kind="hybrid_muon",
                                               adamw_lr=2e-5, muon_lr=7.5e-5)
        qualification = optimizer_qualification()
        names = {id(p): key for key, p in parameters.items()}
        qualification["parameter_names"] = {
            group["group_name"]: [names[id(p)] for p in group["params"]]
            for group in optimizer.param_groups
        }
        for p in parameters.values():
            p.grad = torch.ones_like(p)
        optimizer.step()
        saved = optimizer.state_dict()
        validate_optimizer_state(saved, qualification, parameters, 1)
        with self.assertRaises((ValueError, KeyError)):
            saved["state"].pop(next(iter(saved["state"])))
            validate_optimizer_state(saved, qualification, parameters, 1)


def proposed(seed):
    rng = random.Random(seed)
    return rng.randint(1, 6) if rng.random() < 0.5 else 0
