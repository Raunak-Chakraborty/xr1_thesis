"""Torch-only assertions for masked gradients, policy routing, and restore."""
import copy
import unittest

import numpy as np
import torch

from mibot.utils import joint_expanded_contract as c
from mibot.utils.doosan_replay import checkpoint_cursor
from mibot.utils.expanded_flow import masked_flow_loss
from mibot.utils.joint_expanded_checkpoint import (
    META_KEY, ORDER_KEY, RNG_KEY, TENSOR_HASHES, PersistentJointRestore, binding, tensor_checksums, validate_checkpoint,
)
from mibot.utils.joint_expanded_evaluation import common_masks, observation_batch
from mibot.utils.joint_expanded_loss import JointEndpointObjective, endpoint_loss, safe_choice_inputs
from mibot.utils.tcp_expanded_checkpoint import replay_contract, validate_checkpoint as validate_tcp
from mibot.utils.tcp_expanded_policy import describe_policy, routing_group

from test_joint_expanded_numpy import action_contract, episode


class JointExpandedTorchTests(unittest.TestCase):
    def test_direct_endpoint_reconstruction_and_no_summing(self):
        truth = torch.arange(30).square()[None, :, None].float().expand(8, 30, 60)/90
        noise = torch.randn_like(truth)
        t = torch.linspace(0.0, 0.99, len(truth)).reshape(-1, 1, 1)
        xt = t * truth + (1 - t) * noise
        mask = torch.zeros_like(truth, dtype=torch.bool)
        mask[..., :7] = True
        center = torch.linspace(-0.2, 0.2, 30).repeat(60, 1).T
        scale = torch.full((30, 60), .125)
        pred = (truth - noise).detach().requires_grad_()
        loss, counts = endpoint_loss(xt, t, pred, truth, mask, center, scale)
        self.assertLess(float(loss.detach()), 5e-14)
        self.assertTrue(torch.equal(counts, torch.full((3, 6), len(truth))))
        loss.backward()
        self.assertLess(float(pred.grad.abs().max()), 1e-7)
        inc = truth.diff(dim=1, prepend=torch.zeros_like(truth[:, :1]))
        incorrect = inc - noise
        bad_loss, _ = endpoint_loss(xt, t, incorrect, truth, mask, center, scale)
        self.assertGreater(float(bad_loss), 1e-4)

    def test_invalid_nonfinite_zero_gradient_and_ramp(self):
        pred = torch.full((2, 30, 60), float("nan"), requires_grad=True)
        dirty = torch.full_like(pred, float("inf"))
        stamp = torch.full((2, 1, 1), .25)
        mask = torch.zeros_like(pred, dtype=torch.bool)
        mean = torch.zeros(30, 60)
        obj = JointEndpointObjective(mean, mean)
        obj.diagnostic = True
        row = obj(dirty, stamp, pred, dirty, mask, 0)
        self.assertEqual(float(row["loss_endpoint"].detach()), 0)
        self.assertEqual(row["endpoint_weight"].item(), 0)
        mse, fft, count = masked_flow_loss(pred, dirty, mask, None, None, [6])
        (row["loss_endpoint"] + mse + fft).backward()
        self.assertEqual(int(count), 0)
        self.assertTrue(torch.equal(pred.grad, torch.zeros_like(pred)))
        for step, weight in ((500, 0), (1250, .05), (2000, .1), (3000, .1)):
            obj.step = step
            self.assertAlmostEqual(obj(dirty, stamp, pred, dirty, mask, 0)["endpoint_weight"].item(), weight)
        obj.maximum, obj.diagnostic = 0, False
        self.assertEqual(obj(dirty, stamp, pred, dirty, mask, 0), {})
        mask[0, 2, 0] = True
        with self.assertRaises(FloatingPointError):
            endpoint_loss(dirty, stamp, pred, dirty, mask, mean, mean)

    def test_frequency_no_gripper_and_complete_only_and_choice_safety(self):
        pred = torch.ones((2, 30, 60), requires_grad=True)
        target = torch.zeros_like(pred)
        mask = torch.zeros_like(pred, dtype=torch.bool)
        mask[..., :7] = True
        mask[1, 10, :6] = False
        target[~mask] = float("nan")
        _, freq, channels = masked_flow_loss(pred, target, mask, None, None, [6])
        self.assertEqual(int(channels), 6)
        freq.backward()
        self.assertFalse(pred.grad[1].any())
        self.assertFalse(pred.grad[..., 6:].any())

        choice = torch.tensor([[1.0, float("nan"), 2, float("inf")]], requires_grad=True)
        score = torch.tensor([[0.5, 0.5]], requires_grad=True)
        good, safe_score, label = safe_choice_inputs(choice, score, torch.tensor([[0., float("inf")]]),
                                                     torch.tensor([[1, 0]]), 2)
        errors = (good - label[:, None]).abs().sum(dim=-1)
        (errors.min() + (errors.detach() - safe_score).square().sum()).backward()
        self.assertTrue(torch.isfinite(choice.grad).all())
        self.assertTrue(torch.isfinite(score.grad).all())
        self.assertFalse(choice.grad[0, 1::2].any())

    def test_qualified_meta_policy_fingerprints_and_routing(self):
        report = c.read(c.KIT / "historical/released_inventory.json")["policies"][c.PRIMARY]
        params = {row["name"].removeprefix("model."): torch.empty(row["shape"], device="meta") for row in report["rows"]}
        rebuilt = describe_policy(params, c.PRIMARY, total_elements=report["all_parameter_elements"],
                                  aliases=report["aliases"])
        self.assertEqual(rebuilt, report)
        self.assertEqual(report["tensors"], 75)
        self.assertEqual(report["elements"], 245234944)
        self.assertEqual(report["group_elements"], dict(muon_hidden_matrix=147075072, adamw_decay=98113024,
                                                        adamw_no_decay=46848))
        self.assertEqual(routing_group("dit.layers.34.ffn.weight", [2, 2], penultimate=True), "muon_hidden_matrix")
        self.assertEqual(routing_group("vlm.model.visual.merger.weight", [2, 2], penultimate=True), "adamw_decay")

    def test_checkpoint_a_b_a_and_cross_semantics(self):
        rows = [dict(name="model.weight", shape=[2, 2], group="adamw_decay")]
        report = dict(policy=c.PRIMARY, rows=rows, selected_keys_sha256="a"*64, inventory_sha256="b"*64,
                      routing_sha256="c"*64)
        recipe = dict(schema="xr1-joint-expanded-recipe-v2", experiment=c.EXPERIMENT, policy=c.PRIMARY,
                      action_contract=action_contract(), endpoint=c.ENDPOINT, base_sha256=c.BASE_SHA,
                      async_train=False, source_sha256="a"*64, model_architecture_sha256="b"*64,
                      optimizer_contract_sha256="c"*64, effective_config_sha256="d"*64)
        expected = binding(recipe, report, "d"*64)
        replay = replay_contract()

        def sample(weight):
            state = {"model.weight": torch.full((2, 2), weight)}
            return {META_KEY: expected, "global_step": 1, "state_dict": state,
                    "xr1_motion_replay_contract": replay, "xr1_motion_replay": checkpoint_cursor(replay, 1),
                    "loops": {"fit_loop": {"epoch_loop.automatic_optimization.optim_progress": {
                        "optimizer": {"step": {"total": {"completed": 1}}}}}}, "optimizer_states": [{}],
                    "lr_schedulers": [{"last_epoch": 1}], ORDER_KEY: [["adamw_decay", ["model.weight"]]],
                    RNG_KEY: {"python": (None,) * 3, "numpy": (None,) * 5, "torch": torch.get_rng_state(), "cuda": []},
                    TENSOR_HASHES: tensor_checksums(state)}

        a, b = sample(1.0), sample(2.0)
        obj = PersistentJointRestore(lambda _: torch.nn.Linear(2, 2, bias=False), "cpu",
                                     lambda _: {c.PRIMARY: report}, cuda_rng_devices=0)
        model = obj.switch(a, expected, report)
        prediction = model(torch.ones(1, 2))
        self.assertIs(obj.switch(b, expected, report), model)
        self.assertFalse(torch.equal(prediction, model(torch.ones(1, 2))))
        self.assertIs(obj.switch(a, expected, report), model)
        self.assertTrue(torch.equal(prediction, model(torch.ones(1, 2))))
        tcp = {**a, "xr1_tcp_expanded": expected}
        with self.assertRaisesRegex(RuntimeError, "checkpoint semantics"):
            obj.switch(tcp, expected, report)
        with self.assertRaisesRegex(RuntimeError, "checkpoint provenance"):
            validate_tcp(a, expected, report, inspect_optimizer=False)
        corrupt = copy.deepcopy(a)
        corrupt["state_dict"]["model.weight"][0, 0] = 3
        with self.assertRaisesRegex(RuntimeError, "master tensor bytes changed"):
            validate_checkpoint(corrupt, expected, report, inspect_optimizer=False, cuda_rng_devices=0)

    def test_observation_batch_cannot_leak_future_targets(self):
        class Observation:
            q01 = np.zeros((1, 60), dtype=np.float32)
            q99 = np.ones((1, 60), dtype=np.float32)

            def _prompt(self, _):
                return {"images": ["outside", "wrist"], "conversations": []}

            def _images(self, _, views, frame):
                return [frame + i for i in range(len(views))]

            def _augment(self, images):
                return images

            def _messages(self, _, images):
                return [{"role": "user", "content": [{"type": "image", "image": i} for i in images]},
                        {"role": "assistant", "content": [{"type": "text", "text": "task"}]}]

            def _doosan_state(self, trajectory, frame):
                state = self.q01.copy()
                state[0, :6] = trajectory["proprios"]["joint_pos"][frame]
                return state

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                content = messages[0][0]["content"]
                return dict(input_ids=torch.tensor([[1, 2]]), image_grid_thw=torch.ones((2, 3)),
                            pixel_values=torch.tensor([c["image"] for c in content]))

        obj, _ = episode()
        batch = observation_batch(Observation(), obj, 2, 3, Processor())
        obj["proprios"]["joint_pos"][3:] = [None]
        obj["actions"] = {"unreadable": object()}
        dirty = observation_batch(Observation(), obj, 2, 3, Processor())
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                self.assertTrue(torch.equal(batch[key], dirty[key]))
        self.assertEqual(batch["prefix_length"], 0)
        self.assertTrue(batch["action_mask"][..., :7].all())
        self.assertFalse(batch["action_mask"][..., 7:].any())

        joint = np.ones((30, 60), dtype=bool)
        tcp = joint.copy()
        tcp[4, 0] = False
        raw = np.zeros((30, 60))
        common = common_masks(joint, tcp, raw, raw)
        self.assertFalse(common[4, :6].any())
        self.assertTrue(common[4, 6])
