"""Registry, actual XR-1 forward, real pinned Muon and Lightning save ordering."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from mmengine import DATASETS
from torch.utils.data import DataLoader

from mibot.data.datamodule.doosan_joint_datamodule import DoosanJointExpandedDataModule
from mibot.models import MIMODEL
from mibot.models.VLA.XR1 import xr1
from mibot.models.VLA.XR1_joint import xr1_joint_expanded
from mibot.models.runner.doosan_joint_expanded_runner import DoosanJointExpandedRunner
from mibot.utils import joint_expanded_contract as c
from mibot.utils.joint_expanded_checkpoint import validate_checkpoint
from mibot.utils.joint_expanded_loss import JointEndpointObjective
from mibot.utils.tcp_expanded_checkpoint import install_partial_state
from mibot.utils.tcp_expanded_policy import (
    BASE_ROOTS, POLICIES, build_optimizer, describe_policy, ordered_optimizer_contract,
)

from test_doosan_joint_framework import FixtureDataset, collator, tiny_build, tiny_dit
from test_joint_expanded_numpy import action_contract


class JointExpandedFrameworkTests(unittest.TestCase):
    def test_registered_actual_forward_with_repeat_terminal_and_auxiliary_gradients(self):
        self.assertIs(MIMODEL.get(c.RUNNER_TYPE), DoosanJointExpandedRunner)
        self.assertIs(MIMODEL.get(c.MODEL_TYPE), xr1_joint_expanded)
        self.assertIs(DATASETS.get(c.DATA_TYPE), DoosanJointExpandedDataModule)
        dataset = FixtureDataset()
        dataset.terminal_gripper = True
        dataset._validity.gripper[-1] = True
        first, terminal = dataset[0], dataset[30]
        self.assertTrue(terminal["action_mask"][1, 6])
        self.assertFalse(terminal["action_mask"][1, :6].any())
        self.assertFalse(terminal["action_mask"][2:].any())
        batch = collator()([first, terminal])
        settings = dict(async_train=False, freq_excluded_dims=[6, 17, 18, 19], freq_coefficient=1.0,
                        motion_focus_loss=c.MOTION)
        def fixture_dit(model, noisy_action, timestep, *, state_embed, **kwargs):
            result = tiny_dit(model, noisy_action, timestep, **kwargs)
            return result + state_embed.mean(dim=(1, 2))[:, None, None]

        with patch.object(xr1, "_build_model", tiny_build), patch.object(xr1, "dit_forward", fixture_dit):
            model = xr1_joint_expanded(action_contract=action_contract(), **settings)
            model.endpoint_objective = JointEndpointObjective(dataset.mean, dataset.std)
            model.endpoint_objective.diagnostic = True
            model.endpoint_objective.step = 2000
            clean, dirty = [], []
            for contaminate, result_set in ((False, clean), (True, dirty)):
                model.zero_grad(set_to_none=True)
                payload = {name: v.clone() if isinstance(v, torch.Tensor) else v for name, v in batch.items()}
                if contaminate:
                    payload["action"][~payload["action_mask"].bool()] = float("nan")
                    payload["vlm_action_target"][~payload["vlm_action_mask"].bool()] = float("inf")
                torch.manual_seed(500)
                result = model(payload, return_loss=True)
                self.assertEqual(model._alignment_effective_prefix, 0)
                self.assertEqual(model.loss_probes["flow"].shape, (8, 30, 60))
                self.assertAlmostEqual(result["endpoint_weight"].item(), .1)
                result["loss"].backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                result_set.extend([result["loss"].detach(), *[p.grad.detach().clone() for p in model.parameters()]])
            for a, b in zip(clean, dirty, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_real_muon_lightning_step_logging_and_full_state_saves(self):
        class Fixture(torch.nn.Module):
            freq_coefficient = 1.0

            def __init__(self):
                super().__init__()
                self.endpoint_objective = JointEndpointObjective(torch.zeros(30, 60), torch.zeros(30, 60))
                self.calls = 0
                for root in BASE_ROOTS + POLICIES[c.PRIMARY]:
                    parent, _, name = root.rpartition(".")
                    module = self
                    for part in parent.split(".") if parent else []:
                        if part not in module._modules:
                            module.add_module(part, torch.nn.Module())
                        module = module.get_submodule(part)
                    module.add_module(name, torch.nn.Linear(2, 2, bias=False))
                self.action_projector_choice.weight.detach().zero_()
                # Additional bias exercises the real AdamW no-decay group.
                self.score_projector_choice.register_parameter("bias", torch.nn.Parameter(torch.ones(2)))

            @property
            def zero_weight(self):
                return self.action_projector_choice.weight

            def forward(self, batch, return_loss=False):
                self.calls += 1
                action = batch.pop("action")
                mask = batch.pop("action_mask")
                shared = sum(p.sum() for p in self.parameters() if p is not self.zero_weight)
                flow = (shared + 0 * self.zero_weight.sum()).expand_as(action)
                choice, score = shared * 2, shared * 3
                objective = self.endpoint_objective
                if objective.diagnostic:
                    self.loss_probes = dict(flow=flow, choice=choice, score=score)
                loss = dict(loss_mse=flow.square().mean(), loss_freq=flow.abs().mean(),
                            loss_l1=choice.square(), loss_score=score.square())
                loss.update(objective(torch.zeros_like(action), torch.zeros(len(action), 1, 1),
                                      flow, action, mask, 0))
                loss["loss"] = .5 * loss["loss_mse"] + loss["loss_freq"] + .5 * loss["loss_l1"] + .5 * loss["loss_score"]
                return loss

        class Runner(DoosanJointExpandedRunner):
            def configure_model(self):
                if not hasattr(self, "model"):
                    self.model = model
                    install_partial_state(self, report["rows"])

        model = Fixture()
        named = dict(model.named_parameters())
        report = describe_policy(named, c.PRIMARY, total_elements=sum(p.numel() for p in named.values()), aliases=[])
        ordered = [("model." + n, p) for n, p in named.items()]
        opt = ordered_optimizer_contract(build_optimizer(ordered, c.PRIMARY, report), ordered)
        recipe = dict(schema="xr1-joint-expanded-recipe-v2", experiment=c.EXPERIMENT, policy=c.PRIMARY,
                      action_contract=action_contract(), endpoint=c.ENDPOINT, base_sha256=c.BASE_SHA,
                      async_train=False, source_sha256="a"*64, model_architecture_sha256="b"*64,
                      optimizer_contract_sha256=c.digest(opt), effective_config_sha256="d"*64)
        runner = Runner(dict(compact_fp32=dict(last_n=1, data_horizon=c.STEPS, batch_size=c.BATCH, world_size=1,
                                              sampler_seed=42, num_workers=4),
                             joint_expanded=dict(recipe=recipe, inventory=report,
                                                 effective_config_sha256="d"*64, optimizer_contract=opt)))
        initial = model.score_projector_choice.weight.detach().clone()
        batch = dict(input_ids=torch.ones(5, dtype=torch.int64), action=torch.ones(30, 60),
                     action_mask=torch.ones(30, 60, dtype=torch.bool))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            numbered = ModelCheckpoint(dirpath=root, filename="joint-{step:06d}", auto_insert_metric_name=False,
                                       save_top_k=-1, save_last="link", every_n_train_steps=1, save_on_train_epoch_end=False)
            logger = CSVLogger(root, name="metrics", flush_logs_every_n_steps=1)
            trainer = Trainer(accelerator="cpu", devices=1, max_steps=2, callbacks=[numbered], logger=logger,
                              log_every_n_steps=1, enable_progress_bar=False, enable_model_summary=False,
                              gradient_clip_val=1.0, default_root_dir=root)
            trainer.fit(runner, train_dataloaders=DataLoader([batch, batch, batch], batch_size=1))
            self.assertEqual(model.calls, 2)
            self.assertFalse(torch.equal(initial, model.score_projector_choice.weight))
            self.assertFalse(model.zero_weight.detach().any())
            self.assertTrue((root / "last.ckpt").is_symlink())
            graceful = root / "graceful.ckpt"
            trainer.save_checkpoint(graceful, weights_only=False)
            for path, step in ((root / "joint-000001.ckpt", 1), (graceful, 2)):
                checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
                self.assertEqual(validate_checkpoint(checkpoint, runner.checkpoint_binding, report,
                                                     names_by_group=runner.optimizer_order, optimizer_spec=opt,
                                                     cuda_rng_devices=0), step)
                with self.assertRaisesRegex(RuntimeError, "resume is unqualified"):
                    runner.on_load_checkpoint(checkpoint)
            metrics = (Path(logger.log_dir) / "metrics.csv").read_text()
            self.assertIn("train/endpoint_h8_channels", metrics)
            self.assertIn("train/loss_endpoint", metrics)
