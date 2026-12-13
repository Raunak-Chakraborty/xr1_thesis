"""Actual data packing and model forward with the existing small backbone fixture."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from mmengine import Config
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mibot.data.datamodule.doosan_joint_fk_datamodule import DoosanJointFKDataset, DoosanJointFKDataModule
from mibot.models.VLA.XR1 import xr1
from mibot.models.VLA.XR1_joint import xr1_joint_expanded
from mibot.models.VLA.XR1_joint_fk import xr1_joint_fk_from12k
from mibot.utils import joint_fk_contract as c
from mibot.utils.joint_expanded_loss import JointEndpointObjective
from mibot.utils.joint_fk_loss import AUX, CartesianObjective
from test_doosan_joint_framework import FixtureDataset, collator, tiny_build, tiny_dit
from test_joint_expanded_numpy import action_contract
from test_joint_fk_torch import chain_fixture


class FrameworkTests(unittest.TestCase):
    def test_full_parent_dataset_constructor_and_bounded_sampler(self):
        # Real dataset initialization and real sampler; only the disk-backed
        # runtime contract is a fixture. The old 20k data horizon failed here.
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            episode = {"num_frames": 36, "global_offset": 0}
            plan = SimpleNamespace(records={"e.json": episode},
                                   indices=np.arange(c.POPULATION, dtype=np.int32) % 35)
            params = Config(dict(max_steps=c.PARENT_DATA_STEPS, train_datasets=dict(
                paths=[str(root)], action_length=30, batch_size=c.BATCH,
                mean=np.zeros((30, 60), dtype=np.float32).tolist(),
                std=np.ones((30, 60), dtype=np.float32).tolist(),
                q01=np.zeros((1, 60), dtype=np.float32).tolist(),
                q99=np.ones((1, 60), dtype=np.float32).tolist())))
            dm = SimpleNamespace(params=params, train_set=None, batch_size=c.BATCH, resume_step=0)
            with patch.dict("os.environ", {"WORLD_SIZE": "1"}), \
                    patch.object(c.parent, "validate_loader"), \
                    patch.object(c.parent, "runtime_dataset", return_value=(plan, None)):
                DoosanJointFKDataModule.setup(dm, "fit")
                self.assertIsInstance(dm.train_set, DoosanJointFKDataset)
                self.assertEqual(len(dm.train_set), c.POPULATION)
                self.assertEqual(dm.train_set.max_samples, c.POPULATION)
                base = torch.utils.data.DistributedSampler(dm.train_set, num_replicas=1, rank=0, seed=42)
                sampler = DoosanJointFKDataModule._replay_sampler(dm, base)
                self.assertEqual(len(sampler), c.STEPS * c.BATCH)
                from mibot.utils.joint_fk_replay import digest_indices
                self.assertEqual(digest_indices(np.fromiter(sampler, dtype="<i8")), c.SEGMENT["positions_sha256"])
                dm.train_set = None
                dm.params.max_steps = c.STEPS
                with self.assertRaisesRegex(RuntimeError, "full parent population"):
                    DoosanJointFKDataModule.setup(dm, "fit")

    def test_control_scalar_gradient_rng_parity_and_enabled_contribution(self):
        class Dataset(FixtureDataset):
            _training_payload = DoosanJointFKDataset._training_payload

        old_ds, child_ds = FixtureDataset(), Dataset()
        child_ds._frozen = SimpleNamespace(records={"e": child_ds.record})
        pack = collator()
        indices = [1, 3]
        old = pack([old_ds[i] for i in indices])
        batch = pack([child_ds[i] for i in indices])
        self.assertEqual(set(old), set(batch) - set(AUX))
        for name, value in old.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(batch[name], value))
            else:
                self.assertEqual(batch[name], value)
        self.assertEqual(batch[AUX[0]].dtype, torch.float64)
        self.assertEqual(batch[AUX[2]][:, 0].tolist(), indices)
        settings = dict(async_train=False, freq_excluded_dims=[6, 17, 18, 19], freq_coefficient=1.,
                        motion_focus_loss=c.parent.MOTION)
        with patch.object(xr1, "_build_model", tiny_build), patch.object(xr1, "dit_forward", tiny_dit):
            model = xr1_joint_fk_from12k(action_contract=action_contract(), **settings)
            model.endpoint_objective = JointEndpointObjective(old_ds.mean, old_ds.std)
            model.endpoint_objective.step = c.PARENT_STEP
            torch.manual_seed(31)
            original = xr1_joint_expanded.forward(model, dict(old), return_loss=True)
            rng = torch.random.get_rng_state()
            original_grad = torch.autograd.grad(original["loss"], model.fixture_scale)[0]
            torch.manual_seed(31)
            control = model(batch, return_loss=True)
            self.assertIsNone(model.cartesian_context)
            self.assertEqual(set(control), set(original))
            self.assertTrue(all(torch.equal(control[k], original[k]) for k in control))
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertTrue(torch.equal(torch.autograd.grad(control["loss"], model.fixture_scale)[0], original_grad))
            model.cartesian_objective = CartesianObjective(chain_fixture(), old_ds.mean, old_ds.std,
                                                          dict(position=[.1]*3, orientation=[.1]*3), .05)
            model.cartesian_step = 999
            torch.manual_seed(31)
            fk = model(batch, return_loss=True)
            self.assertIsNone(model.cartesian_context)
            self.assertGreater(float(fk["loss_fk"].detach()), 0.)
            self.assertTrue(torch.equal(fk["loss"], control["loss"] + fk["fk_weight"]*fk["loss_fk"]))
            self.assertTrue(torch.isfinite(torch.autograd.grad(fk["loss"], model.fixture_scale)[0]))
            with self.assertRaises(FloatingPointError):
                bad = dict(batch, fk_observation_q_rad=torch.full_like(batch[AUX[0]], float("nan")))
                model(bad, return_loss=True)
            self.assertIsNone(model.cartesian_context)
            model.eval()
            with self.assertRaisesRegex(ValueError, "forbidden"):
                model(batch)
