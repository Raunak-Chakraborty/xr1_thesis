#!/usr/bin/env python3
"""CPU regressions for the source-bound continuation and its operational boundary."""
import ast
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from run_tcp_expanded_cpu_tests import methods

from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_checkpoint import binding, restore_masters, validate_checkpoint
from mibot.utils.tcp_continuation_cpu_reference import cpu_reference_rope, install_cpu_reference
from mibot.utils.tcp_continuation_device import gpu_guard_shared
from mibot.utils.tcp_continuation_loader import BoundedSampler, LabeledCollator
from mibot.utils.tcp_continuation_loss import Objective, components, historical_flow_safe, historical_frequency
from mibot.utils.tcp_continuation_metrics import paired_by_episode, paths
from mibot.utils.tcp_continuation_operations import copy_verified, evidence_zip, stop_marker
from mibot.utils.tcp_continuation_replay import (
    AUX, approach_axis, array_hash, episode_labels, epoch_permutation, interleave, so3_numpy, verify_draws, targeted_draws,
)
from mibot.utils.tcp_expanded_loss import so3_exp
from tools.dispatch_tcp_continuation import cpu_completed, submit_one

RUN_A, RUN_B = c.VARIANTS
SCALES = {str(h): dict(xyz=.006, rotation=.02) for h in c.HORIZONS}


class Protocol(unittest.TestCase):
    def test_cpu_entrypoint_accepts_only_new_experiment_root(self):
        from tools import prepare_tcp_continuation as prepare
        import sys

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            new_root, old_root = base / "new", base / "old"
            new_root.mkdir()
            old_root.mkdir()
            with patch.object(c, "PREPARATIONS", new_root), patch.object(c.parent, "PREPARATIONS", old_root), \
                    patch.dict(os.environ, {"SLURM_JOB_ID": "123", "CUDA_VISIBLE_DEVICES": "",
                                            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                            "MAX_LENGTH": "12288"}), \
                    patch.object(prepare, "training_environment"), \
                    patch.object(c, "verify_source", return_value="source-fixture"), \
                    patch.object(prepare, "qualify") as qualify:
                output = new_root / "qualification-01"
                with patch.object(sys, "argv", ["prepare", "--output", str(output)]):
                    prepare.main()
                qualify.assert_called_once_with(output, "source-fixture")
                self.assertTrue(output.is_dir())
                with patch.object(sys, "argv", ["prepare", "--output", str(old_root / "wrong")]):
                    with self.assertRaisesRegex(RuntimeError, "dedicated CLAIX CPU preparation"):
                        prepare.main()
                self.assertFalse((old_root / "wrong").exists())

    def test_exact_fresh_epoch_and_every_draw(self):
        history = c.parent.read(c.KIT / "archived_tcp_cpu.json")
        a = np.arange(c.POPULATION, dtype="<i8")
        epoch0 = epoch_permutation(a, 0)
        self.assertEqual(array_hash(epoch0),
                         c.parent.read(c.KIT / "archived_tcp_recipe.json")["schedule_permutation"]["positions_sha256"])
        self.assertEqual(c.parent.digest(history["source_files"]), c.SEED_SOURCE)
        self.assertEqual(len(history["source_files"]), 134)
        epoch1 = epoch_permutation(a, 1)
        self.assertEqual(len(np.unique(epoch1)), 1_158_816)
        self.assertFalse(np.array_equal(epoch0, epoch1))
        target = np.arange(c.DRAWS // 5, dtype="<i8")
        draws = interleave(epoch1, target)
        verify_draws(draws, epoch1, a, a, np.ones_like(a, bool))
        sampler = BoundedSampler(draws)
        self.assertEqual(len(sampler), 384_000)
        np.testing.assert_array_equal(np.fromiter(sampler, dtype=np.int64), draws)
        with self.assertRaises(RuntimeError):
            sampler.set_epoch(1)
        draws[0] = draws[1]
        with self.assertRaisesRegex(RuntimeError, "Draw order"):
            verify_draws(draws, epoch1, a, a, np.ones_like(a, bool))

    def test_calibration_adjustment_trace_and_guards(self):
        spec = c.VARIANTS[RUN_A]
        initial = c.choose_lambda([1, 1, 2], spec)["value"]
        state = c.Calibration(initial, spec)
        for step in c.OBSERVE:
            self.assertAlmostEqual(state.observe(step, 2), initial * step / 1000)
        self.assertAlmostEqual(state.observe(65, 2), .05 * 65 / 1000)
        self.assertAlmostEqual(state.observe(1000, 2), .05)
        with self.assertRaisesRegex(RuntimeError, "hard guard"):
            state.observe(1001, 100)
        with self.assertRaisesRegex(RuntimeError, "once"):
            state.observe(65, 2)
        with self.assertRaisesRegex(RuntimeError, "cannot satisfy"):
            c.choose_lambda([1, 1, 100], spec, initial)
        self.assertEqual(c.frequency_coefficient([0, 4, 8]), .5)
        self.assertEqual(c.frequency_coefficient([0, 1, 2]), 1.)
        with self.assertRaises(RuntimeError):
            c.choose_lambda([0], spec)

    def test_checkpoint_semantics_cursor_and_fp32(self):
        dest = torch.nn.Parameter(torch.zeros(2))
        source = torch.tensor([1.00013, -.10097])
        self.assertFalse(torch.equal(source.bfloat16().float(), source))
        rows = [dict(name="model.p", shape=[2], group="adamw_no_decay")]
        state = {"model.p": source}
        proof = restore_masters({"model.p": dest}, state, rows)
        self.assertEqual(proof["model.p"]["bytes"], 8)
        self.assertTrue(torch.equal(dest, source))
        with self.assertRaises(RuntimeError):
            restore_masters({"model.p": torch.nn.Parameter(dest.bfloat16())}, state, rows)
        report = dict(rows=rows, inventory_sha256="fixture", routing_sha256="fixture")
        recipe = c.recipe_identity(RUN_A) | dict(source_sha256="fixture", position_sha256="draws",
                 global_sha256="global", calibration={"value": .1})
        saved = {c.META: binding(recipe, report), "state_dict": state, "global_step": 1,
                 "cursor": dict(parent_step=48000, local_step=1, exposure_step=48001, draws=24),
                 "qualification": "cpu_probe", "calibration": dict(initial=.1, trace=[[1, 1.]], final=None),
                 "optimizer_order": [["adamw_no_decay", ["model.p"]]], "scheduler": {"last_epoch": 1},
                 "optimizer": dict(param_groups=[dict(group_name="adamw_no_decay", params=[0],
                                                      use_muon=False, step=1)],
                                   state={0: dict(exp_avg=torch.zeros(2), exp_avg_sq=torch.zeros(2))})}
        self.assertEqual(validate_checkpoint(saved, recipe, report, production=False), 1)
        for changes in (dict(run_id=RUN_B), dict(source_sha256="other"), dict(parent_sha256="joint"),
                        dict(semantics={"joint": True})):
            bad = copy.deepcopy(saved)
            bad[c.META].update(changes)
            with self.assertRaises(RuntimeError):
                validate_checkpoint(bad, recipe, report, production=False)
        with self.assertRaises(RuntimeError):
            validate_checkpoint(saved | dict(global_step=2), recipe, report, production=False)
        with self.assertRaises(RuntimeError):
            validate_checkpoint(saved, recipe, report)

    def test_versioned_resources_and_schedule_source(self):
        for run, spec in c.VARIANTS.items():
            short = run.split("-")[2]
            wrapper = (c.KIT / f"train_{short}.sbatch").read_text()
            hours, minutes, seconds = map(int, spec["walltime"].split(":"))
            self.assertEqual(3600 * hours + 60 * minutes + seconds - spec["cutoff"], 1200)
            for flag in ("--partition=c23g", "--gres=gpu:1", "--cpus-per-task=12",
                         f"--time={spec['walltime']}", "--signal=B:USR1@1200"):
                self.assertIn(f"#SBATCH {flag}", wrapper)
        source = (c.parent.SOURCE_ROOT / "xr1/mibot/models/runner/doosan_fresh_runner.py").read_text()
        func = next(item for item in ast.parse(source).body
                    if isinstance(item, ast.FunctionDef) and item.name == "cosine_factor")
        import math
        namespace = {"math": math}
        exec(compile(ast.Module(body=[func], type_ignores=[]), "<legacy cosine>", "exec"), namespace)
        factor = namespace["cosine_factor"]
        self.assertEqual([factor(n, c.WARMUP, c.STEPS, c.FLOOR) for n in (0, 250, 16000)], [.1, 1., .25])

    def test_cpu_operators_and_shared_gpu_metadata_only(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaisesRegex(RuntimeError, "CUDA-hidden"):
                install_cpu_reference()
        x = torch.randn(1, 1, 2, 4)
        angles = torch.zeros(1, 2, 4)
        q, k = cpu_reference_rope(x, x, angles.cos(), angles.sin())
        self.assertTrue(torch.equal(x, q) and torch.equal(q, k))
        uuid = "GPU-12345678-1234-1234-1234-abcdefabcdef"
        cli = lambda *args, **kwargs: f"0, {uuid}, NVIDIA RTX A5000, 20000, 24564"
        self.assertEqual(gpu_guard_shared(0, cli=cli), uuid)
        with self.assertRaises(RuntimeError):
            gpu_guard_shared(0, min_free=24000, cli=cli)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "wrong"}):
            with self.assertRaisesRegex(RuntimeError, "UUID mismatch"):
                gpu_guard_shared(0, worker=True, min_free=0, cli=cli)

    def test_namespace_and_checkpoint_audit_reuse(self):
        from tools.evaluate_tcp_continuation import audit_attempt, namespace_check
        from types import SimpleNamespace
        import sys

        namespace_check()
        with patch.dict(sys.modules, {"mibot.fixture": SimpleNamespace(__file__="/tmp/other/mibot.py")}):
            with self.assertRaisesRegex(RuntimeError, "namespace shadowing"):
                namespace_check()
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            entry, parity = {"step": 2000}, {"exact": True}
            arrays = folder / "predictions.npz"
            np.savez(arrays, predictions=np.zeros(4))
            audit = folder / "audit.json"
            c.parent.exclusive_json(audit, dict(entry=entry, parity=parity, windows=476,
                                                predictions_sha256=c.parent.sha(arrays)))
            c.parent.write_sidecar(audit)
            self.assertIsNotNone(audit_attempt(folder, entry, parity))
            self.assertIsNone(audit_attempt(folder, {"step": 4000}, parity))
            arrays.write_bytes(b"partial")
            self.assertIsNone(audit_attempt(folder, entry, parity))

    def test_recover_partial_submit_and_archive(self):
        calls = []
        current = {}
        def cli(*args):
            if args[0] == "sbatch":
                calls.append(args)
                if len(calls) == 1:
                    current["first"] = "303"
                    raise ConnectionError("lost reply")
                return "304;cluster"
            if args[0] == "squeue" and args[3] in current:
                return f"{current[args[3]]}|{args[3]}"
            return ""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run"
            stop_marker(run).touch()
            with self.assertRaises(RuntimeError):
                submit_one(root / "first.jobid", "first", ["sbatch"], run, cli)
            stop_marker(run).unlink()
            with self.assertRaises(ConnectionError):
                submit_one(root / "first.jobid", "first", ["sbatch"], run, cli)
            self.assertEqual(submit_one(root / "first.jobid", "first", ["sbatch"], run, cli), "303")
            self.assertEqual(submit_one(root / "second.jobid", "second", ["sbatch"], run, cli), "304")
            self.assertEqual(submit_one(root / "first.jobid", "first", ["sbatch"], run, cli), "303")
            self.assertEqual(len(calls), 2)
            payload = root / "payload.txt"
            payload.write_text("test")
            archive = root / "test.zip"
            evidence_zip(archive, {"payload.txt": payload})
            evidence_zip(archive, {"payload.txt": payload})
            copy_verified(payload, root / "copy", c.parent.sha(payload), link=True)
            self.assertEqual(payload.stat().st_ino, (root / "copy").stat().st_ino)
            payload.write_text("different")
            with self.assertRaises(RuntimeError):
                evidence_zip(archive, {"payload.txt": payload})
        cpu_completed(3, lambda *args: "3|COMPLETED|0:0")
        with self.assertRaisesRegex(RuntimeError, "COMPLETED"):
            cpu_completed(3, lambda *args: "3|FAILED|1:0")


class Physical(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_known_composition_and_axis(self):
        vectors = np.array([[np.pi / 2, 0, 0], [0, np.pi / 2, 0]])
        expected = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
        r = so3_exp(torch.tensor(vectors))
        np.testing.assert_allclose((r[1] @ r[0]).numpy(), expected, atol=1e-10)
        np.testing.assert_allclose(so3_numpy(vectors), r.numpy(), atol=1e-10)
        x = np.linspace(0, .009, 30)
        xyz = np.stack((x, x, -x), 1)
        axis, kind = approach_axis(xyz, np.ones(30, bool), "angled_insertion", 29)
        self.assertEqual(kind, "measured_angled_axis")
        np.testing.assert_allclose(axis, [1 / np.sqrt(3), 1 / np.sqrt(3), -1 / np.sqrt(3)])
        axis, kind = approach_axis(xyz, np.ones(30, bool), "vertical_insertion", 29)
        self.assertEqual(kind, "measured_approach_not_z_aligned")
        self.assertFalse(axis.any())
        _, _, rotation = paths(np.c_[np.zeros((2, 3)), vectors], np.c_[np.zeros((2, 3)), vectors[::-1]])
        self.assertGreater(rotation[-1], 70)

    def test_release_geometry_uses_measured_pose_and_h8_validity(self):
        n = 75
        xyz = np.zeros((n, 3))
        xyz[:, 2] = np.r_[np.linspace(.009, 0, 51), np.zeros(n - 51)]
        angles = np.zeros((n, 3))
        grip = (np.arange(n) > 61).astype(int)
        actions = np.zeros((n, 7))
        actions[:-1, :3] = np.diff(xyz, axis=0)
        actions[:-1, 6] = grip[1:]
        actions[-1, 6] = 1
        record = dict(relative_episode="fixture/vertical_insertion/square_peg/episode/episode.json",
                      num_frames=n, release_frame=61, invalid_action_indices=[40, n - 1])
        episode = dict(actions=dict(semantic=actions), proprios=dict(tcp_pos=xyz, tcp_rotvec=angles, gripper=grip),
                       xr1_export=dict(reference_indices=np.arange(n), action_target_reference_indices=np.arange(n)+1))
        near, held, displacement, axis, distance, scales, info, xp, rp = episode_labels(episode, record, np.ones(n, bool))
        self.assertEqual(info["stable_reference"], 49)
        self.assertEqual(info["pre_release"], 61)
        self.assertTrue(near[50] and held[50] and displacement[50] == 0)
        self.assertFalse(near[39] or near[56])
        self.assertLessEqual(distance[near].max(), .005)
        self.assertEqual(len(scales[30][0]), n - 30 - 30)
        np.testing.assert_array_equal(axis, [0, 0, 1])
        episode["actions"]["semantic"][60, 6] = 1
        with self.assertRaisesRegex(RuntimeError, "next measured binary"):
            episode_labels(episode, record, np.ones(n, bool))

    def test_reference_gap_reproduces_old_rotation_failure(self):
        # Same 450-row episode layout and historical invalid row 101 as the
        # failed real record, with synthetic poses/actions (not raw train JSON).
        n = 450
        refs = np.arange(n)
        refs[102:] += 1
        orientation = np.zeros((n, 3))
        orientation[:, 2] = .0003 * refs
        xyz = np.zeros((n, 3))
        xyz[:, 2] = np.maximum(0, .009 - np.arange(n) * .00003)
        grip = (np.arange(n) > 431).astype(int)
        actions = np.zeros((n, 7))
        actions[:-1, :3] = np.diff(xyz, axis=0)
        actions[:-1, 3:6] = [0., 0., .0003]
        actions[:-1, 6] = grip[1:]
        actions[-1, 6] = 1
        record = dict(relative_episode="cranfield_converted/angled_insertion/round_peg/episode_000003/episode_000003.json",
                      num_frames=n, release_frame=431, invalid_action_indices=[101, 449])
        obj = dict(actions=dict(semantic=actions), proprios=dict(tcp_pos=xyz, tcp_rotvec=orientation, gripper=grip),
                   xr1_export=dict(reference_indices=refs, action_target_reference_indices=refs+1))
        old = np.linalg.norm(so3_numpy(actions[:-1, 3:6]) @ so3_numpy(orientation[:-1])
                             - so3_numpy(orientation[1:]), axis=(1, 2))
        self.assertGreater(old.max(), 2e-4)
        _, _, _, _, _, scales, meta, xp, rp = episode_labels(obj, record, np.ones(n, bool))
        audit = meta["rotation_audit"]
        self.assertEqual(audit["gap_rotation_mismatch_rows"], [101])
        self.assertEqual(audit["consecutive_rotation_mismatch_rows"], [])
        self.assertEqual((xp[100], rp[100], xp[101], rp[101]), (1, 1, 0, 0))
        self.assertEqual(rp[102], 30)
        self.assertEqual(len(scales[1][1]), n - 2)
        actions[150, 5] += .005
        _, _, _, _, _, _, meta, xp, rp = episode_labels(obj, record, np.ones(n, bool))
        self.assertEqual(meta["rotation_audit"]["consecutive_rotation_mismatch_rows"], [150])
        self.assertEqual((xp[150], rp[150]), (30, 0))
        actions[:-1, 5] += .01
        with self.assertRaisesRegex(RuntimeError, "Too much unverified rotation"):
            episode_labels(obj, record, np.ones(n, bool))

    def test_geometry_prefix_mask_does_not_change_base_flow(self):
        shape = (4, 30, 60)
        mask = torch.zeros(shape, dtype=torch.bool)
        mask[..., :7] = True
        truth = torch.zeros(shape)
        pred = torch.zeros(shape)
        pred[:, 1:, :6] = .01
        pred.requires_grad_()
        fields = torch.tensor([[1., 1., 0., 0., 1., 1., 1.]]).repeat(4, 1)
        terms = components(truth, torch.zeros(4, 1, 1), pred, truth, mask, torch.zeros(30, 60),
                           torch.ones(30, 60), fields, SCALES, c.VARIANTS[RUN_B])
        self.assertEqual(terms["loss_geometry"].item(), 0.)
        self.assertEqual(terms["h3_xyz_axes"].item(), 0)
        self.assertEqual(terms["h3_rotation_windows"].item(), 0)
        terms["loss_geometry"].backward()
        self.assertEqual(pred.grad.abs().max().item(), 0.)
        mse, _ = historical_flow_safe(pred, truth, mask, None, [17, 18, 19])
        self.assertGreater(mse.item(), 0.)

    def test_real_batch24_fixture_geometry_schema(self):
        from tools.prepare_tcp_continuation import batch24_fixture
        rng = torch.Generator().manual_seed(19)
        action = torch.randn((24, 30, 60), generator=rng) * .1
        mask = torch.zeros_like(action, dtype=torch.bool)
        mask[..., :7] = True
        fields = torch.tensor([[1., 1., 0., 0., 1., 30., 30.]]).repeat(24, 1)
        fields[0, 5:] = 3
        report = batch24_fixture({"action": action, "action_mask": mask, AUX: fields},
                                 torch.zeros(30, 60), torch.full((30, 60), .001), SCALES)
        self.assertEqual(set(report), set(c.VARIANTS))
        self.assertTrue(all(row["geometry_grad"] > 0 for row in report.values()))

    def test_target_support_fallback_is_explicit_and_deterministic(self):
        episodes = np.repeat(np.arange(9), 4)
        groups = np.array(["a"] * 4 + ["b"] * 3 + ["c"] * 2)
        quiet = np.zeros(len(episodes), bool)
        quiet[:8] = True
        pool = np.arange(len(episodes))
        weights = dict(a=4, b=3, c=2)
        selected, support = targeted_draws(pool, episodes, groups, weights, quiet, 100)
        again, _ = targeted_draws(pool, episodes, groups, weights, quiet, 100)
        np.testing.assert_array_equal(selected, again)
        self.assertFalse(support["c"]["eligible"])
        self.assertEqual(support["b"]["quiet_draws"], 0)
        self.assertEqual(len(selected), 100)
        self.assertFalse(np.isin(groups[episodes[selected]], ["c"]).any())
        self.assertTrue(quiet[selected].any() and (~quiet[selected]).any())

    def test_alignment_isotropic_fallback_and_horizon_scales(self):
        shape = (4, 30, 60)
        mask = torch.zeros(shape, dtype=torch.bool)
        mask[:, :8, :7] = True
        pred = torch.zeros(shape)
        pred[:, :8, 0] = 1.
        truth, std = torch.zeros(shape), torch.full((30, 60), .001)
        spec = c.VARIANTS[RUN_B]
        def output(fields, scales):
            return components(truth, torch.zeros(4, 1, 1), pred, truth, mask, torch.zeros(30, 60),
                              std, torch.tensor([fields + [30, 30]]).repeat(4, 1), scales, spec)
        transverse = output([1, 0, 0, 0, 1.], SCALES)["geometry_near"].item()
        axial = output([1, 0, 1, 0, 0.], SCALES)["geometry_near"].item()
        fallback = output([1, 0, 0, 0, 0.], SCALES)
        self.assertEqual(fallback["axis_fallback_windows"].item(), 4)
        self.assertAlmostEqual(transverse, 2 * axial, places=6)
        self.assertAlmostEqual(float(fallback["geometry_near"]), 3 * axial, places=6)
        scales = copy.deepcopy(SCALES)
        scales["8"]["xyz"] *= 2
        scaled = output([1, 0, 0, 0, 0.], scales)
        self.assertLess(scaled["h8_xyz"].item(), fallback["h8_xyz"].item())
        self.assertEqual(scaled["h5_xyz"].item(), fallback["h5_xyz"].item())

    def test_invalid_pad_zero_and_true_quiet(self):
        shape = (4, 30, 60)
        truth, mask = torch.zeros(shape), torch.zeros(shape, dtype=torch.bool)
        mask[:, :8, :7] = True
        truth[:, :8, 0] = .00001
        mean, std = torch.zeros(30, 60), torch.ones(30, 60)
        fields = torch.tensor([[1., 1., 0, 0, 1, 30, 30]]).repeat(4, 1)
        noisy, timestep = torch.zeros(shape), torch.zeros(4, 1, 1)
        pred = truth.detach().clone()
        pred[~mask] = float("nan")
        pred.requires_grad_()
        terms = components(noisy, timestep, pred, truth, mask, mean, std, fields, SCALES, c.VARIANTS[RUN_B])
        self.assertEqual(terms["geometry_quiet"].item(), 0.)
        terms["loss_geometry"].backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(terms["h30_xyz_axes"].item(), 0)
        pred = torch.zeros(shape, requires_grad=True)
        terms = components(noisy, timestep, pred, truth, mask, mean, std, fields, SCALES, c.VARIANTS[RUN_B])
        self.assertGreater(terms["geometry_quiet"].item(), 0.)
        with torch.no_grad():
            pred[0, 0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            components(noisy, timestep, pred, truth, mask, mean, std, fields, SCALES, c.VARIANTS[RUN_B])
        empty = components(noisy, timestep, pred, truth, mask & False, mean, std, fields, SCALES, c.VARIANTS[RUN_B])
        empty["loss_geometry"].backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_historical_loss_and_objective_backward_at_repeat4(self):
        source = (c.parent.SOURCE_ROOT / "xr1/mibot/models/VLA/XR1.py").read_text()
        from types import SimpleNamespace
        legacy = methods(source, ("compute_flow_loss",))["compute_flow_loss"]
        torch.manual_seed(7)
        target = torch.rand(96, 30, 60)
        velocity = torch.randn_like(target).requires_grad_()
        mask = torch.zeros_like(target, dtype=torch.bool)
        mask[..., :7] = True
        old_mse, old_fft = legacy(SimpleNamespace(freq_excluded_dims=[17, 18, 19]),
                                  velocity, target, mask, torch.ones_like(target))
        new_mse, new_fft = historical_flow_safe(velocity, target, mask, None, [17, 18, 19])
        torch.testing.assert_close(old_mse, new_mse)
        torch.testing.assert_close(old_fft, new_fft)
        padded = mask.clone()
        padded[:, 16, 0] = False
        moved = velocity.detach().clone()
        moved[:, 16, 0] = 100
        x = historical_flow_safe(velocity, target, padded, None, [17, 18, 19])
        y = historical_flow_safe(moved, target, padded, None, [17, 18, 19])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(x, y, strict=True)))
        exact_old = historical_frequency(velocity, target, padded, [17, 18, 19])
        changed_old = historical_frequency(moved, target, padded, [17, 18, 19])
        self.assertNotEqual(float(exact_old), float(changed_old))
        choice, score = torch.ones(3, requires_grad=True), torch.ones(3, requires_grad=True)
        base = dict(noisy=torch.zeros_like(target), timestep=torch.zeros(96, 1, 1), velocity=velocity,
                    target=target, mask=mask, focus=None, excluded_dims=[17, 18, 19],
                    raw_action=target[::4], fields=torch.tensor([[1., 1, 0, 0, 1., 30, 30]]).repeat(24, 1),
                    loss_choice=choice.square().mean(), loss_score=score.square().mean(), choice=choice, score=score,
                    step=1)
        for run_id in c.VARIANTS:
            with self.subTest(run=run_id):
                objective = Objective(torch.zeros(30, 60), torch.full((30, 60), .001), SCALES, run_id, initial=.1)
                result = objective(**base)
                ref = .5 * old_mse + old_fft + base["loss_choice"]
                actual, = torch.autograd.grad(result["loss"], velocity, retain_graph=True)
                observed, = torch.autograd.grad(result["loss_geometry"], velocity, retain_graph=True)
                original, = torch.autograd.grad(ref, velocity, retain_graph=True)
                self.assertGreater(float(observed.norm()), 0)
                self.assertEqual(result["near_windows"].item(), 96)
                torch.testing.assert_close(actual, original + result["geometry_weight"] * observed)
        self.assertIn("return objective(", source)
        self.assertIn("model_inputs.pop(AUX)", (c.parent.SOURCE_ROOT /
            "xr1/mibot/models/runner/doosan_tcp_continuation_runner.py").read_text())

    def test_actual_xr1_forward_hook_drives_backward(self):
        from types import SimpleNamespace
        from mibot.utils.model_utils import auto_cast

        source = (c.parent.SOURCE_ROOT / "xr1/mibot/models/VLA/XR1.py").read_text()
        actual = methods(source, ("forward", "_repeat", "compute_flow_loss", "compute_choice_loss"))

        class Backbone:
            training = True
            training_repeat = 4
            n_choices = 5
            motion_focus_loss = (2., 1.25, .75)
            freq_coefficient = 1.
            freq_excluded_dims = [17, 18, 19]
            beta = SimpleNamespace(sample=lambda shape: torch.full(shape, .4))

            def __init__(self):
                self.async_train = False
                self.velocity = torch.nn.Parameter(torch.tensor(.2))
                self.choice = torch.nn.Parameter(torch.tensor(.3))
                self.score = torch.nn.Parameter(torch.tensor(.4))

            def vlm(self, **kwargs):
                self.keys = set(kwargs)
                return SimpleNamespace(hidden_states=torch.ones(1, 2, 1), past_key_values=[],
                                       position_ids=torch.zeros(3, 1, 2, dtype=torch.long),
                                       attention_mask=torch.ones(1, 2, dtype=torch.bool))

            def _unpad(self, k, p, a, segments):
                return k, p, a

            def rotary_emb(self, *args):
                return None

            def state_projector_choice(self, state):
                return state

            def state_projector(self, state):
                return state

            def action_projector_choice(self, inputs):
                return (inputs * self.choice).repeat(1, 300)

            def score_projector_choice(self, inputs):
                return (inputs * self.score).repeat(1, 5)

            def dit_forward(self, action, step, **kwargs):
                return action.float() * self.velocity

        actual["forward"] = auto_cast(actual["forward"])
        model = type("Actual", (Backbone,), actual)()
        truth = torch.ones(1, 30, 60)
        mask = torch.zeros_like(truth, dtype=torch.bool)
        mask[..., :7] = True
        batch = dict(input_ids=torch.tensor([[9, 11]]), action=truth, action_mask=mask,
                     state=torch.zeros(1, 1, 60), vlm_action_actual_length=torch.tensor([1]),
                     vlm_action_target=torch.ones(1, 60), vlm_action_mask=mask[:, 0])
        torch.manual_seed(7)
        legacy = model.forward(dict(batch), return_loss=True)
        for run_id in c.VARIANTS:
            fields = torch.tensor([[1., 1, 0, 0, 1., 30, 30]])
            objective = Objective(torch.zeros(30, 60), torch.full((30, 60), .001), SCALES, run_id)
            torch.manual_seed(7)
            zero = model.forward(dict(batch), return_loss=True, tcp_continuation=(objective, truth, fields, 1))
            torch.testing.assert_close(zero["loss"], legacy["loss"])
            objective.calibration = c.Calibration(.1, c.VARIANTS[run_id])
            torch.manual_seed(7)
            enabled = model.forward(dict(batch), return_loss=True, tcp_continuation=(objective, truth, fields, 1))
            self.assertEqual(enabled["near_windows"].item(), 4)
            self.assertNotIn(AUX, model.keys)
            self.assertNotIn("tcp_continuation", model.keys)
            self.assertGreater(float(enabled["loss"] - zero["loss"]), 0)
            full, = torch.autograd.grad(enabled["loss"], model.velocity, retain_graph=True)
            geom, = torch.autograd.grad(enabled["loss_geometry"], model.velocity)
            base, = torch.autograd.grad(zero["loss"], model.velocity)
            torch.testing.assert_close(full, base + enabled["geometry_weight"] * geom)

    def test_pack_fields_do_not_enter_processor(self):
        def standard(samples):
            self.assertTrue(all(AUX not in sample for sample in samples))
            return {"input_ids": torch.arange(len(samples))}
        for size in (1, 24):
            batch = LabeledCollator(standard)([{"name": i, AUX: np.ones(7, np.float32) * i} for i in range(size)])
            self.assertEqual(batch[AUX].shape, (size, 7))
            torch.testing.assert_close(batch[AUX][:, 0].repeat_interleave(4),
                                       torch.arange(size).repeat_interleave(4).float())

    def test_real_archived_common_support_and_bootstrap(self):
        selected = c.parent.read(c.parent.KIT / "reference/evaluator/selection476.json")["windows"]
        rows = c.parent.read(c.KIT / "val476_common_prefix.json")["windows"]
        self.assertEqual(sum(r["valid"] == 30 for r in rows), 451)
        self.assertEqual(sum(r["near"] for r in rows), 100)
        self.assertEqual([(r["episode"], r["frame"], r["seed"]) for r in rows],
                         [(w["episode_relative"], w["frame_index"], w["seed"]) for w in selected])
        self.assertEqual(paired_by_episode([1, 2, 3], [2, 3, 4], ["a", "a", "b"])["ci95"], [-1., -1.])


if __name__ == "__main__":
    unittest.main(verbosity=2)
