import hashlib
import json
from pathlib import Path
import tempfile
import sys
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from artifacts import atomic, bind, digest, evidence, lock, read, sha
from campaign import complete, foreground, keys, plan_work, publish, read_shard
from corpus import Episode, selection
from geometry import angle, historical, inverse, native, quat, rotate, rotvec, target_check
from interventions import (GAIN_KINDS, NULL, SEEDS, conditions, gains, plan_pairs, plan_within, stable_seed,
                           target_difference)
from scoring import PRIMARY, Baselines, direction, endpoint, events, paired, summarize, window_scores
from reference.gpu_guard import gpu_guard_shared
from workstation import GPU_UUIDS, gpu_guard


def episode(name="cranfield_converted/vertical_insertion/square_peg/a/a.json", *, gap=None, release=39,
            velocity=(.0001, 0, 0)):
    n = 48
    idx = np.arange(n)
    if gap is not None:
        idx[gap:] += 1
    pos = np.arange(n)[:, None] * velocity
    return Episode(name, dict(num_frames=n, proprios=dict(tcp_pos=pos.tolist(), tcp_rotvec=np.zeros((n, 3)),
        joint_pos=np.zeros((n, 6)), joint_vel=np.zeros((n, 6)), gripper=(np.arange(n) > release).astype(int)),
        xr1_export=dict(reference_indices=idx, action_target_reference_indices=idx + 1)))


class Geometry(unittest.TestCase):
    def test_native_offsets_historical_increments_and_rotated_frame(self):
        q = quat(np.array([0., 0., np.pi / 2]))
        a = np.zeros((3, 6))
        a[:, 0] = [1., 2., 3.]
        p = native(a, q)
        np.testing.assert_allclose(p.base, [[0, 1, 0], [0, 2, 0], [0, 3, 0]], atol=2e-15)
        np.testing.assert_allclose(p.tool, a[:, :3], atol=2e-15)
        np.testing.assert_allclose(historical(a, q).base[:, 0], [1., 3., 6.])
        self.assertAlmostEqual(endpoint(p, p, 3)["xyz_mm"], 0.)

    def test_noncommuting_rotation_left_composition(self):
        a = np.array([[0, 0, 0, np.pi / 2, 0, 0], [0, 0, 0, 0, np.pi / 2, 0]])
        p = historical(a, quat(np.zeros(3)))
        np.testing.assert_allclose(p.orientation[-1], [.5, .5, -.5, .5], atol=1e-15)
        self.assertGreater(angle(p.orientation[-1], historical(a[::-1], quat(np.zeros(3))).orientation[-1]), 1.)

    def test_gap_release_and_mask_intersection(self):
        ep = episode(gap=12, release=37)
        mask = np.ones((30, 60), bool)
        mask[5, 2] = False
        self.assertEqual(ep.support(0, mask), dict(native=11, historical=5, holding_segment=11, common=5))
        self.assertEqual(ep.support(36)["common"], 1)
        self.assertEqual(ep.support(37)["common"], 0)
        self.assertIsNone(ep.goal(10))
        self.assertIsNotNone(ep.goal(12))
        self.assertIsNone(ep.prior(13))
        self.assertEqual(ep.support(47)["common"], 0)

    def test_measurement_target(self):
        ep = episode()
        motion = np.tile([.0001, 0, 0, 0, 0, 0], (30, 1))
        target_check(historical(motion, ep.orientation[0]), ep.truth(0, 30))
        with self.assertRaises(AssertionError):
            target_check(native(motion, ep.orientation[0]), ep.truth(0, 30))


class Metrics(unittest.TestCase):
    def test_errors_bias_and_zero_denominator(self):
        o = quat(np.array([0., 0., np.pi / 2]))
        t = np.zeros((30, 6))
        p = t.copy()
        p[:, :3] = [.001, 0, .002]
        result = endpoint(native(p, o), native(t, o), 8)
        self.assertAlmostEqual(result["tool_xy_mm"], 1.)
        self.assertAlmostEqual(result["tool_axial_mm"], 2.)
        self.assertEqual(result["quiet_drift_xy_mm"], 1.)
        self.assertIsNone(result["lateral_gain"])
        self.assertIsNone(direction([0., 0.], [0., 0.])["cosine"])

    def test_pair_gains_and_repeated_seeds(self):
        a, b = np.array([0., 0.]), np.array([2., 3.])
        image = gains(a, b, a, b, b)
        self.assertAlmostEqual(image["image"]["gain"], 1.)
        self.assertAlmostEqual(image["image_reverse_at_b"]["gain"], 1.)
        self.assertEqual(image["state"]["gain"], 0.)
        state = gains(a, a, b, b, b)
        self.assertEqual(state["image"]["gain"], 0.)
        self.assertAlmostEqual(state["state"]["gain"], 1.)
        self.assertLess(gains(a, -b, a, -b, b)["image"]["gain"], 0.)
        self.assertIsNone(gains(a, a, a, a, a)["image"]["gain"])
        seeds = [stable_seed("pair", n) for n in range(8)]
        self.assertEqual(len(set(seeds)), 8)
        self.assertEqual(seeds, [stable_seed("pair", n) for n in range(8)])

    def test_multi_step_events(self):
        o = quat(np.zeros(3))
        action = np.zeros((30, 6))
        action[15:22, 0] = .0002
        action[22:, 0] = -.0004
        path = historical(action, o)
        result = events(path, path, 30)["0.05/0.25"]
        self.assertGreater(result["onset"], 0)
        self.assertEqual(result["onset"], result["onset_matches"])
        self.assertTrue(all(d == 0 for d in result["onset_nearest_delay_steps"]))

    def test_episode_weighting_and_support(self):
        rows = [dict(episode=e, frame=f, seed=s, value=v) for e, f, s, v in
                [("a", 0, 0, 0.), ("a", 0, 0, 0.), ("a", 0, 1, 2.), ("b", 1, 0, 5.)]]
        score = paired(rows, lambda r: r["value"])
        self.assertEqual(score["estimate"], 3.)
        self.assertEqual((score["rows"], score["observations"], score["unique_observation_seeds"]), (4, 2, 3))
        self.assertIsNone(paired(rows, lambda _: [1, 0], ratio=True)["estimate"])

    def test_train_only(self):
        a = episode()
        with self.assertRaisesRegex(RuntimeError, "leakage"):
            Baselines([a], {a.name})
        baseline = Baselines([a], set())
        p = baseline.predict(a, 5, 15)
        np.testing.assert_allclose(p["task_mean"], [1.5, 0, 0], atol=1e-12)

    def test_natural_match_same_task_other_episode(self):
        a, b = episode(velocity=(0, 0, 0)), episode(
            "cranfield_converted/vertical_insertion/square_peg/b/b.json", velocity=(0.00005, 0, 0))
        result = plan_pairs({a.name: a, b.name: b})
        contrast = [p for p in result["pairs"] if p["kind"] == "contrast"]
        self.assertTrue(contrast)
        self.assertTrue(all(p["a"]["episode_relative"] != p["b"]["episode_relative"]
                            and p["target_norm_mm"] >= .5 for p in contrast))


def wandering(name, seed, task="cranfield_converted/vertical_insertion/square_peg"):
    """Smooth descent with persistent lateral motion. Its changes are unpredictable without the scene."""
    rng = np.random.default_rng(seed)
    n = 420
    lateral = np.zeros((n, 2))
    for i in range(1, n):
        lateral[i] = .96 * lateral[i - 1] + rng.normal(0, .000025, 2)
    tilt = quat(np.array([np.pi - .1 * rng.random(), .05 * rng.random(), rng.uniform(-.5, .5)]))
    step = np.column_stack((lateral, np.full(n, .0001)))
    pos = rng.uniform(-.2, .2, 3) + rotate(tilt, np.vstack((np.zeros(3), step[:-1].cumsum(axis=0))))
    idx = np.arange(n)
    joints = np.column_stack((pos, np.tile(rotvec(tilt), (n, 1))))
    return Episode(f"{task}/{name}/{name}.json", dict(num_frames=n, proprios=dict(
        tcp_pos=pos, tcp_rotvec=joints[:, 3:], joint_pos=joints, joint_vel=np.gradient(joints, axis=0),
        gripper=(idx > n - 5).astype(int)), xr1_export=dict(
            reference_indices=idx, action_target_reference_indices=idx + 1)))


def score_policy(policy, val, baselines):
    rows = []
    for ep in val:
        for f in range(6, 340, 7):
            motion = np.zeros((30, 6))
            motion[:, :3] = rotate(ep.orientation[f], policy(ep, f))
            scores, timing = window_scores(historical(motion, ep.orientation[f]), ep, f, ep.support(f), baselines)
            rows.append(dict(episode=ep.name, frame=f, seed=0, task=ep.task, phase=ep.phase(f), goal_axial_mm=None,
                             horizons=scores, events=timing, support=ep.support(f)))
    return summarize(rows, {ep.task for ep in val})["all"]["horizons"]["15"]


class Controls(unittest.TestCase):
    """The primary score must reject a policy that cannot see and accept one that can."""

    def test_known_negative_and_positive_policies(self):
        train = [wandering(f"t{i}", i) for i in range(12)]
        val = [wandering(f"v{i}", 100 + i) for i in range(6)]
        fitted = Baselines(train, {e.name for e in val})
        velocity = score_policy(lambda ep, f: np.tile(ep.tool_velocity(f), (30, 1)), val, fitted)
        sighted = score_policy(lambda ep, f: rotate(inverse(ep.orientation[f]), np.diff(
            ep.position[f:f + 31], axis=0)) * .8, val, fitted)
        self.assertGreater(velocity["paired_skill_vs_blind"]["estimate"], .2)
        self.assertLess(velocity[PRIMARY]["estimate"], .1)
        self.assertGreater(sighted[PRIMARY]["estimate"], .8)
        self.assertLess(velocity["state_removed_gain"]["episode_mean"], .1)
        self.assertGreater(sighted["state_removed_gain"]["episode_mean"], .5)
        # A blind policy still looks good on raw direction, so raw direction is never evidence alone.
        self.assertGreater(velocity["lateral_same_direction"]["episode_mean"], .7)

    def test_goal_is_scoring_only(self):
        ep = wandering("x", 1)
        fitted = Baselines([ep], set())
        before = fitted.predict(ep, 50, 15)
        moved = wandering("x", 1)
        moved.goal = lambda frame: np.array([.1, .1, .1])
        after = Baselines([ep], set()).predict(moved, 50, 15)
        for key in before.keys() - {"oracle_future_goal_proxy"}:
            np.testing.assert_array_equal(before[key], after[key])


class FakeInputs:
    """Real PIL images through the real builder. Only the tokenizer and processor are replaced."""

    def __init__(self):
        from PIL import Image
        import torch
        self.cells = {}
        for i, name in enumerate(("a", "b")):
            views = [dict(type="image", image=Image.new("RGB", (64, 32), (40 * i + 20, 90, c))) for c in (10, 200)]
            messages = [dict(role="user", content=[*views, dict(type="text", text=f"instruction {name}")]),
                        dict(role="assistant", content=[dict(type="text", text="ok")])]
            self.cells[name] = messages, dict(state=torch.full((1, 60), 1. + i))

    def item(self, window):
        return self.cells[window]

    def pack(self, messages, sample):
        import torch
        parts = messages[0]["content"]
        pixels = np.stack([np.asarray(p["image"]) for p in parts if p["type"] == "image"])
        text = "".join(p["text"] for p in parts if p["type"] == "text")
        return dict(state=sample["state"].unsqueeze(0), pixel_values=torch.from_numpy(pixels.copy()),
                    input_ids=torch.tensor([list(text.encode())]))

    def clean(self, window):
        return self.pack(*self.item(window)), None


class Interventions(unittest.TestCase):
    def test_real_builder_matches_worker_mapping_for_every_kind(self):
        from models import interventions
        for kind in SEEDS:
            pair = dict(id="p", kind=kind, a="a", b="b", seeds=[1, 2])
            built = interventions(FakeInputs(), pair)
            worker = [k[2] for k in keys(dict(kind="natural", pairs=[pair])) if k[1] == 1]
            self.assertEqual(list(built), worker, kind)
            self.assertEqual(list(built), list(conditions(kind)), kind)

    def test_real_builder_changes_only_the_named_input(self):
        import torch
        from models import interventions
        c = interventions(FakeInputs(), dict(id="p", kind="contrast", a="a", b="b", seeds=[1]))
        for changed, clean, keys_changed in (
                ("AB", "AA", {"pixel_values"}), ("BA", "AA", {"state"}), ("A_state_mask", "AA", {"state"}),
                ("A_black", "AA", {"pixel_values"}), ("A_shift", "AA", {"pixel_values"}), (NULL, "AA", set()),
                ("B_state_mask", "BB", {"state"}), ("B_black", "BB", {"pixel_values"})):
            self.assertEqual({k for k in c[clean] if not torch.equal(c[clean][k], c[changed][k])}, keys_changed, changed)
        # Wrist swap touches view 1 only, external swap view 0 only.
        for name, view in (("AB_wrist", 1), ("AB_external", 0)):
            same = [torch.equal(c[name]["pixel_values"][i], c["AA"]["pixel_values"][i]) for i in (0, 1)]
            self.assertEqual(same, [i != view for i in (0, 1)])
        self.assertEqual(float(c["A_state_mask"]["state"][0, 0, 7]), 1.)
        self.assertEqual(int(c["A_black"]["pixel_values"].sum()), 0)

    def test_binding_sees_state_that_token_and_pixel_hashes_miss(self):
        from models import Inputs, interventions
        c = interventions(FakeInputs(), dict(id="p", kind="contrast", a="a", b="b", seeds=[1]))
        self.assertEqual(Inputs.hashes(c["AA"]), Inputs.hashes(c["BA"]))
        self.assertNotEqual(Inputs.binding(c["AA"]), Inputs.binding(c["BA"]))
        self.assertEqual(Inputs.binding(c["AA"]), Inputs.binding(c[NULL]))

    def test_perfect_image_follower_has_gain_one_when_tilted(self):
        a, b = wandering("a", 1), wandering("b", 2)
        fa, fb = next((fa, fb) for fa in range(20, 200) for fb in range(20, 200)
                      if np.linalg.norm(target_difference(a, fa, b, fb)) > .5)
        self.assertGreater(np.degrees(angle(a.orientation[fa], b.orientation[fb])), 5.)
        ta, tb = (e.truth(f, 15).tool[-1, :2] * 1000 for e, f in ((a, fa), (b, fb)))
        result = gains(ta, tb, ta, tb, target_difference(a, fa, b, fb))
        self.assertAlmostEqual(result["image"]["gain"], 1.)
        self.assertAlmostEqual(result["state"]["gain"], 0.)

    def test_within_episode_pairs(self):
        eps = {e.name: e for e in (wandering(f"v{i}", i) for i in range(4))}
        plan = plan_within(eps)
        self.assertGreater(len(plan["pairs"]), 0)
        self.assertEqual(plan, plan_within(eps))
        for p in plan["pairs"]:
            self.assertIn(p["kind"], GAIN_KINDS)
            self.assertEqual(p["a"]["episode_relative"], p["b"]["episode_relative"])
            self.assertGreaterEqual(p["b"]["frame_index"] - p["a"]["frame_index"], 30)
            self.assertGreaterEqual(p["target_norm_mm"], .5)
            self.assertLessEqual(p["distances"]["velocity_explained_mm"], .25)


class SharedGpu(unittest.TestCase):
    def test_other_processes_do_not_block_but_low_memory_does(self):
        gpu = f"0, {GPU_UUIDS['0']}, NVIDIA RTX A5000, %d, 24564\n"
        apps = f"{GPU_UUIDS['0']}, 1, /usr/libexec/gnome-remote-desktop-daemon, 900\n{GPU_UUIDS['0']}, 2, python, [N/A]\n"
        with patch("workstation.subprocess.check_output", return_value=apps):
            for free, ok in ((23800, True), (16384, True), (16000, False)):
                shared = lambda index, worker=False, min_free=16384: gpu_guard_shared(
                    index, worker, min_free, cli=lambda *a, **k: gpu % free)
                with patch("workstation.gpu_guard_shared", shared):
                    if ok:
                        self.assertEqual(gpu_guard(0), GPU_UUIDS["0"])
                    else:
                        self.assertRaisesRegex(RuntimeError, "required=16384", gpu_guard, 0)


class Persistence(unittest.TestCase):
    def test_dual_sharding_and_resume_checksum(self):
        entry = dict(label="native-004000", sha256="d" * 64)
        plan = plan_work([entry], [], "off", 476, "native")
        self.assertEqual({u["gpu"] for u in plan}, {0, 1})
        self.assertEqual([i for u in plan for i in u["rows"]], list(range(476)))
        units = plan_work([entry, dict(entry, label="native-008000")], [], "off", 476, "native")
        self.assertEqual({u["gpu"] for u in units if u["entry"] == entry}, {0})
        plan_hash = digest(plan)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            u = plan[0]
            count = len(keys(u))
            self.assertFalse(complete(out, plan_hash, u))
            with self.assertRaisesRegex(ValueError, "at least one"):
                publish(out, plan_hash, u, [], [], [], 1.)
            self.assertFalse(complete(out, plan_hash, u))
            publish(out, plan_hash, u, [np.zeros((30, 60))] * count, [np.zeros((30, 6))] * count,
                    [("t", "p", "all")] * count, 1.)
            self.assertTrue(complete(out, plan_hash, u))
            self.assertEqual(read_shard(out, plan_hash, u)[0].shape, (count, 30, 60))
            with self.assertRaisesRegex(RuntimeError, "identity"):
                complete(out, "wrong", u)
            (out / "shards" / u["id"] / "predictions.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                complete(out, plan_hash, u)

    def test_atomic_lock_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with lock(out):
                with self.assertRaises(BlockingIOError):
                    with lock(out):
                        self.fail("Lock admitted a second owner")
                file = out / "result.json"
                with self.assertRaisesRegex(ValueError, "interrupted"):
                    with atomic(file) as stream:
                        stream.write(b"partial")
                        raise ValueError("interrupted")
                self.assertFalse(file.exists())
                bind(file, {"pass": True})
                bind(file, {"pass": True})
                with self.assertRaises(RuntimeError):
                    bind(file, {"pass": False})
                archive = evidence(out, "test", "1", [file])
                with zipfile.ZipFile(archive) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(z.read("SHA256SUMS").decode(), f"{sha(file)}  result.json\n")
                    self.assertEqual(json.loads(z.read("result.json")), read(file))
                    self.assertEqual(hashlib.sha256(z.read("result.json")).hexdigest(), sha(file))
                self.assertTrue(archive.with_suffix(".zip.sha256").read_text().startswith(sha(archive)))

    def test_foreground_failure_stops_sibling(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            start = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                foreground([
                    ([sys.executable, "-u", "-c", "print('saved failure'); raise SystemExit(2)"],
                     dict(os.environ), out / "failed.log", "test fail"),
                    ([sys.executable, "-u", "-c", "import time; print('started'); time.sleep(25)"],
                     dict(os.environ), out / "peer.log", "test peer"),
                ])
            self.assertLess(time.monotonic() - start, 10)
            self.assertIn("saved failure", (out / "failed.log").read_text())

    def test_archived_reference_schema_and_binding(self):
        from historical import reference
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reference476.npz"
            a = np.zeros((476, 30, 60), dtype=np.float32)
            values = {}
            for label in ("muon48", "adamw36"):
                values.update({label + "_" + suffix: a for suffix in (
                    "prediction_norm", "prediction_physical", "target_physical", "action_mask")})
            np.savez_compressed(p, **values)
            data = dict(mean=a[0], std=np.ones_like(a[0]))
            with patch("historical.ARRAY_SHA", sha(p)):
                muon, adam = reference(p, data)
                self.assertEqual((muon.label, adam.label), ("muon48", "adamw36"))
                self.assertEqual(muon.provenance["keys"][-1], "muon48_prediction_norm")
                with p.open("ab") as stream:
                    stream.write(b"changed")
                with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                    next(reference(p, data))

    @patch("workstation.subprocess.check_output", return_value="")
    @patch("workstation.gpu_guard_shared", return_value=GPU_UUIDS["0"])
    def test_gpu_uuid_guard_mock(self, guarded, _):
        self.assertEqual(gpu_guard(0), GPU_UUIDS["0"])
        guarded.assert_called_once_with(0, worker=False, min_free=16384)
        with self.assertRaisesRegex(RuntimeError, "Unexpected physical"):
            gpu_guard(1)

    def test_exact_fp32_mock(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("Torch unavailable")
        from models import exact_masters
        wrapper = torch.nn.Linear(2, 2)
        state = {k: v.detach().clone() for k, v in wrapper.named_parameters()}
        exact_masters(wrapper, state)
        state["weight"][0, 0] += 1.
        with self.assertRaisesRegex(RuntimeError, "Inexact"):
            exact_masters(wrapper, state)


class SourceFixtures(unittest.TestCase):
    def test_frozen_val476(self):
        root = Path(__file__).resolve().parents[5]
        path = root / "context/reference/selection476.json"
        if not path.is_file():
            self.skipTest("Adjacent supplied context unavailable")
        rows = selection(path)
        self.assertEqual(len(rows), 476)
        self.assertEqual(len({(r["episode_relative"], r["frame_index"]) for r in rows}), 305)


if __name__ == "__main__":
    unittest.main()
