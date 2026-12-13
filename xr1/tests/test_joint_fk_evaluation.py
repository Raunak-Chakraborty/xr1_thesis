"""CPU fixtures for the continuation evaluator's GPU policy, parity and restart handling."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from mibot.utils import joint_fk_contract as c
from mibot.utils import joint_fk_gpu as gpu
from tools import evaluate_joint_fk as ev
from tools.evaluate_joint_fk_saved import HISTORICAL_CHECKPOINTS

p = c.parent
UUID = "GPU-12345678-1234-1234-1234-123456789abc"
SHA = "a" * 64


class GpuPolicyTests(unittest.TestCase):
    def test_graphical_and_compute_processes_are_informational(self):
        processes = "Type G /usr/bin/gnome-shell\nType C /usr/bin/sunshine\nType C /home/user/python"
        info = subprocess.CompletedProcess(["nvidia-smi"], 0, stdout=processes, stderr="")
        terminal = io.StringIO()
        with patch.object(gpu.subprocess, "check_output", return_value=f"0, {UUID}, NVIDIA RTX A5000, 17000, 24564"), \
                patch.object(gpu.subprocess, "run", return_value=info) as query, contextlib.redirect_stdout(terminal):
            self.assertEqual(gpu.shared_gpu(0, log_processes=True)["uuid"], UUID)
            query.assert_called_once_with(["nvidia-smi", "-i", UUID], capture_output=True, text=True, check=False)
        for process in ("gnome-shell", "sunshine", "python"):
            self.assertIn(process, terminal.getvalue())

    def test_low_startup_memory_and_runtime_threshold(self):
        with patch.object(gpu.subprocess, "check_output", return_value=f"0, {UUID}, NVIDIA RTX A5000, 900, 24564"):
            with self.assertRaisesRegex(RuntimeError, "16384 MiB"):
                gpu.shared_gpu(0)
            self.assertEqual(gpu.shared_gpu(0, expected_uuid=UUID, min_free=0)["free_mib"], 900)
            with self.assertRaisesRegex(RuntimeError, "UUID mismatch"):
                gpu.shared_gpu(0, expected_uuid="different", min_free=0)

    def test_worker_checks_actual_logical_device_uuid(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1,
                               get_device_properties=lambda index: SimpleNamespace(uuid=UUID)))
        plan = dict(gpu=0, gpu_uuid=UUID, startup_free_mib=16384)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": UUID}), \
                patch.object(gpu, "shared_gpu", return_value={"uuid": UUID}) as guard:
            gpu.verify_worker_gpu(fake, plan)
            guard.assert_called_once_with(0, expected_uuid=UUID, min_free=16384, log_processes=True)
            fake.cuda.get_device_properties = lambda _: SimpleNamespace(uuid="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
            with self.assertRaisesRegex(RuntimeError, "logical device 0 UUID"):
                gpu.verify_worker_gpu(fake, plan)


class ForegroundTests(unittest.TestCase):
    def test_two_real_cpu_children_tee_to_terminal_and_logs(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()) as terminal:
            root = Path(work)
            jobs = []
            for name in ("gpu-0", "gpu-1"):
                log = root / name
                log.mkdir()
                cmd = [sys.executable, "-u", "-c", "import sys; print('input 32'); print('candidate 2k', file=sys.stderr)"]
                jobs.append((cmd, os.environ.copy(), log))
            with (root / "lock").open("x") as lock:
                ev.supervise_workers(jobs, lock.fileno())
            for _, _, log in jobs:
                self.assertIn(f"[{log.name}] input 32", terminal.getvalue())
                self.assertIn(f"[{log.name}] candidate 2k", terminal.getvalue())
                self.assertEqual((log / "worker.log").read_text(), "input 32\ncandidate 2k\n")

    def test_keyboard_interrupt_signals_only_launched_workers(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            jobs = [(["fixture"], {}, root / f"gpu-{i}") for i in range(2)]
            for _, _, log in jobs:
                log.mkdir()
            workers = [Mock(stdout=io.StringIO()), Mock(stdout=io.StringIO())]
            for proc in workers:
                proc.poll.return_value = None
                proc.wait.return_value = -15
            with patch.object(ev.subprocess, "Popen", side_effect=workers) as launch, \
                    patch.object(ev.time, "sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                ev.supervise_workers(jobs, 19)
            for call, proc in zip(launch.call_args_list, workers, strict=True):
                self.assertTrue(call.kwargs["start_new_session"])
                self.assertEqual(call.kwargs["pass_fds"], (19,))
                proc.terminate.assert_called_once()
                proc.kill.assert_not_called()


class EvaluationFixtures(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.out = self.root / "eval"
        self.out.mkdir()
        (self.out / "checkpoints").mkdir()
        (self.out / "attempts").mkdir()
        self.entries = [dict(label=f"{run_id}-local-020000", run_id=run_id, step=20000, sha256=letter*64)
                        for run_id, letter in zip(c.VARIANTS, ("b", "c"), strict=True)]
        self.windows = [dict(sample_index=3, seed=7)]
        self.identity = [dict(window=self.windows[0], inputs={"token": SHA, "pixel": SHA}, noise_sha256=SHA)]
        self.campaign = dict(source_sha256=SHA, calibration_sha256=SHA, qualification_sha256=SHA,
                             recipes=dict.fromkeys(c.VARIANTS, SHA), observation_identity=p.digest(self.identity))

    def audited(self, entry, attempt="attempt-one"):
        root = self.out / "attempts" / attempt / "gpu-0"
        root.mkdir(parents=True)
        par = ev.parity_candidates(self.entries)
        plan = dict(attempt=attempt, gpu=0, gpu_uuid=UUID, parity=par, entries=[entry],
                    campaign_sha256=p.digest(self.campaign))
        p.exclusive_json(root / "plan.json", plan)
        ev.publish_sidecar(root / "plan.json")
        p.exclusive_json(root / "parity.json", dict(gpu=0, gpu_uuid=UUID, exact=True, checkpoint_a=par[0]["sha256"],
                         checkpoint_b=par[1]["sha256"], windows=ev.PARITY_WINDOWS, verification=ev.PARITY_PROOF,
                         selected_masters_verified=True, output_sha256={"A": [SHA]*6, "B": [SHA]*6},
                         observation_identity=self.campaign["observation_identity"],
                         campaign_sha256=p.digest(self.campaign)))
        ev.publish_sidecar(root / "parity.json")
        dest = root / entry["label"]
        dest.mkdir()
        window = dest / "window_001.npz"
        window.write_bytes(b"synthetic prediction")
        metrics = dest / "metrics.json"
        p.exclusive_json(metrics, dict(model=entry["label"], windows=[
            dict(window=self.windows[0], input_sha256=self.identity[0]["inputs"], noise_sha256=SHA)], summary={}))
        audit = dict(schema="xr1-joint-expanded-val476-result-v2", stage="val476", representation=p.REPRESENTATION,
                     windows=1, sealed_test_opened=False, historical_token_pixel_parity=True,
                     observation_identity=self.campaign["observation_identity"], metrics_sha256=p.sha(metrics),
                     prediction_sha256={window.name: p.sha(window)}, new_checkpoint_sha256=entry["sha256"],
                     continuation=ev.result_binding(entry, self.campaign), attempt=attempt, gpu=0, gpu_uuid=UUID,
                     parity_sha256=p.sha(root / "parity.json"), peak_allocated=1, peak_reserved=2)
        p.exclusive_json(dest / "audit.json", audit)
        ev.publish_sidecar(dest / "audit.json")
        return dest

    def test_persistent_outputs_are_compared_bitwise_using_cross_variant_pair(self):
        first, second = self.entries
        entries = [first, dict(first, label="same variant"), second]
        plan = dict(parity=ev.parity_candidates(entries), gpu=0, gpu_uuid=UUID, campaign_sha256=SHA)
        self.assertEqual(plan["parity"], [first, second])
        state = SimpleNamespace(model=None, restores=[])

        def restore(entry):
            if state.model is None:
                state.model = SimpleNamespace()
            state.model.code = entry["sha256"].encode()[0]
            state.restores.append(entry["label"])
            return state.model

        def reset():
            state.model = None

        def predict_at(model, index):
            return np.array([model.code, index, 0.], dtype=np.float32)

        ev.verify_switching(restore, SimpleNamespace(reset=reset), predict_at, plan, self.out, SHA)
        self.assertEqual(state.restores, [first["label"], second["label"], first["label"], second["label"], first["label"]])
        self.assertEqual(p.read(p.verify_sidecar(self.out / "parity.json"))["windows"], [0, 95, 190, 285, 380, 475])

        def corrupt_predict(model, index):
            value = predict_at(model, index)
            if len(state.restores) >= 3:
                value[-1] = -0.0
            return value

        state.restores.clear()
        reset()
        with self.assertRaisesRegex(RuntimeError, "prediction bytes differ"):
            ev.verify_switching(restore, SimpleNamespace(reset=reset), corrupt_predict, plan, self.out, SHA)

    def test_resume_promotes_complete_and_preserves_partial_attempt(self):
        a, b = self.entries
        first = self.audited(a)
        partial = self.out / "attempts/attempt-one/gpu-1" / b["label"]
        partial.mkdir(parents=True)
        window = partial / "window_001.npz"
        window.write_text("partial")
        complete = ev.collect_results(self.out, self.entries, self.campaign, self.windows)
        self.assertEqual(set(complete), {a["label"]})
        self.assertFalse(first.exists())
        self.assertEqual(window.read_text(), "partial")
        installed = self.out / "checkpoints" / a["label"]
        before = (installed / "audit.json").stat().st_ino
        self.audited(b, "attempt-two")
        self.assertEqual(len(ev.collect_results(self.out, self.entries, self.campaign, self.windows)), 2)
        self.assertEqual(before, (installed / "audit.json").stat().st_ino)
        self.assertEqual(window.read_text(), "partial")
        (installed / "window_001.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "window checksum"):
            ev.collect_results(self.out, self.entries, self.campaign, self.windows)

    def test_reuse_rejects_metrics_and_campaign_mismatch(self):
        a = self.entries[0]
        dest = self.audited(a)
        for changed in ("calibration_sha256", "qualification_sha256", "source_sha256", "candidates_sha256"):
            with self.subTest(changed=changed), self.assertRaisesRegex(RuntimeError, "identity differs"):
                ev.verify_result(dest, a, dict(self.campaign, **{changed: "d"*64}), self.windows)
        (dest / "metrics.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "metrics hash"):
            ev.collect_results(self.out, self.entries, self.campaign, self.windows)

    def test_cpu_finalization_retries_report_and_zip_without_gpu_workers(self):
        self.audited(self.entries[0])
        self.audited(self.entries[1], "attempt-two")
        transfer = self.root / "transfer"
        transfer.mkdir()
        manifest = {"checkpoints": self.entries}
        p.exclusive_json(transfer / "candidates.json", manifest)
        ev.publish_sidecar(transfer / "candidates.json")
        args = SimpleNamespace(output=self.out, command="finalize", historical_joint_results=None, baseline=None,
                               expanded_tcp_windows=None, expanded_tcp_sha256=None)
        reference = SimpleNamespace(selection=lambda _: {"windows": self.windows}, VAL=None)
        p.exclusive_json(self.out / "campaign.json", self.campaign)
        interpreter = Mock(side_effect=[RuntimeError("analysis interrupted"), None])

        def report(*argv):
            output = argv[5]
            paths = [output, output.with_name(output.stem + "-windows.jsonl")]
            paths[1].write_text("paired windows")
            interpreter()
            paths[0].write_text("paired summary")
            for path in paths:
                ev.publish_sidecar(path)

        with patch.object(ev, "RESULTS", self.root), patch.object(ev, "prepared_transfer",
                return_value=(None, None, None, self.entries)), patch.object(ev, "campaign_for",
                return_value=self.campaign), patch.object(ev, "compare", side_effect=report), \
                patch.object(ev, "run_pending") as inference, patch.object(ev, "export_evaluation",
                side_effect=[RuntimeError("ZIP interrupted"), None]) as export:
            with self.assertRaisesRegex(RuntimeError, "analysis interrupted"):
                ev.run_campaign(args, transfer, reference)
            self.assertEqual(len(list(self.out.glob("finalize-*/failure.json"))), 1)
            with self.assertRaisesRegex(RuntimeError, "ZIP interrupted"):
                ev.run_campaign(args, transfer, reference)
            ev.run_campaign(args, transfer, reference)
            inference.assert_not_called()
            self.assertEqual((interpreter.call_count, export.call_count), (2, 2))
            self.assertEqual(p.read(self.out / "final/evaluation_receipt.json")["predictions"], 2)

    def test_required_historical_equal_exposure_identities(self):
        for step, expected in ((4000, 16000), (8000, 20000), (12000, 24000), (16000, 28000), (20000, 32000)):
            label = f"joint-{c.cursor(step)['parent_equivalent_step']:06d}"
            self.assertEqual(label, f"joint-{expected:06d}")
            self.assertEqual(len(HISTORICAL_CHECKPOINTS[label]), 64)
        self.assertEqual(HISTORICAL_CHECKPOINTS["joint-012000"], c.PARENT_SHA)
