"""Contract, submission recovery, signal-path and measured-reference fixtures."""
import json
import sys
import subprocess
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from pathlib import Path

from mibot.utils import joint_fk_contract as c
from mibot.utils.joint_fk_export import evidence_zip
from test_joint_expanded_numpy import action_contract
from tools.dispatch_joint_fk import cpu_completed, queue_forecast, require_fresh, submit_one
from tools import export_joint_fk_eval

p = c.parent
SHA = "a" * 64


def json_file(path, payload):
    path.write_text(json.dumps(payload))


class PopulationContractTests(unittest.TestCase):
    def test_variant_config_preserves_full_dataset_and_limits_only_trainer(self):
        from tools.prepare_joint_fk import config_for_variant
        cfg = {"model": {"params": {"model": {}}}, "data": {"params": {"max_steps": 48284}},
               "trainer": {"max_steps": 48284}}
        with patch.object(p, "validate_model_data", side_effect=lambda x: (x["model"]["params"], {})):
            for run_id, (_, _, cutoff) in c.VARIANTS.items():
                out = config_for_variant(cfg, {}, cutoff)
                self.assertEqual(out["data"]["params"]["max_steps"], 48284)
                self.assertEqual(out["trainer"]["max_steps"], 20000)
                self.assertEqual(out["trainer"]["stop_after_seconds"], cutoff)
            self.assertEqual(cfg["trainer"]["max_steps"], 48284)
            cfg["data"]["params"]["max_steps"] = 20000
            with self.assertRaisesRegex(RuntimeError, "population horizon"):
                config_for_variant(cfg, {}, 40200)
        self.assertEqual(c.PARENT_DATA_STEPS * c.BATCH, c.POPULATION)
        self.assertEqual(c.END - c.START, c.STEPS * c.BATCH)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        action = action_contract()
        self.action = p.action_contract(
            source_sha=c.PARENT_SOURCE, audit_sha=action["audit_sha256"], stats_sha=action["statistics_sha256"],
            schedule_sha=c.CANDIDATE_SHA, policy_sha=action["validity_review_sha256"],
            converter_sha=action["converter_sha256"], normalization=action["normalization_sha256"], review_sha=SHA)
        self.segment = dict(start=c.START, end=c.END, draw_count=c.END-c.START, candidate_sha256=c.CANDIDATE_SHA,
                            permutation=c.PERMUTATION, previous_prefix=dict(c.PREVIOUS_SEGMENT), loader_batches=c.STEPS,
                            per_2k=[{}] * len(c.CHECKPOINT_STEPS), first_batch=[[i, i, 0, i, 0, 0] for i in range(c.BATCH)])
        for name in c.COMMON_FILES:
            (self.root / name).write_bytes(b"synthetic fixture")
        self.segment.update(c.SEGMENT, file_sha256=p.sha(self.root / "segment_draws.npy"))
        patcher = patch.object(c, "SEGMENT", {k: self.segment[k] for k in c.SEGMENT})
        patcher.start()
        self.addCleanup(patcher.stop)
        json_file(self.root / "cpu_operator_backend.json", dict(
            cpu_operator_backend="reference_torch_cpu", gpu_liger_qualified=False,
            rmsnorm_rope_forward_backward="PASS", scope="full_weight_cpu_reference_not_cuda_parity"))
        json_file(self.root / "production_batch24_pack.json", dict(
            packed_batch=c.BATCH, original_payload_exact=True, probe_repack_exact=True,
            positions_sha256=c.SEGMENT["positions_sha256"], probe_slot=0, probe_identity=[0, 0, 0, 0]))
        json_file(self.root / "production_cpu.json", dict(
            status="PASS", full_released_weights=True, batch=c.CPU_PROBE_BATCH, packed_batch=c.BATCH,
            scope=c.CPU_GATE_SCOPE, gpu_full_batch24_qualified=False, gpu_full_batch24_first_update_required=True,
            probe_slot=0, probe_identity=[0, 0, 0, 0], selected_gradients_each_variant=75,
            exact_zero_scalar_parity=True, positions_sha256=c.SEGMENT["positions_sha256"],
            dataset_population_steps=c.PARENT_DATA_STEPS, dataset_population_draws=c.POPULATION,
            bounded_loader_batches=c.STEPS, original_payload_exact=True,
            runs=dict.fromkeys(c.VARIANTS), checkpoint_schema_probes=dict.fromkeys(c.VARIANTS)))
        self.rows = {x: dict(weighted_mse_grad=2., fk_grad=4.) for x in
                     ("warm_start", "small_residual", "large_residual", "quiet")}
        json_file(self.root / "gradient_calibration.json", dict(cases=self.rows, maximum=.05, train_only=True,
                  warm_start_batch=c.CPU_PROBE_BATCH, perturbation_batch=c.BATCH, training_repeat=c.REPEAT,
                  warm_start_sample_identity=[0, 0, 0, 0]))
        json_file(self.root / "measured_fk_qualification.json", dict(
            schema="xr1_measured_fk_qualification_v1", status="PASS", tolerances=c.TOLERANCES,
            calibration_sha256=p.sha(self.root / "calibration.json"),
            by_split={k: dict(samples=n, passed=True) for k, n in (("train", 8160), ("val", 1088))}))
        counts = {"train": 255, "val": 34}
        json_file(self.root / "coverage.json", dict(
            status="PASS", episode_counts=counts, episode_coverage={k: list(range(v)) for k, v in counts.items()},
            full_measured_pose={k: dict(passed=True) for k in counts}, tolerances=c.TOLERANCES,
            calibration_sha256=p.sha(self.root / "calibration.json")))
        self.common = dict(schema="xr1-joint-fk-common-v1", status="PASS", experiment=c.EXPERIMENT,
                           source_sha256=SHA, parent_source_sha256=c.PARENT_SOURCE, parent_checkpoint_sha256=c.PARENT_SHA,
                           base_sha256=p.BASE_SHA, slurm_job_id=42, action_contract=self.action,
                           variant_config_sha256={k: p.sha(self.root / f"effective_config-{k}.json") for k in c.VARIANTS})
        for name in c.VARIANTS:
            (self.root / name).mkdir()
        self.refresh()

    def test_cpu_scope_rejects_fake_batch24_or_missing_gpu_gate(self):
        gate = self.root / "production_cpu.json"
        original = p.read(gate)
        for changes in (dict(batch=24), dict(gpu_full_batch24_qualified=True),
                        dict(gpu_full_batch24_first_update_required=False), dict(probe_identity=[9, 9, 9, 9])):
            json_file(gate, original | changes)
            self.refresh()
            with self.assertRaises(RuntimeError):
                self.validate()
        json_file(gate, original)
        self.refresh()
        self.validate()

    def refresh(self):
        json_file(self.root / "segment.json", self.segment)
        self.common["files"] = {name: p.sha(self.root / name) for name in c.COMMON_FILES}
        path = self.root / "common.json"
        json_file(path, self.common)
        path.with_suffix(".json.sha256").write_text(f"{p.sha(path)}  common.json\n")
        for run_id in c.VARIANTS:
            directory = self.root / run_id
            recipe = directory / "recipe.json"
            json_file(recipe, c.recipe(p.sha(path), self.common, run_id, .05))
            self.receipt(run_id, p.sha(path), p.sha(recipe))

    def receipt(self, run_id, common_sha, recipe_sha):
        path = self.root / run_id / "cpu_receipt.json"
        json_file(path, dict(schema="xr1-joint-fk-cpu-receipt-v1", status="FINALIZED", run_id=run_id,
                             common_sha256=common_sha, recipe_sha256=recipe_sha, source_sha256=SHA, slurm_job_id=42))
        path.with_suffix(".json.sha256").write_text(f"{p.sha(path)}  {path.name}\n")

    def validate(self, run_id="joint-control-001", expected=None):
        return c.validate_receipt(self.root / run_id / "cpu_receipt.json", expected or run_id, SHA, check_source=False)

    def test_variant_receipts_and_wrong_variant(self):
        control, _ = self.validate()
        fk, _ = self.validate("joint-fk-001")
        self.assertEqual(control["objective"]["fk_maximum"], 0)
        self.assertEqual(fk["objective"]["fk_maximum"], .05)
        for recipe, walltime, allocation, cutoff in ((control, "11:30:00", 41400, 40200),
                                                    (fk, "13:00:00", 46800, 45600)):
            self.assertEqual((recipe["walltime"], recipe["allocation_seconds"], recipe["cutoff_seconds"],
                              recipe["reserve_seconds"]), (walltime, allocation, cutoff, 1200))
            self.assertEqual(recipe["resources"], dict(account="thes2452", partition="c23g", nodes=1, ntasks=1,
                                                       gres="gpu:1", cpus_per_task=12, mem="96G"))
            self.assertEqual(recipe["accelerator"], "H100")
            self.assertEqual(recipe["settings"]["steps"], 20000)
        with self.assertRaisesRegex(RuntimeError, "variant"):
            self.validate("joint-fk-001", "joint-control-001")

    def test_wrong_parent_rejected_even_with_rehashed_receipt(self):
        self.common["parent_checkpoint_sha256"] = SHA
        self.refresh()
        with self.assertRaisesRegex(RuntimeError, "qualification"):
            self.validate()

    def test_wrong_sampler_segment_rejected_even_with_rehashed_receipt(self):
        original = dict(self.segment)
        for key, wrong in (("start", 288024), ("end", 576000), ("draw_count", 288000),
                           ("previous_prefix", {}), ("draw_array_sha256", SHA)):
            with self.subTest(key=key):
                self.segment = dict(original, **{key: wrong})
                self.refresh()
                with self.assertRaisesRegex(RuntimeError, "sampler"):
                    self.validate()

    def test_wrong_objective_or_walltime_rejected_with_updated_hash(self):
        run_id = "joint-control-001"
        path = self.root / run_id / "recipe.json"
        for key in ("objective", "walltime", "cutoff_seconds", "allocation_seconds"):
            with self.subTest(key=key):
                self.refresh()
                recipe = p.read(path)
                recipe[key] = {"objective": c.variant("joint-fk-001", .05)["objective"],
                               "walltime": "13:00:00", "cutoff_seconds": 45600, "allocation_seconds": 46800}[key]
                json_file(path, recipe)
                self.receipt(run_id, p.sha(self.root / "common.json"), p.sha(path))
                with self.assertRaisesRegex(RuntimeError, "wrong|Wrong"):
                    self.validate()

    def test_calibration_fixed_rule_rejects_bad_denominator(self):
        self.assertEqual(c.coefficient(self.rows), .05)
        self.rows["quiet"]["weighted_mse_grad"] = 0
        with self.assertRaisesRegex(RuntimeError, "Uninformative"):
            c.coefficient(self.rows)


class DispatchTests(unittest.TestCase):
    def test_walltime_wrappers_cutoffs_and_monitor_minutes(self):
        c.validate_specs()
        shell = (c.KIT / "train_common.sh").read_text()
        expected = [("joint-control-001", "control", "11:30:00", 40200, "2026-12-14T12:30:00"),
                    ("joint-fk-001", "fk", "13:00:00", 45600, "2026-12-14T14:00:00")]
        for run, short, wall, cutoff, end in expected:
            wrapper = (c.KIT / f"train_joint_{short}.sbatch").read_text()
            self.assertIn(f"#SBATCH --time={wall}", wrapper)
            self.assertIn("#SBATCH --signal=B:USR1@1200", wrapper)
            self.assertIn(f"{run}:{wall}) export XR1_JOINT_CUTOFF={cutoff}", shell)
            rows = queue_forecast(["PENDING|2026-12-14T01:00:00|N/A|0:00"], run)
            self.assertEqual(rows[0]["expected_end"], end)

    def test_recover_after_second_rejection_without_resubmitting_first(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            calls = []
            jobs = {}

            def cli(*args):
                if args[0] != "sbatch":
                    token = args[args.index("--name") + 1]
                    return f"{jobs[token]}|{token}" if token in jobs else ""
                token = args[1]
                calls.append(token)
                if token == "fk" and calls.count("fk") == 1:
                    raise subprocess.CalledProcessError(1, args, stderr="Batch job submission failed: Invalid partition name")
                jobs[token] = str(100 + len(calls))
                return jobs[token]

            a = (root / "control.jobid", "control", ["sbatch", "control"], root / "control", cli)
            b = (root / "fk.jobid", "fk", ["sbatch", "fk"], root / "fk", cli)
            self.assertEqual(submit_one(*a), "101")
            with self.assertRaisesRegex(RuntimeError, "submission failed"):
                submit_one(*b)
            self.assertEqual(submit_one(*a), "101")
            self.assertEqual(submit_one(*b), "103")
            self.assertEqual(calls, ["control", "fk", "fk"])

    def test_uncertain_sbatch_requires_record_or_reconciles(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            hit = []
            calls = []

            def cli(*args):
                if args[0] == "sbatch":
                    calls.append(args)
                    raise subprocess.CalledProcessError(1, args, stderr="timeout")
                return "321|match" if hit else ""

            proof = (root / "match.jobid", "match", ["sbatch", "match"], root / "run", cli)
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                submit_one(*proof)
            with self.assertRaisesRegex(RuntimeError, "Unresolved"):
                submit_one(*proof)
            hit.append(True)
            self.assertEqual(submit_one(*proof), "321")
            self.assertEqual(len(calls), 1)

    def test_stale_stop_marker_and_canonical_aliases(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            physical = root / "physical"
            physical.mkdir()
            alias = root / "alias"
            alias.symlink_to(physical, target_is_directory=True)
            run = alias / "new"
            self.assertEqual(c.stop_marker(run), physical / "new.STOP_REQUESTED")
            require_fresh(run)
            c.stop_marker(run).touch()
            with self.assertRaisesRegex(RuntimeError, "stale"):
                require_fresh(run)
            with self.assertRaises(subprocess.CalledProcessError):
                subprocess.run(["bash", "-ec", 'source "$1"; arm_stop_marker "$2" "$3" new', "_",
                                str(c.KIT / "joint_fk_stop.sh"), str(run), str(physical)], check=True)

    def test_early_and_waiting_usr1_write_one_marker(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            physical = root / "physical"
            physical.mkdir()
            alias = root / "alias"
            alias.symlink_to(physical, target_is_directory=True)
            script = '''
source "$1"
arm_stop_marker "$2" "$3" new
kill -USR1 "$$"
[[ -f "$XR1_JOINT_SIGNAL_PATH" ]]
marker_inode="$(stat -c %i "$XR1_JOINT_SIGNAL_PATH")"
(sleep .2; kill -USR1 "$$"; sleep .2; kill -USR1 "$$") &
sleep .6 &
wait_for_training "$!"
[[ "$marker_inode" == "$(stat -c %i "$XR1_JOINT_SIGNAL_PATH")" ]]
'''
            subprocess.run(["bash", "-euc", script, "_", str(c.KIT / "joint_fk_stop.sh"),
                            str(alias / "new"), str(physical)], check=True, timeout=5)

    def test_cpu_accounting_requires_exact_top_level_success(self):
        cpu_completed(42, lambda *args: "42|COMPLETED|0:0\n42.batch|COMPLETED|0:0")
        for row in ("42|TIMEOUT|0:0", "42|COMPLETED|1:0", "42.batch|COMPLETED|0:0"):
            with self.assertRaisesRegex(RuntimeError, "not COMPLETED"):
                cpu_completed(42, lambda *args: row)

    def test_export_cli_selects_all_twenty_numbered_checkpoints(self):
        with patch.object(sys, "argv", ["export_joint_fk_eval.py", "--output", "/tmp/fixture",
                                        "--source-sha256", SHA, "--all-numbered"]), \
                patch.object(export_joint_fk_eval, "stage") as stage:
            export_joint_fk_eval.main()
        selected = stage.call_args.args[-1]
        self.assertEqual(selected, {run: list(range(2000, 20001, 2000)) for run in c.VARIANTS})
        self.assertEqual(476 * sum(map(len, selected.values())), 9520)

    def test_single_zip_manifest(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            artifact = root / "one.json"
            artifact.write_text("{}")
            out = root / "evidence.zip"
            evidence_zip(out, {"run/one.json": artifact})
            self.assertEqual(p.verify_sidecar(out), out)
            with zipfile.ZipFile(out) as zip_file:
                self.assertEqual(set(zip_file.namelist()), {"run/one.json", "SHA256SUMS"})
            with self.assertRaisesRegex(RuntimeError, "claimed"):
                evidence_zip(out, {"run/one.json": artifact})
            out.with_suffix(".zip.sha256").unlink()
            inode = out.stat().st_ino
            evidence_zip(out, {"run/one.json": artifact}, recover=True)
            self.assertEqual(p.verify_sidecar(out), out)
            self.assertEqual(out.stat().st_ino, inode)
            artifact.write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "inventory"):
                evidence_zip(out, {"run/one.json": artifact}, recover=True)
