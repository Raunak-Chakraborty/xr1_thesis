"""Immutable matched continuation identities and independent qualification."""
import math
import re
from pathlib import Path

from mibot.utils import joint_expanded_contract as parent

EXPERIMENT = "joint_observation_relative_fk_from12k_v1"
ROOT = parent.SOURCE_ROOT
KIT = ROOT / "xr1/experiments" / EXPERIMENT
STAGED = parent.HOME / "worktrees" / ("xr1_" + EXPERIMENT)
PREPARATION = parent.HPC / "preparations" / EXPERIMENT / "shared-001"
RUNS = parent.HPC / "runs" / EXPERIMENT
EXPORTS = parent.HPC / "exports" / EXPERIMENT
PARENT_SOURCE = "5dd0917d8d824a3f61f9d0bb89a34c6719fa0e9129d4d042985add6d5668f723"
PARENT_COMMIT = "472aea25c413a8bc64223565616c85a7eb04c7f7"
PARENT_RECEIPT = parent.PREPARATIONS / "joint-v2-002/cpu_receipt.json"
PARENT_CKPT = parent.TRAIN_RUNS / "joint-v2-002/checkpoints/joint-012000.ckpt"
PARENT_SHA = "94b41a9aa53c8a5a6b4575157c357a06ad563cd9464df48fa84bc44cd30aa045"
CANDIDATE_SHA = "4f34a6d6ea020af745ea37d29d96a80bacc704e513631f46687831c32f0ce96f"
ROUTES_SHA = "0755af4b1bdc2e2a393499a48183638357c60e57d96a7c5bbc435dd8401f1045"
REPLACEMENTS_SHA = "3f9ca32a6aba2b10a815538a474af9f860a57e4aef04dd11530bb0bbf8434f1a"
PARENT_STEP = 12000
STEPS = 20000
BATCH, REPEAT, SAVE_EVERY, WARMUP, RAMP = 24, 4, 2000, 250, 1000
START, END, POPULATION = 288000, 768000, 1158816
# Full dataset indexing and local optimization are distinct contracts.
PARENT_DATA_STEPS = parent.STEPS
if PARENT_DATA_STEPS * BATCH != POPULATION or END - START != STEPS * BATCH:
    raise RuntimeError("Parent population or continuation length drift")
# CPU activation memory is not comparable to the H100 fused-attention path.
# Only the CPU qualification model probe is bounded to one real sample.
CPU_PROBE_BATCH = 1
CPU_GATE_SCOPE = "real_batch24_pack_full_weight_single_sample_cpu_and_batch24_output_gradient_checks"
CHECKPOINT_STEPS = tuple(range(SAVE_EVERY, STEPS + 1, SAVE_EVERY))
RESERVE = 1200
GPU_RESOURCES = dict(account="thes2452", partition="c23g", nodes=1, ntasks=1,
                     gres="gpu:1", cpus_per_task=12, mem="96G")
MUON_LR, ADAMW_LR = 2.5e-5, 7.5e-6
PERMUTATION = dict(
    positions_sha256="9c21252ccbd403917bb01afdc6713c726a81970e24660da66016052959f2875f",
    global_indices_sha256="e18c28bbce3579aed118e0c24fc445910bcda2e7562d669eaa1900129c75d499",
)
PREVIOUS_SEGMENT = dict(
    draw_count=288000,
    positions_sha256="14c4d66b6815d46048963edafbe4a680292062f5d161827480cf8a1717313bf8",
    anchors_sha256="95ff88c0fecbe3710d8209db2025845e6453b90a2222e15d8c5f3e94242cd3df",
    draw_array_sha256="a969d189ea3295de55a4acb99acc6f4d86ea6b844f7b166e270890e32e2185f2",
    file_sha256="d7d4b5795690c549eabcb491adede8f912edcb14c303da7718b742317a71ca5b",
)
SEGMENT = dict(
    positions_sha256="bc2ff052c0a3a9eb35915f716845dd5b091be4bf7e2a362e1f549f50965de259",
    anchors_sha256="8f9ac26ef7c654e12ba57fea86f398c8610a36e8ca7df8ba13a8f6a98851006f",
    draw_array_sha256="da4c971bf8cd56c1bdad2816c2e69ecd52e2d06c143943d721678d9051103abb",
    file_sha256="83852dc293df68c6265af7e5d37581bc982319ccf64b51e4d27f5d7045d4173c",
)

HORIZONS = (3, 5, 8)
TOLERANCES = dict(position_m=1e-6, orientation_rad=math.radians(0.0002))
SETTINGS = dict(batch=BATCH, repeat=REPEAT, model_seed=2026121301, sampler_seed=42, steps=STEPS,
                parent_step=PARENT_STEP, final_parent_equivalent_step=PARENT_STEP + STEPS,
                warmup=WARMUP, cosine_floor=.25, clip_norm=1., save_every=SAVE_EVERY, inference_steps=5,
                horizon=30, async_train=False, muon_lr=MUON_LR, adamw_lr=ADAMW_LR,
                initialization="validated_parent_selected_weights_only", resume_qualified=False,
                optimizer_state_inherited=False)
VARIANTS = {
    "joint-control-001": ("matched_no_fk", "11:30:00", 40200),
    "joint-fk-001": ("balanced_cartesian_fk", "13:00:00", 45600),
}
COMMON_FILES = {
    "effective_config.json", "policy_inventories.json", "optimizer_contract.json", "segment.json",
    "segment_draws.npy", "fk_scales.json", "gradient_calibration.json", "production_cpu.json",
    "coverage.json", "measured_fk_qualification.json", "calibration.json", "parent_verification.json",
    "environment.json", "cache_validation.json", "cpu_operator_backend.json", "mean.npy", "std.npy", "q01.npy", "q99.npy",
    "parent_recipe.json", "qualification.json", "production_batch24_pack.json", "effective_config-joint-control-001.json",
    "effective_config-joint-fk-001.json",
}


def duration_seconds(value):
    parent.require(re.fullmatch(r"[0-9]{2}:[0-5][0-9]:[0-5][0-9]", value), "Invalid allocation duration")
    hours, minutes, seconds = map(int, value.split(":"))
    return hours * 3600 + minutes * 60 + seconds


def variant(run_id, maximum):
    name, walltime, cutoff = VARIANTS[run_id]
    enabled = name == "balanced_cartesian_fk"
    parent.require(type(maximum) in (float, int) and math.isfinite(maximum) and
                   (0 < maximum <= .1 if enabled else maximum == 0), "Invalid variant FK coefficient")
    allocation = duration_seconds(walltime)
    parent.require(allocation == cutoff + RESERVE, "Wrong allocation reserve")
    return dict(run_id=run_id, variant=name, walltime=walltime, allocation_seconds=allocation,
                cutoff_seconds=cutoff, reserve_seconds=RESERVE, accelerator="H100", resources=GPU_RESOURCES,
                checkpoint_namespace=f"{EXPERIMENT}/{run_id}", objective=dict(
                    endpoint_weight=.1, fk_enabled=enabled, fk_maximum=maximum, ramp_updates=RAMP if enabled else 0,
                    horizons=list(HORIZONS), fk_penalty="balanced_robust_squared_position_and_chordal"
                    if enabled else None))


def validate_specs():
    expected = dict(schema="xr1-joint-fk-variant-specs-v1", experiment=EXPERIMENT, settings=SETTINGS,
                    variants={key: variant(key, .1 if key == "joint-fk-001" else 0) for key in VARIANTS})
    objective = expected["variants"]["joint-fk-001"]["objective"]
    objective["fk_maximum"] = "independent_cpu_calibration"
    parent.require(parent.read(KIT / "variant_specs.json") == expected, "Versioned variant specifications drift")


def source_inventory(root):
    root = Path(root).resolve(strict=True)
    names = set(parent.source_paths(root))
    names.update({"REVIEW.md", "RUNBOOK.md"})
    names.update(str(p.relative_to(root)) for p in (root / KIT.relative_to(ROOT)).rglob("*")
                 if p.is_file() and p.suffix in {".json", ".sh", ".py", ".sbatch", ".md"})
    return sorted(names)


def verify_source(root, checksum):
    root = Path(root).resolve(strict=True)
    parent.require(parent.sha(root / "SOURCE.sha256") == PARENT_SOURCE, "Pinned parent manifest bytes changed")
    path = root / "SOURCE.child.sha256"
    parent.require(parent.sha(path) == parent.require_sha(checksum), "Unreviewed child manifest")
    files = parent.manifest(path)
    parent.require(set(files) == set(source_inventory(root)), "Child source inventory drift")
    parent.verify_files(root, files)
    return files


def cursor(step):
    parent.require(type(step) is int and 0 <= step <= STEPS, "Invalid local update cursor")
    return dict(local_step=step, parent_equivalent_step=PARENT_STEP + step,
                local_draw_offset=BATCH * step, parent_draw_offset=START + BATCH * step,
                start=START, end=END, resume_step=0)


def stop_marker(run):
    run = Path(run)
    return run.parent.resolve(strict=True) / f"{run.name}.STOP_REQUESTED"


def recipe(common_sha, common, run_id, maximum):
    return dict(schema="xr1-joint-fk-recipe-v1", experiment=EXPERIMENT, common_sha256=common_sha,
                source_sha256=common["source_sha256"], base_sha256=parent.BASE_SHA,
                parent_checkpoint_sha256=PARENT_SHA, parent_source_sha256=PARENT_SOURCE,
                settings=SETTINGS, action_contract=common["action_contract"], files=common["files"],
                effective_config_sha256=common["variant_config_sha256"][run_id],
                **variant(run_id, maximum if run_id == "joint-fk-001" else 0))


def coefficient(rows):
    parent.require(set(rows) == {"warm_start", "small_residual", "large_residual", "quiet"},
                   "Incomplete train-only calibration cases")
    ratios = []
    for row in rows.values():
        flow, fk = row["weighted_mse_grad"], row["fk_grad"]
        parent.require(math.isfinite(flow) and flow > 1e-12 and math.isfinite(fk) and fk > 0,
                       "Uninformative calibration output gradients")
        ratios.append(fk / flow)
    return min(.1, .1 / max(ratios))


def validate_common(common_path, approved_source, *, check_source=True):
    path = parent.verify_sidecar(Path(common_path)).resolve(strict=True)
    common = parent.read(path)
    parent.require(path.name == "common.json" and common["schema"] == "xr1-joint-fk-common-v1"
                   and common["status"] == "PASS" and common["experiment"] == EXPERIMENT
                   and common["source_sha256"] == approved_source and common["parent_source_sha256"] == PARENT_SOURCE
                   and common["parent_checkpoint_sha256"] == PARENT_SHA and common["base_sha256"] == parent.BASE_SHA
                   and type(common["slurm_job_id"]) is int and common["slurm_job_id"] > 0,
                   "Missing independent common qualification")
    if check_source:
        verify_source(ROOT, approved_source)
        validate_specs()
    parent.require(COMMON_FILES <= common["files"].keys(), "Incomplete qualification inventory")
    parent.verify_files(path.parent, common["files"])
    parent.require(common["variant_config_sha256"] == {
        run_id: common["files"][f"effective_config-{run_id}.json"] for run_id in VARIANTS},
        "Wrong variant effective configuration hashes")
    action = parent.validate_action(common["action_contract"])
    parent.require(action["source_manifest_sha256"] == PARENT_SOURCE and action["schedule_sha256"] == CANDIDATE_SHA,
                   "Wrong inherited action contract")
    calibration = parent.read(path.parent / "gradient_calibration.json")
    maximum = coefficient(calibration["cases"])
    parent.require(calibration["maximum"] == maximum and calibration["train_only"] is True
                   and calibration["warm_start_batch"] == CPU_PROBE_BATCH
                   and calibration["perturbation_batch"] == BATCH
                   and calibration["training_repeat"] == REPEAT,
                   "Calibration coefficient or scope drift")
    backend = parent.read(path.parent / "cpu_operator_backend.json")
    parent.require(backend == dict(cpu_operator_backend="reference_torch_cpu", gpu_liger_qualified=False,
                                  rmsnorm_rope_forward_backward="PASS",
                                  scope="full_weight_cpu_reference_not_cuda_parity"),
                   "Missing explicit CPU reference operator qualification boundary")
    gate = parent.read(path.parent / "production_cpu.json")
    pack = parent.read(path.parent / "production_batch24_pack.json")
    parent.require(gate["status"] == "PASS" and gate["full_released_weights"] is True
                   and gate["scope"] == CPU_GATE_SCOPE and gate["batch"] == CPU_PROBE_BATCH
                   and gate["packed_batch"] == BATCH and gate["gpu_full_batch24_qualified"] is False
                   and gate["gpu_full_batch24_first_update_required"] is True
                   and gate["probe_identity"] == calibration["warm_start_sample_identity"]
                   and gate["probe_identity"] == pack["probe_identity"]
                   and 0 <= gate["probe_slot"] < BATCH and gate["probe_slot"] == pack["probe_slot"]
                   and pack["packed_batch"] == BATCH and pack["original_payload_exact"] is True
                   and pack["probe_repack_exact"] is True and pack["positions_sha256"] == SEGMENT["positions_sha256"]
                   and gate["selected_gradients_each_variant"] == 75 and gate["exact_zero_scalar_parity"] is True
                   and gate["positions_sha256"] == SEGMENT["positions_sha256"]
                   and gate["dataset_population_steps"] == PARENT_DATA_STEPS
                   and gate["dataset_population_draws"] == POPULATION
                   and gate["bounded_loader_batches"] == STEPS
                   and gate["original_payload_exact"] is True
                   and set(gate["runs"]) == set(gate["checkpoint_schema_probes"]) == set(VARIANTS),
                   "Missing bounded full-weight CPU probe, real batch24 packing or bounded-loader verification")
    segment = parent.read(path.parent / "segment.json")
    parent.require(all(segment[key] == expected for key, expected in SEGMENT.items())
                   and segment["previous_prefix"] == PREVIOUS_SEGMENT
                   and len(segment["per_2k"]) == len(CHECKPOINT_STEPS)
                   and segment["loader_batches"] == STEPS
                   and segment["permutation"] == PERMUTATION and segment["candidate_sha256"] == CANDIDATE_SHA
                   and (segment["start"], segment["end"], segment["draw_count"]) == (START, END, END - START)
                   and segment["file_sha256"] == common["files"]["segment_draws.npy"]
                   and segment["first_batch"][gate["probe_slot"]][:4] == gate["probe_identity"],
                   "Wrong parent sampler segment or CPU probe sample identity")
    measured = parent.read(path.parent / "measured_fk_qualification.json")
    coverage = parent.read(path.parent / "coverage.json")
    parent.require(measured["schema"] == "xr1_measured_fk_qualification_v1"
                   and measured["status"] == coverage["status"] == "PASS"
                   and measured["tolerances"] == coverage["tolerances"] == TOLERANCES
                   and measured["calibration_sha256"] == coverage["calibration_sha256"] == common["files"]["calibration.json"]
                   and coverage["episode_counts"] == {"train": 255, "val": 34}
                   and all(measured["by_split"][name]["samples"] == n and measured["by_split"][name]["passed"] is True
                           and coverage["full_measured_pose"][name]["passed"] is True
                           and len(coverage["episode_coverage"][name]) == coverage["episode_counts"][name]
                           for name, n in (("train", 8160), ("val", 1088))), "Measured population gate failed")
    return common, maximum


def validate_receipt(path, run_id, approved_source, *, check_source=True, validated_common=None):
    path = parent.verify_sidecar(Path(path)).resolve(strict=True)
    parent.require(path.name == "cpu_receipt.json" and path.parent.name == run_id, "Wrong variant receipt path")
    common_path = path.parent.parent / "common.json"
    if validated_common is None:
        validated_common = validate_common(common_path, approved_source, check_source=check_source)
    common, maximum = validated_common
    common_sha = parent.sha(common_path)
    expected = recipe(common_sha, common, run_id, maximum)
    recipe_path = path.parent / "recipe.json"
    parent.require(parent.read(recipe_path) == expected, "Wrong variant, objective, time or source recipe")
    receipt = parent.read(path)
    parent.require(receipt == dict(schema="xr1-joint-fk-cpu-receipt-v1", status="FINALIZED",
                                   run_id=run_id, common_sha256=common_sha, recipe_sha256=parent.sha(recipe_path),
                                   source_sha256=approved_source, slurm_job_id=common["slurm_job_id"]),
                   "Wrong variant receipt or recipe hash")
    return expected, receipt
