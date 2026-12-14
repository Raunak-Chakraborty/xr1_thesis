"""Fixed protocol for the two Muon48 TCP warm starts."""
import math
from pathlib import Path
from statistics import median

from mibot.utils import tcp_expanded_contract as parent

EXPERIMENT = "tcp_muon48_targeted_continuation_v1"
KIT = parent.SOURCE_ROOT / "xr1/experiments" / EXPERIMENT
PREPARATIONS = parent.HPC / "preparations" / EXPERIMENT
RUNS = parent.HPC / "runs" / EXPERIMENT
PARENT_STEP = 48_000
PARENT_CHECKPOINT = parent.HIST / "trials/motion_muon_l1/checkpoints/motion-048000.ckpt"
POLICY = "last1_original"
STEPS, BATCH, REPEAT, SAVE = 16_000, 24, 4, 2_000
POPULATION, DRAWS = parent.STEPS * BATCH, STEPS * BATCH
HORIZONS = (1, 3, 5, 8, 12, 30)
MUON_LR, ADAMW_LR, WARMUP, FLOOR, CLIP = 2e-5, 5e-6, 250, .25, 1.0
STEP_SEED, RAMP = 2026121401, 1000
OBSERVE = (1, 16, 32, 64)
FINALIZE = 65
CAP = .5
GATE = "xr1-tcp-muon48-cpu-v1"
SCHEMA = "xr1-tcp-muon48-continuation-v1"
META = "xr1_tcp_muon48_continuation"
SEED_SOURCE = "923d590f8441e5c9c1ae3165c12a00bccc8e3be26dd9767b9adb331eb01bac1f"
SELECTION_SHA = "90d90e94c370990a874dd51becf6cd1c9c8e9fb31efa608b4f1612bb6595ac96"
SEMANTICS = dict(action="consecutive_base_xyz_m_spatial_rotvec_rad_absolute_binary_gripper_v1",
                 active_channels=list(range(7)), action_shape=[30, 60], state="original_force_free_19_of_60",
                 state_shape=[1, 60], camera_order=["external_camera_2", "tcp_camera"],
                 camera_resize=dict(factor=32, max_pixels=160000), inference_flow_steps=5, inference_prefix=0,
                 precision="bf16-mixed", async_train=False, attention="sdpa")
VARIANTS = {
    "muon48-tcp-generalist-001": dict(walltime="09:30:00", cutoff=33000, target=.10, band=[.08, .12],
                                      guard=.30, horizons=[.10, .20, .20, .25, .15, .10],
                                      endpoint_xyz=.70, mixture=[.75, 0., .15, .10]),
    "muon48-tcp-alignment-001": dict(walltime="10:30:00", cutoff=36600, target=.20, band=[.15, .25],
                                     guard=.40, horizons=[.10, .25, .25, .30, .05, .05],
                                     endpoint_xyz=.75, mixture=[.60, .20, .10, .10]),
}


def require_ratio(value):
    parent.require(math.isfinite(value) and value > 1e-12, "Invalid auxiliary or MSE gradient norm/ratio")
    return value


def choose_lambda(ratios, spec, initial=None):
    ratios = [require_ratio(float(r)) for r in ratios]
    typical, highest = median(ratios), max(ratios)
    ceiling = min(CAP, spec["guard"] / highest)
    proposed = spec["target"] / typical
    if initial is not None:
        ceiling = min(ceiling, 2 * initial)
        parent.require(.5 * initial <= ceiling, "One-time lambda adjustment cannot satisfy hard guard")
        proposed = max(proposed, .5 * initial)
    chosen = min(proposed, ceiling)
    projected = chosen * typical
    lo, hi = spec["band"]
    return dict(value=chosen, median=typical, max=highest, projected=projected,
                projected_max=chosen * highest, target_band_met=lo <= projected <= hi,
                capped=chosen < proposed)


def frequency_coefficient(ratios):
    ratios = [float(r) for r in ratios]
    parent.require(bool(ratios) and all(math.isfinite(r) and r >= 0 for r in ratios),
                   "Nonfinite or negative frequency gradient ratio")
    typical = median(ratios)
    return 1. if typical <= 2. else max(.5, 2. / typical)


class Calibration:
    def __init__(self, initial, spec):
        self.initial, self.spec = require_ratio(float(initial)), spec
        parent.require(self.initial <= CAP, "Initial lambda exceeds cap")
        self.trace = {}
        self.final = None

    def observe(self, step, ratio):
        ratio = require_ratio(float(ratio))
        if step in OBSERVE:
            parent.require(self.final is None and step not in self.trace, "Repeated calibration observation")
            self.trace[step] = ratio
        if step == FINALIZE:
            parent.require(tuple(self.trace) == OBSERVE and self.final is None, "Calibration must finalize once at step 65")
            self.final = choose_lambda(self.trace.values(), self.spec, self.initial)
        parent.require(step < FINALIZE or self.final is not None, "Final calibration is missing")
        value = self.initial if self.final is None else self.final["value"]
        weight = value * min(1., step / RAMP)
        parent.require(weight * ratio <= self.spec["guard"], f"Step {step} geometry gradient exceeded hard guard")
        return weight

    def receipt(self):
        return dict(initial=self.initial, trace=[[k, v] for k, v in self.trace.items()], final=self.final)


def verify_calibration(row, step, recipe, *, cpu_probe=False):
    initial = recipe["calibration"]["value"]
    parent.require(row["initial"] == initial, "Initial lambda mismatch")
    expected = [s for s in OBSERVE if s <= step]
    parent.require([s for s, _ in row["trace"]] == expected, "Calibration trace step mismatch")
    ratios = [require_ratio(ratio) for _, ratio in row["trace"]]
    spec = VARIANTS[recipe["run_id"]]
    parent.require(all(initial * s / RAMP * ratio <= spec["guard"] for s, ratio in row["trace"]),
                   "Calibration trace exceeded hard guard")
    final = choose_lambda(ratios, spec, initial) if step >= FINALIZE else None
    parent.require(row["final"] == final and (not cpu_probe or step == 1), "Final lambda or CPU probe cursor mismatch")


def recipe_identity(run_id):
    return dict(schema=SCHEMA, experiment=EXPERIMENT, run_id=run_id, objective=VARIANTS[run_id],
                parent_job=5888912, parent_commit=parent.PARENT, parent_step=PARENT_STEP,
                parent_sha256=parent.MUON48_SHA, base_sha256=parent.BASE_SHA, language_sha256=parent.LANGUAGE_SHA,
                normalizations=parent.NORM, parent_schedule_sha256=parent.SCHEDULE_SHA, policy=POLICY,
                train_inventory_sha256=parent.FROZEN_TRAIN_SHA, semantics=SEMANTICS, steps=STEPS, batch=BATCH,
                repeat=REPEAT, world=1, accumulation=1, workers=4, save=SAVE, population=POPULATION,
                optimizer=dict(muon=MUON_LR, adamw=ADAMW_LR, warmup=WARMUP, floor=FLOOR, clip=CLIP),
                model_rng=dict(first=STEP_SEED, stride=997, rank=0), ramp=RAMP,
                tuning_steps=list(OBSERVE), finalize_step=FINALIZE)


def validate_recipe(recipe):
    expected = recipe_identity(recipe["run_id"])
    parent.require(all(recipe.get(k) == v for k, v in expected.items()), "Wrong recipe identity or TCP semantics")
    ratios = recipe["frequency_ratios"]
    if recipe["frequency_status"] == "audited_original_fft":
        expected_freq = frequency_coefficient(ratios)
    else:
        parent.require(recipe["frequency_status"] == "unavailable_nonfinite_original_fft"
                       and any(ratio is None for ratio in ratios), "Unexplained frequency calibration fallback")
        expected_freq = 1.
    parent.require(recipe["calibration"] == choose_lambda(recipe["calibration_ratios"], expected["objective"])
                   and recipe["frequency"] == expected_freq, "Recipe calibration differs from train-only ratios")


def source_inventory(root=None):
    root = Path(root or parent.SOURCE_ROOT)
    # The seed inventory is the explicit allowlist for the historical portion.
    files = set(parent.manifest(root / "SOURCE.seed.sha256"))
    files.add("SOURCE.seed.sha256")
    for path in (root / "xr1").rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and (
                "tcp_continuation" in path.name or EXPERIMENT in path.parts):
            files.add(path.relative_to(root).as_posix())
    executable = {path.relative_to(root).as_posix() for path in (root / "xr1").rglob("*")
                  if path.is_file() and "__pycache__" not in path.parts
                  and path.suffix in {".py", ".so", ".sh", ".sbatch"}}
    parent.require(executable <= files, f"Untracked executable source: {sorted(executable - files)}")
    return {name: parent.sha(root / name) for name in sorted(files)}


def verify_source(root=None):
    root = Path(root or parent.SOURCE_ROOT).resolve()
    files = source_inventory(root)
    parent.require(files == parent.manifest(root / "SOURCE.child.sha256"), "Child source inventory mismatch")
    parent.verify_files(root, files)
    return parent.digest(files)
