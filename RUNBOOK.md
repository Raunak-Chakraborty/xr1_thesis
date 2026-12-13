# Joint12k matched 20k continuation runbook

## Stage the reviewed child source

The laptop checkout is `/home/horus/robotics_thesis/xr1_claix/joint_fk_from12k_20261213/worktree`. The untouched parent CLAIX checkout is `/home/zk443626/robotics_thesis/worktrees/xr1_joint_observation_relative_muon_expanded_v2`. Preserve its source, preparation, `joint-012000.ckpt`, and the separate TCP run. All launch commands below are for later execution after review.

On the laptop, create a source-only transfer bundle in a fresh temporary directory.

```bash
cd /home/horus/robotics_thesis/xr1_claix/joint_fk_from12k_20261213/worktree
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
E=joint_observation_relative_fk_from12k_v1
PY=/home/horus/anaconda3/envs/forcevla_thesis_env/bin/python
SOURCE_SHA=$(sha256sum SOURCE.child.sha256 | awk '{print $1}')
STAGE=$(mktemp -d /tmp/xr1-joint-fk-stage.XXXXXXXX)
"$PY" -B "xr1/experiments/$E/stage_source.py" pack --source-sha256 "$SOURCE_SHA" --output "$STAGE/source"
tar -C "$STAGE/source" -czf "$STAGE/xr1_joint_fk_source.tar.gz" .
(cd "$STAGE" && sha256sum xr1_joint_fk_source.tar.gz > xr1_joint_fk_source.tar.gz.sha256)
printf '%s\n' "$STAGE" "$SOURCE_SHA"
```

Place the source bundle and its checksum via the reviewed file-transfer process at `/hpcwork/zk443626/robotics_thesis/transfer/joint_observation_relative_fk_from12k_v1`. Place these two existing context archives there as well.

- `XR1_M1013_FK_EVIDENCE_20261213_191731.zip` with SHA256 `99d8247e2c9c0a43a02e4524dbbff83a81166fd4b5d2b2bad0cae9b98fb951e7`
- `doosan_converter_29776c5_20261211.tar.gz` with SHA256 `809bb4c075936672c3fb199febd8acd74339b7c739d7e616dbb56bc048a3e4c5`

On the CLAIX login node, stage the source into the new path.

```bash
set -euo pipefail
E=joint_observation_relative_fk_from12k_v1
H=/hpcwork/zk443626/robotics_thesis
W="/home/zk443626/robotics_thesis/worktrees/xr1_$E"
K="$W/xr1/experiments/$E"
I="$H/transfer/$E"
P="$H/preparations/$E/shared-001"
L="$H/preparations/$E/slurm"
R="$H/runs/$E"
X="$H/exports/$E"
(cd "$I" && sha256sum -c xr1_joint_fk_source.tar.gz.sha256)
mkdir "$W"
tar -C "$W" -xzf "$I/xr1_joint_fk_source.tar.gz"
SOURCE_SHA=$(sha256sum "$W/SOURCE.child.sha256" | awk '{print $1}')
(cd "$W" && sha256sum -c SOURCE.child.sha256)
mkdir -p "$L" "$R" "$X"
```

Compare `SOURCE_SHA` to the laptop-reviewed digest before qualification. The transfer includes the unchanged parent manifest and the reviewed child manifest. Each variant starts at parent update 12,000 and targets 20,000 local updates, ending at parent-equivalent step 32,000. The original seed-42 parent sampler supplies draws 288,000 through 767,999 for 20,000 batch24 updates.

## Independent production CPU qualification

The proposed resource request is `c23ms` / `thes2452`, 16 CPUs, 192 GiB, and 04:00:00. The exact command for later execution is below. It checks the fixed train/val assets, uses the existing offline Python environment and addons, and loads the real released model and actual Joint12k masters for both variant steps. Use the shared `shared-001` preparation once for both variants.

```bash
CPU_ID=$(sbatch --parsable --account=thes2452 --partition=c23ms \
  --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=192G --time=04:00:00 \
  --output="$L/independent-%j.out" --error="$L/independent-%j.err" \
  "$K/qualify_joint_fk_cpu.sbatch" "$P" "$SOURCE_SHA" "$I")
CPU_ID=${CPU_ID%%;*}
printf '%s\n' "$CPU_ID" > "$L/independent.jobid"
sacct -X -j "$CPU_ID" -n -P -o JobIDRaw,State,ExitCode,Elapsed,Timelimit
```

After the allocation reaches `COMPLETED|0:0`, verify the common proof and both finalized receipts.

```bash
source "$K/claix_environment.sh"
"$XR1_PY" -B "$W/xr1/tools/prepare_joint_fk.py" validate-only \
  --preparation "$P" --source-sha256 "$SOURCE_SHA"
sha256sum "$P/common.json" "$P/joint-control-001/recipe.json" "$P/joint-fk-001/recipe.json"
```

Review `production_cpu.json`, `gradient_calibration.json`, `fk_scales.json`, `coverage.json`, `measured_fk_qualification.json`, `segment.json`, `parent_verification.json`, `environment.json`, both effective configs, and the independent Slurm logs. The CPU gate requires exact scalar/RNG parity with the real full model on one real two-camera sample extracted and independently re-packed from the verified batch24, all 75 selected gradients on each variant, both fresh optimizer updates, and checkpoint schema checks. Batch24/repeat4 output-gradient perturbations use actual packed labels, but do not invoke the full model. Full-weight batch24 CPU execution is not claimed. The first actual H100 update must pass the unchanged production batch24 and gradient guards. The CPU gate also verifies the 480,000-draw loader, pinned hashes, previous 288,000-draw prefix and ten block audits. The independent CPU process probes CPU-only reference RMSNorm and rotary operators on CPU BF16 before building the full model. Its backend evidence is mandatory and does not qualify CUDA Liger or assert CPU/GPU parity. The actual H100 processes retain the original Liger implementation. The reference probes must pass alongside the full-weight forward, backward and optimizer steps. The Slurm log streams stage names. On a Python failure, `qualification_failure.json` records the stage, required capability, exception and traceback. For an allocation-level termination, use the last printed stage and Slurm accounting. Preserve failed preparation under a unique inspection path before retrying the canonical `shared-001` destination.

## Review and submit both H100 jobs

Set these three variables to the exact hashes approved in the preceding review. The command checks those hashes against the contents and checks the actual parent/base bytes, child source, independent Slurm accounting, both receipts, walltimes, and fresh paths. Previewing prints the two exact `sbatch` commands.

```bash
: "${APPROVED_COMMON_SHA:?set from CPU evidence review}"
: "${APPROVED_CONTROL_RECIPE_SHA:?set from control recipe review}"
: "${APPROVED_FK_RECIPE_SHA:?set from FK recipe review}"
DISPATCH=("$XR1_PY" -B "$W/xr1/tools/dispatch_joint_fk.py" submit
  --preparation "$P" --source-sha256 "$SOURCE_SHA"
  --common-sha256 "$APPROVED_COMMON_SHA"
  --control-sha256 "$APPROVED_CONTROL_RECIPE_SHA" --fk-sha256 "$APPROVED_FK_RECIPE_SHA")
"${DISPATCH[@]}" --check-only
```

After approval, the single submission command is:

```bash
"${DISPATCH[@]}"
```

The control and FK wrappers each request one H100 on `c23g` under `thes2452`, with 12 CPUs, 96G host memory and `--signal=B:USR1@1200`. Each receives its own receipt, fresh run root and child source digest. The two jobs schedule independently.

| Wrapper | Allocation | Training cutoff from allocation start | Save and export reserve |
| --- | --- | --- | --- |
| `train_joint_control.sbatch` | 11:30:00 (41,400 s) | 11:10:00 (40,200 s) | 1,200 s |
| `train_joint_fk.sbatch` | 13:00:00 (46,800 s) | 12:40:00 (45,600 s) | 1,200 s |

The dispatch lock and per-variant intent journals live under `$L`. The dispatcher reuses a saved job ID. If the first submission succeeds and the second is definitively rejected by Slurm, rerun the same reviewed command after resolving the rejection. An ambiguous response is reconciled by the exact job name in `squeue` and `sacct`. An ambiguity with no visible job leaves the intent pending for manual Slurm accounting investigation.

## Monitor, checkpoint, and export

```bash
"$XR1_PY" -B "$W/xr1/tools/dispatch_joint_fk.py" monitor --preparation "$P"
```

| Artifact | Path under the corresponding experiment root |
| --- | --- |
| Independent CPU log and job ID | `$L/independent-<job-id>.{out,err}`, `$L/independent.jobid` |
| GPU job IDs and intent journals | `$L/joint-control-001.{jobid,json}`, `$L/joint-fk-001.{jobid,json}` |
| GPU stdout and stderr | `$L/joint-control-001-<job-id>.{out,err}`, `$L/joint-fk-001-<job-id>.{out,err}` |
| Live metrics and initialization | `$R/<run-id>/progress.jsonl`, `$R/<run-id>/initialization.json` |
| First64 and later gradient evidence | `$R/<run-id>/telemetry-000001.json`, `telemetry-000016.json`, `telemetry-000064.json`, `telemetry-001000.json`, and every 2k |
| Checkpoint and its record | `$R/<run-id>/checkpoints/local-<step>.ckpt`, `local-<step>.ckpt.sha256`, `local-<step>.json` |
| Final receipt | `$R/<run-id>/final_receipt.json` and its SHA256 sidecar |
| Automatic evidence ZIP | `$X/<run-id>-training-evidence.zip` and `$X/<run-id>-training-evidence.zip.sha256` |

The shell canonicalizes both aliases of the run parent and signals `<canonical run parent>/<run-id>.STOP_REQUESTED`. The run-local marker acknowledges the stop. To manually request the same graceful stop after a run has started, use the canonical sibling marker. The following example targets the FK run.

```bash
RUN_PARENT=$(realpath -e "$R")
test -s "$RUN_PARENT/joint-fk-001/run_binding.json"
(set -o noclobber; : > "$RUN_PARENT/joint-fk-001.STOP_REQUESTED")
```

Checkpoints are saved at every 2,000 additional updates and at a graceful stop after any completed update. The evidence ZIP includes the checkpoint records and excludes multi-gigabyte training state files. Verify and stage selected checkpoint bytes with their provenance. The following stages all twenty numbered checkpoints from complete runs, ten per variant at +2k through +20k in 2k increments.

```bash
(cd "$X" && sha256sum -c joint-control-001-training-evidence.zip.sha256 joint-fk-001-training-evidence.zip.sha256)
"$XR1_PY" -B "$W/xr1/tools/export_joint_fk_eval.py" --preparation "$P" \
  --source-sha256 "$SOURCE_SHA" --output "$X/val476-transfer-001" --all-numbered
```

For a graceful early stop, pass the completed `run-id:local-step` values from its final receipt. One valid checkpoint is enough to stage and evaluate. The two-run paired report is produced where corresponding update counts exist.

## Workstation VAL476 evaluation

Use the existing workstation offline processor, released base and dual-GPU evaluator environment. Stage the reviewed child source bundle under `/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/joint_observation_relative_fk_from12k_v1/source`. Copy the staged `val476-transfer-001` directory and the original saved `XR1_JOINT_6464115_VAL476_20261213_190845.zip` and `context/baseline` directory to the paths below.

The evaluator preflight verifies the existing frozen `reference476.npz` and validation JSON inventory, and the historical code, processor and observation identities. The checkpoint transfer and evidence ZIP use explicit paths in the new experiment.

```bash
E=joint_observation_relative_fk_from12k_v1
VROOT="/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/$E"
VW="$VROOT/source"
TRANSFER="$VROOT/val476-transfer-001"
HIST="$VROOT/historical/XR1_JOINT_6464115_VAL476_20261213_190845.zip"
BASELINE="$VROOT/historical/baseline"
NEW="$VROOT/results/val476-matched-001"
EVAL_PY=/home/ktt_rc/miniforge3/envs/xr1_inference_py311/bin/python
mkdir -p "$VROOT/results"
(cd "$VW" && sha256sum -c SOURCE.child.sha256)
"$EVAL_PY" -B "$VW/xr1/tools/evaluate_joint_fk.py" run "$TRANSFER" val476 "$NEW" \
  --gpus 0 1 --historical-joint-results "$HIST" --baseline "$BASELINE"
(cd "$(dirname "$NEW")" && sha256sum -c "$(basename "$NEW")-evaluation-evidence.zip.sha256")
```

Run from a foreground terminal. Both physical RTX A5000 GPUs report observation preparation, candidate loads and prediction counts in the same terminal. Each worker caches the frozen inputs once and retains a model after its six-window cold A, cold B, persistent A/B/A parity check. It logs the exact output digests and keeps its output in `$NEW/attempts/<attempt>/gpu-<index>/worker.log`. Startup checks require 16,384 MiB free per active device by default, verified UUID binding and one visible CUDA device per worker. Existing graphical and compute processes, including Sunshine and GNOME, can continue. Successful workers report elapsed time, startup and final free VRAM, and peak allocated and reserved VRAM. A full evaluation writes 9,520 predictions.

Ctrl+C stops the workers started by the foreground supervisor. Rerun the same command with the same output path to verify and reuse completed checkpoints, including audits finished before interruption. Partial files and logs stay under their original attempt directory. The supervisor issues a new attempt for pending checkpoints and uses one GPU if a single checkpoint remains. Verified results are stored under `$NEW/checkpoints/<candidate-id>`.

After inference, the same command automatically runs the paired measured-Cartesian analysis and publishes `$NEW-evaluation-evidence.zip` and its separate SHA256 file. The ZIP includes all verified predictions, worker logs and parity, observation identities, candidate and recipe receipts, and the paired report. Outputs in `$NEW/final` come from the successful analysis. Failed analysis attempts remain under `$NEW/finalize-*`. When every checkpoint is already audited, the following command verifies results and completes analysis or ZIP export on CPU.

```bash
CUDA_VISIBLE_DEVICES='' "$EVAL_PY" -B "$VW/xr1/tools/evaluate_joint_fk.py" finalize \
  "$TRANSFER" val476 "$NEW" --historical-joint-results "$HIST" --baseline "$BASELINE"
(cd "$(dirname "$NEW")" && sha256sum -c "$(basename "$NEW")-evaluation-evidence.zip.sha256")
```

The same campaign inputs are required for restart or finalization. For a campaign with available reviewed expanded TCP predictions, pass `--expanded-tcp-windows /absolute/saved-results.npz --expanded-tcp-sha256 <approved-sha>` on every invocation. The NPZ must contain saved physical actions and masks, the matching observation digest, and the ordered sample and seed arrays.

The CPU report uses saved Joint12k, Muon48 and the other historical joint candidates. Equal exposures use the archive's existing prediction files.

| Local checkpoint | Parent-equivalent exposure | Saved comparison |
| --- | --- | --- |
| +4k | 16k | Joint16k |
| +8k | 20k | Joint20k |
| +12k | 24k | Joint24k |
| +16k | 28k | Joint28k |
| +20k | 32k | Joint32k |

Joint predictions use absolute joint FK against recorded endpoint TCP. Historical TCP predictions use their existing cumulative physical decoding from the measured observation anchor. Paired episode bootstrap uses common contiguous validity and includes original suites, quiet, the near-hole release-TCP proxy and gripper metrics.

## Laptop test commands

```bash
cd /home/horus/robotics_thesis/xr1_claix/joint_fk_from12k_20261213/worktree
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
PY=/home/horus/anaconda3/envs/forcevla_thesis_env/bin/python
for suite in numpy torch framework; do
  "$PY" -B xr1/tests/run_joint_relative_cpu_tests.py --suite "$suite"
  "$PY" -B xr1/tests/run_joint_fk_cpu_tests.py --suite "$suite"
done
/usr/bin/python3 -B xr1/tests/run_joint_relative_cpu_tests.py --suite numpy
"$PY" -B xr1/tests/verify_joint_fk_handoff.py ../context
"$PY" -B xr1/tests/run_doosan_io_cpu_tests.py --allow-framework-stubs
```

The local test inventory records unavailable dependencies and the exact missing legacy snapshot file. Independent CPU qualification and all subsequent runtime operations remain pending.

### Population-horizon recovery

The child data configuration must retain the parent 48,284-step population (1,158,816 indexed positions). Only the Trainer and BoundedSampler run 20,000 updates (480,000 draws). The early CPU suites test this distinction; production packing and the final receipts require both lengths. The full-model CPU gate remains mandatory.

## CPU resource recovery (job 6529288)

The full-weight CPU packed batch24 forward was OOM-killed at 201322312 KiB MaxRSS under the 192G allocation. All preceding dependency, parent checkpoint, full measured FK population, sampler, framework and real batch24 packing gates passed. The revised independent CPU scope keeps those checks, writes `production_batch24_pack.json` before model allocation, then uses a single complete moving real sample for full-weight scalar/RNG parity, both objective forward/backward/optimizer/checkpoint-schema probes, and exact selected-master restore. The CPU smoke checkpoints are temporary and never exported as training candidates. Actual batch24 labels with repeat4 remain in the output-gradient calibration perturbations. The numeric warm-start calibration uses the one real model sample, not a full-model batch24; the recipe is frozen after CPU calibration and the actual H100 full batch24 gradient ratio is guarded before the first update. This is a reduced CPU integration gate, not evidence that the full production batch has run or that CUDA kernels are qualified. Training, inference, 20k schedules and two independent 11h30 / 13h00 H100 limits remain unchanged.

Use the reviewed `retry_cpu_6529288.sh` only after local NumPy/Torch regression tests and source verification. It preserves the OOM job, submits a new CPU-only allocation and automatically exports success or failure evidence.
