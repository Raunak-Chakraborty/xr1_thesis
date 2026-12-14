# Muon48 targeted TCP continuations

The two run IDs are `muon48-tcp-generalist-001` and `muon48-tcp-alignment-001`. Use the source stage from this worktree and a new preparation directory. Both HPC jobs start at local step 0 from Job 5888912’s verified FP32 Last1 masters at parent step 48,000. The jobs consume the same frozen 384,000 draws and use separate run directories. Local step 16,000 corresponds to parent-equivalent step 64,000.

## Laptop fixtures and source stage

Run from the implementation worktree with the existing interpreter.

```bash
PY=/home/horus/anaconda3/envs/forcevla_thesis_env/bin/python
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH="$PWD/xr1"
"$PY" -B xr1/tests/verify_tcp_continuation_evidence.py --context ../context --seed ../seed
"$PY" -B xr1/tests/test_tcp_continuation.py
git diff --check
sha256sum -c SOURCE.child.sha256
```

The immutable seed’s framework and NumPy test commands and the I/O fixture recovery are recorded in [test_inventory.json](implementation_evidence/test_inventory.json). The laptop environment lacks the production Qwen framework, CLAIX train assets, and the workstation validation assets. Use the independent CLAIX CPU job for the full model.

When authorized, commit the reviewed files to the isolated branch and push to the agreed repository. This worktree currently has no Git remote configured. Use the reviewed destination and branch when authorized. The runtime package is a clean source stage, so the historical Git checks in the byte-verified parent function still refer to the real CLAIX parent checkout.

```bash
git status --short
# After review and authorization, stage the intended files.
git add SOURCE.child.sha256 REVIEW.md RUNBOOK.md implementation_evidence xr1
git diff --cached --check
git commit -m "Implement both Muon48 TCP targeted continuations"
git push
PACK=$(mktemp -d /tmp/xr1-tcp-muon48-pack.XXXXXX)
"$PY" -B xr1/tools/stage_tcp_continuation.py pack "$PACK/source" --archive "$PACK/source.tar.gz"
"$PY" -B "$PACK/source/xr1/tools/stage_tcp_continuation.py" verify "$PACK/source"
(cd "$PACK" && sha256sum -c source.tar.gz.sha256)
```

Transfer `source.tar.gz` and its sidecar to CLAIX and the workstation through the approved path. Check the sidecar before extracting into a new directory. The clean stage includes the child source inventory, seed inventory and review. For a reviewed source change, regenerate `SOURCE.child.sha256` with `stage_tcp_continuation.py inventory` after moving the prior manifest into a separate review directory. Any source change requires a new CPU qualification.

## CLAIX independent CPU job

Use the CLAIX account that owns the existing pinned historical inputs. From the directory holding the source archive and sidecar, set the following values once.

```bash
E=tcp_muon48_targeted_continuation_v1
BASE=/home/zk443626/robotics_thesis
HPC=/hpcwork/zk443626/robotics_thesis
WT="$BASE/worktrees/${E}_source_02"
P="$HPC/preparations/$E/qualification-02"
sha256sum -c source.tar.gz.sha256
mkdir "$WT"
tar -xzf source.tar.gz -C "$WT"
K="$WT/xr1/experiments/$E"
source "$K/claix_environment.sh" "$WT"
export CUDA_VISIBLE_DEVICES=
"$XR1_PY" -B xr1/tools/stage_tcp_continuation.py verify "$WT"
mkdir -p "$(dirname "$P")/slurm" "$HPC/runs/$E"
sbatch --parsable --output="$(dirname "$P")/slurm/cpu-%j.out" \
  --error="$(dirname "$P")/slurm/cpu-%j.err" "$K/prepare_cpu.sbatch" "$WT" "$P"
```

The job requests `c23ms`, `thes2452`, 16 CPUs, 192 GiB, and four hours. It runs the legacy framework tests and child regressions before opening the training population. It audits the exact historical checkpoint and source, reconstructs the historical config with the qualified builder, verifies train JSON, old mask/cache/sampler data and the released base, repacks a real batch of 24, and compares an extracted B1 sample to an independently packed copy. Full released-weight forwards use B1 only. The numeric B24/repeat4 fixture uses synthetic velocities over the real batch’s action targets and masks. One B1 backward, fresh optimizer update and reloaded CPU probe checkpoint are required for each arm. The CPU reference operators and results establish CPU qualification. The first production B24 remains a GPU check.

Use actual Slurm accounting when reviewing qualification. The CPU job ID is in `common.json`.

```bash
CPU_ID=$("$XR1_PY" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["job_id"])' "$P/common.json")
sacct -X -j "$CPU_ID" -n -P -o JobIDRaw,State,ExitCode
(cd "$P" && sha256sum -c common.json.sha256)
for run in muon48-tcp-generalist-001 muon48-tcp-alignment-001; do
  (cd "$P/$run" && sha256sum -c cpu_receipt.json.sha256)
done
```

Review `geometry_eligibility.json`, `coverage.json`, `train_audit.json`, `batch24_cpu.json`, `calibration_cpu.json`, both recipes and `cpu_gate.json`. Check actual group and episode coverage, scales, quiet thresholds, calibration cap and projected ratios. A failure leaves logs and `failure.json`. A new attempt uses a new preparation directory and preserves the original. The dispatcher independently requires `COMPLETED|0:0` and both finalized receipts. CPU environment setup uses the existing offline HF environment script.

## Review and dispatch both H100 jobs

The dispatcher reviews both recipes and writes a per-token submission journal before calling `sbatch`. It submits two independent jobs with no Slurm dependency. Obtain the source digest from the stage verifier’s `CHILD_SOURCE_SHA256` output and the other three hashes with `sha256sum`. Pass the reviewed literal values.

```bash
sha256sum "$P/common.json" "$P/muon48-tcp-generalist-001/recipe.json" \
  "$P/muon48-tcp-alignment-001/recipe.json"
DISPATCH=("$XR1_PY" -B xr1/tools/dispatch_tcp_continuation.py submit --preparation "$P"
  --source-sha256 "$REVIEWED_SOURCE_SHA" --common-sha256 "$REVIEWED_COMMON_SHA"
  --generalist-sha256 "$REVIEWED_GENERALIST_SHA" --alignment-sha256 "$REVIEWED_ALIGNMENT_SHA")
"${DISPATCH[@]}" --check-only
# After approval of this exact pair:
"${DISPATCH[@]}"
"$XR1_PY" -B xr1/tools/dispatch_tcp_continuation.py monitor --preparation "$P" --interval 60
```

Each job uses `c23g`, `thes2452`, one H100, 12 cores, and 96 GiB. Generalist requests 09:30:00 with a 33,000-second cutoff. Alignment requests 10:30:00 with a 36,600-second cutoff. Each reserves 1,200 seconds and uses `B:USR1@1200`. The stop marker is adjacent to the canonical run directory. The monitor queries `squeue --start` for both jobs on every iteration and reads terminal accounting separately.

If a dispatch is interrupted after the first submission, rerun the same reviewed command. A recorded ID is reused. A pending token without a local ID is recovered by its exact Slurm name. An ambiguous submission that Slurm cannot yet account for blocks retry. Preserve journal and logs when resolving it. Job failure leaves its run directory in place.

Training publishes numbered checkpoints every 2,000 local steps. A normal target or a graceful cutoff also publishes a validated final checkpoint and receipt. Evidence ZIPs and their sidecars record success or Python failure. Slurm node failure or process termination can interrupt the archive itself. Export preserves the accounting, logs, and any independently validated earlier checkpoints for that case.

## Export and transfer

Wait for terminal Slurm accounting. Run export on a CPU with CUDA hidden. Choose one destination and one cadence. The default exports all numbered candidates, with 16 available after two full runs. Choose `--every 4000` only for the optional smaller comparison. The exporter validates terminal receipts, audits the numbered checkpoint optimizer/cursor/calibration bindings, and uses hardlinks with a verified copy fallback. A repeated export to the same destination reuses identical files and rejects conflicting contents.

```bash
export CUDA_VISIBLE_DEVICES=
OUT="$HPC/exports/$E/val476-every2k-01"
"$XR1_PY" -B xr1/tools/export_tcp_continuation.py --preparation "$P" --output "$OUT" --every 2000
(cd "$OUT" && sha256sum -c candidates.json.sha256 CHECKPOINTS.sha256 training-combined-evidence.zip.sha256)
```

Transfer the export directory once, preserving relative paths. `CHECKPOINTS.sha256` enumerates the weight files. The combined training evidence ZIP contains preparation receipts, job accounting and available per-job evidence without weights. Verify the same three checksums after transfer. An interrupted transfer can resume missing files using the same immutable directory and checksums.

## Workstation offline evaluation

Use the reviewed clean stage and the existing workstation Python. The archived paths are declared in `evaluate_tcp_continuation.py` and the qualified historical evaluator. Required assets include the verified released base, historical offline Qwen processor/config, exact validation JSON and media, and `job6271818_v1/reference476.npz` with SHA `7b91ae673eeae041069a30086c02e18642c60715b0ea2764e93d12639cdc1381`.

```bash
E=tcp_muon48_targeted_continuation_v1
SSD=/mnt/robotics_ssd/ktt_rc_robotics_thesis
ROOT="$SSD/xr1_offline_evaluation/$E"
SRC="$ROOT/source_01"
TRANSFER="$ROOT/incoming/val476-every2k-01"
RESULT="$ROOT/results/val476-every2k-01"
PY=/home/ktt_rc/miniforge3/envs/xr1_inference_py311/bin/python
(cd "$TRANSFER" && sha256sum -c candidates.json.sha256 CHECKPOINTS.sha256 training-combined-evidence.zip.sha256)
cd "$SRC"
"$PY" -B xr1/tools/stage_tcp_continuation.py verify "$SRC"
"$PY" -B xr1/tools/evaluate_tcp_continuation.py run "$TRANSFER" "$RESULT" --gpus 0 1
```

The foreground launcher first verifies imports with CUDA hidden and binds the exact staged `mibot` source. Each worker uses the assigned physical GPU UUID and requires 16,384 MiB free at startup. Existing GPU processes are permitted. Logs stay in the same terminal and the campaign directory. Each worker restores A and B cold, then checks the exact A-B-A predictions over six frozen windows before evaluating candidates. Repeating the same command recovers checkpoint by checkpoint, using only results with the correct prediction checksum, worker identity, and parity audit. A single available checkpoint can be evaluated with same-checkpoint repeatability, while selection retains Muon48 pending cross-checkpoint parity.

The launcher automatically invokes CPU-only finalization and generates `combined-evidence.zip` and its sidecar. The saved arrays are used for Muon48, with 451 common H30 windows and the exact saved 5 mm measured pre-release proxy. The full campaign compares 16 × 476 = 7,616 candidate predictions. Evaluation reports episode-clustered confidence intervals, task and episode summaries, and window support. A 5% regression margin operationalizes orientation, quiet and H30 preservation for candidate selection. Selection uses the stated H3/H8 and 10% square-peg and near-release improvements, then the best Pareto candidate by mean of the two priority ratios. Retain Muon48 if none pass. The three vertical square-peg validation episodes limit precision for that task. These are offline validation gates. The sealed test remains closed and all physical gripper authority remains with the behavior tree.

If all worker audits already exist, finalize directly with CUDA hidden.

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -B xr1/tools/evaluate_tcp_continuation.py finalize "$TRANSFER" "$RESULT"
(cd "$RESULT" && sha256sum -c evaluation_receipt.json.sha256 combined-evidence.zip.sha256)
```

## Actual-data local preflight after CPU job 6568459

Before a new CPU submission run `xr1/tools/preflight_tcp_continuation_data.py --train <verified train directory> --schedule <verified historical schedules/natural directory> --output <new directory>` on a CUDA-hidden CPU. The script runs the actual production geometry/replay preparation, verifies the frozen 255 train JSON files and historical 1,158,816-position table, and records the exact 384,000 continuation draws, rotation reference audit, task coverage and first B24 metadata. No model or camera files are required. Do not reuse the failed qualification-01 receipt or overwrite its logs.
