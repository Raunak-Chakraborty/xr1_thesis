# TCP expanded trajectory experiment

This snapshot uses one CPU preparation allocation followed by the approved 23:45:00 H100 allocation. The H100 script requires a finalized CPU receipt. The train dataset, ZIP cache, Muon48 schedule, released weights and historical evidence are read-only inputs.

## Laptop

Run from the isolated checkout. The first Python is the system interpreter with NumPy. The second uses the existing Torch environment.

```bash
cd /home/horus/robotics_thesis/xr1_claix/worktrees/xr1_tcp_expanded_20261211_4oL83lKr
python3 -B xr1/tools/prepare_tcp_expanded.py verify-source
python3 -B xr1/tests/run_tcp_expanded_cpu_tests.py --suite numpy
CUDA_VISIBLE_DEVICES='' /home/horus/anaconda3/envs/forcevla_thesis_env/bin/python -B \
  xr1/tests/run_tcp_expanded_cpu_tests.py --suite framework
CUDA_VISIBLE_DEVICES='' PYTHONPATH=xr1 /home/horus/anaconda3/envs/forcevla_thesis_env/bin/python -B \
  -m unittest discover -s xr1/tests -p 'test_doosan_motion_*.py' -v
K=xr1/experiments/tcp_muon_expanded_trajectory_48k_v1
bash -n "$K/prepare_tcp_cpu.sbatch"
bash -n "$K/train_tcp.sbatch"
git -c core.whitespace=cr-at-eol diff --check
git -c core.whitespace=cr-at-eol diff --no-index --check /dev/null "$K/reference/results/checkpoint_comparison.csv" \
  || test "$?" -eq 1
sha256sum -c "$K/PACKAGE.sha256"
```

To specify the December source evidence explicitly, run `python3 -B xr1/tools/prepare_tcp_expanded.py verify-source --december-evidence PATH`. The path is the directory containing `source_sha256.txt` and `source_snapshot/`.

Package the reviewed source as follows. The archive includes compact archived evidence and offline evaluator sources. CPU preparation and training read the train split and existing remote assets.

```bash
PACKAGE_DIR="$(mktemp -d /tmp/xr1_tcp_final.XXXXXX)"
PACKAGE="$PACKAGE_DIR/tcp_muon_expanded_trajectory_48k_v1_source.tar.gz"
(
  set -Eeuo pipefail
  umask 077
  set -o noclobber
  cut -d ' ' -f3- "$K/PACKAGE.sha256" | tar -czf - -T - "$K/PACKAGE.sha256" "$K/REVIEW.md" > "$PACKAGE"
  cd "$PACKAGE_DIR"
  sha256sum "$(basename "$PACKAGE")" > "$(basename "$PACKAGE").sha256"
)
```

Transfer the tarball and its separate SHA256 file to `/home/zk443626/robotics_thesis/incoming/` on CLAIX. The optional workstation evaluation also uses this tarball in its own incoming directory.

## CLAIX CPU preparation

Stage a new source directory on CLAIX T1. Use the existing offline Hugging Face cache from the original CLAIX XR-1 setup. Set `HF` to the absolute existing cache root if the archived environment uses a different layout. The CPU audit and trainer bind the resolved Qwen config, tokenizer and processor bytes.

```bash
set -Eeuo pipefail
umask 077
B=/home/zk443626/robotics_thesis
H=/hpcwork/zk443626/robotics_thesis
E=tcp_muon_expanded_trajectory_48k_v1
K=xr1/experiments/$E
WT="$B/worktrees/$E"
A="$B/incoming/${E}_source.tar.gz"
PREP="$H/preparations/$E/cpu_review_01"
source "$B/configs/xr1_hf_offline.env"
HF="${HF_HOME:?Set the existing absolute offline HF_HOME}"
(cd "$(dirname "$A")" && sha256sum -c "$(basename "$A").sha256")
mkdir "$WT"
tar -xzf "$A" -C "$WT"
(cd "$WT" && sha256sum -c "$K/PACKAGE.sha256")
mkdir -p "$(dirname "$PREP")" "$H/logs/$E" "$H/runs/$E" "$H/exports/$E"
test ! -e "$PREP"
test -d "$HF/hub/models--Qwen--Qwen3-VL-4B-Instruct"
```

Queue the CPU preparation on CLAIX T1.

```bash
CPU_JOB="$(sbatch --parsable --output="$H/logs/$E/cpu-%j.out" --error="$H/logs/$E/cpu-%j.err" \
  "$WT/$K/prepare_tcp_cpu.sbatch" "$PREP" "$HF")"
CPU_JOB="${CPU_JOB%%;*}"
```

The CPU script accepts an optional third argument for an existing Job5888912 log under `/hpcwork/zk443626/robotics_thesis/runs/xr1_motion_muon_l1_20261119_161501/logs/`. The audit checks the historical submission script, source worktree and hashes, job ID, checkpoint metadata, schedule and training log. The archived search found no job-local effective config. The audit records historical evidence as `BOUND` or `UNRESOLVED` for information. The new recipe independently sets `async_train=false`.

`reconstructed_candidate_config.json` records the historical source reconstruction. `effective_config.json` records the runner, data and trainer settings used for the new TCP experiment. A successful CPU job prints `CPU_RECEIPT_FINALIZED=<absolute path>` and exits zero. It writes `audit_report.json`, `effective_config.json`, `recipe.json`, `policy_inventories.json`, `optimizer_contract.json`, `train_inventory.json`, `train_cache.json`, both test logs and `cpu_receipt.json`. The receipt schema `xr1-tcp-expanded-cpu-receipt-v1` has `status="FINALIZED"`, `async_train=false`, `effective_config_sha256`, `recipe_sha256`, `prepared_files`, source and input identities, HF root and `resume_qualified=false`. The CPU job hashes the released weights once. The H100 launch verifies the CPU-stamped inode, size, mtime and ctime for the same immutable file. The report records the real batch-24 loader fixture, live meta inventory, installed Muon defaults, framework test results and free space on the run filesystem.

```bash
(cd "$PREP" && sha256sum -c audit_report.json.sha256 cpu_receipt.json.sha256)
python3 -m json.tool "$PREP/audit_report.json"
```

Use this read-only command when inspecting a finalized receipt separately. The training script already validates it at launch.

```bash
module load Python/3.11.5
cd "$WT"
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$WT/xr1:$B/envs/xr1_motion_addons_v1"
"$B/envs/xr1_fp32/bin/python" -B xr1/tools/prepare_tcp_expanded.py validate-only \
  --receipt "$PREP/cpu_receipt.json"
```

## Single H100 allocation

Queue the single approved H100 job using the CPU job ID. Slurm starts it after successful CPU preparation.

```bash
RUN="$H/runs/$E/full_01"
sbatch --dependency="afterok:$CPU_JOB" --kill-on-invalid-dep=yes \
  --output="$H/logs/$E/h100-%j.out" --error="$H/logs/$E/h100-%j.err" \
  "$WT/$K/train_tcp.sbatch" "$PREP/cpu_receipt.json" "$RUN"
```

The fresh released-base run observes its first 64 actual updates. It compares weighted output-gradient norms at pre-update steps 0, 15 and 63. At completed steps 1, 16 and 64 it reports per-module gradient norms, zero-gradient tensor counts, sampled parameter changes and batch eligibility. Logs show allocated and reserved bytes, device capacity and free bytes, allocator peaks, throughput and projected updates. Low reserved headroom and unusually large finite trajectory-to-flow gradient ratios trigger warnings. Reaching 48,284 updates by 23h15 requires about 0.577 updates/s end-to-end including initialization and checkpoint writes.

Slurm requests `B:USR1@1800`. The shell catches it during `wait` and the callback stops at a completed update. The elapsed-time fallback triggers at 23h15 from allocation start, with 30 minutes reserved for the graceful save. Lightning writes a full-state numbered checkpoint every 2,000 updates. The separate `motion-NNNNNN-graceful.ckpt` is validated on CPU after writing and published with a SHA256 sidecar.

Check the Slurm allocation state and the independently checksummed `final_receipt.json`. Its schema is `xr1-tcp-expanded-final-receipt-v1` and it records the completed step, intended steps, target completion, stop reason, Slurm job ID, startup observation status, async flag, recipe and effective-config identities, and graceful checkpoint path and SHA256. A numbered checkpoint can also be inspected with `validate-only --checkpoint PATH`. GPU resume remains unqualified.

```bash
cd "$WT"
RUN="$H/runs/$E/full_01"
(cd "$RUN" && sha256sum -c final_receipt.json.sha256)
FINAL="$("$B/envs/xr1_fp32/bin/python" -B -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$RUN/final_receipt.json")"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$WT/xr1:$B/envs/xr1_motion_addons_v1" \
  "$B/envs/xr1_fp32/bin/python" -B xr1/tools/prepare_tcp_expanded.py validate-only \
  --receipt "$PREP/cpu_receipt.json" --checkpoint "$FINAL"
```

## Workstation offline validation

Choose new checkpoint steps before looking at their validation metrics. The export accepts the exact names of at least two checkpoints. The example applies if the 4,000- and 8,000-step checkpoints exist. Run this read-only export on CLAIX after a verified final receipt.

```bash
cd "$WT"
EXPORT="$H/exports/$E/val_candidates_01"
"$B/envs/xr1_fp32/bin/python" -B xr1/tools/export_tcp_expanded_eval.py \
  --run-root "$RUN" --output "$EXPORT" motion-004000.ckpt motion-008000.ckpt
```

Transfer the small export directory and the files named by `checkpoint_files.txt` from the exact `RUN` into a new workstation transfer directory `/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/tcp_muon_expanded_trajectory_48k_v1/incoming/val_candidates_01`, preserving the `checkpoints/` subdirectory. Verify `CHECKPOINTS.sha256`, `candidates.json.sha256` and `cpu_receipt.json.sha256` there. The separate historical `reference476.npz` must already be present at `/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/job6271818_v1/reference476.npz`. If absent, recover that member into the existing expected location via the owner of the verified original kit. This experiment does not rewrite it.

On the workstation, extract the reviewed source archive in a new directory and run the CPU preflight. The archived isolated evaluator source and local processor are checked against the historical evidence. The driver uses its own new results root and guards both GPUs against existing compute users.

```bash
set -Eeuo pipefail
umask 077
SSD=/mnt/robotics_ssd/ktt_rc_robotics_thesis
E=tcp_muon_expanded_trajectory_48k_v1
R="$SSD/xr1_offline_evaluation/$E"
A="$R/incoming/${E}_source.tar.gz"
SOURCE="$R/source_01"
TRANSFER="$R/incoming/val_candidates_01"
PY=/home/ktt_rc/miniforge3/envs/xr1_inference_py311/bin/python
(cd "$R/incoming" && sha256sum -c "$(basename "$A").sha256")
mkdir "$SOURCE"
tar -xzf "$A" -C "$SOURCE"
cd "$SOURCE"
K=xr1/experiments/$E
sha256sum -c "$K/PACKAGE.sha256"
(cd "$TRANSFER" && sha256sum -c candidates.json.sha256 cpu_receipt.json.sha256 CHECKPOINTS.sha256)
CUDA_VISIBLE_DEVICES='' "$PY" -B "$K/evaluate_tcp_expanded.py" prepare "$TRANSFER" val476
```

With two reserved workstation GPUs, execute the new-checkpoint evaluation.

```bash
"$PY" -B "$K/evaluate_tcp_expanded.py" run "$TRANSFER" val476 "$R/results/val476_01" --gpus 0 1
```

The top-level `evaluation_receipt.json` and `comparison.csv` have independent checksums. Per-checkpoint `audit.json` binds all 476 predictions and metrics. The driver uses the archived seeds and checks token and pixel SHA256s, sample and episode identity, targets and masks. Each worker tests exact cold-to-warm A-B-A output parity over six fixed windows using new checkpoints. The two workers load independent models and reuse one model per worker across compatible checkpoints. An alternate inventory requires a fresh released base. The run leaves the previous 32 + 10 completed checkpoint results intact and uses their available saved summaries as references.

The optional targeted stage uses 18 observations with four frozen seeds each. It produces a separate comparison across the new checkpoints and baseline-independent trajectory metrics. The original 476 inputs and seeds remain the paired historical stage.

```bash
"$PY" -B "$K/evaluate_tcp_expanded.py" run "$TRANSFER" alignment72 "$R/results/alignment72_01" --gpus 0 1
```

Archive failed staging in place for inspection and choose a new output name for a later approved execution.
