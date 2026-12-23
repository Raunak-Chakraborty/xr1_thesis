# Fresh XR-1 Muon48 Last2

Run each block on the named machine. The implementation uses the released XR-1 base, the historical train split, and the original frozen schedule. It targets 48,284 cumulative updates at B24, from fresh initialization. The first H100 allocation is the actual training run.

## Laptop · verify and qualify

```bash
W=/home/horus/robotics_thesis/xr1_claix/muon48_last2_20261223_qB18pjPD/worktree
cd "$W"
E=xr1_motion_muon_l2_48k_ablation_v1
K="$W/xr1/experiments/$E"
PY=/home/horus/anaconda3/envs/forcevla_thesis_env/bin/python
A="$W/../../transfers/xr1_two_successful_inference_v1"
D="$W/../../muon48_final_tcp_20261214/local_train_geometry_inputs"
MUON="$W/../../evidence/fresh_balanced_v2/job_5692780_selected_12/checkpoints/balanced_muon_l2/motion-001000.ckpt"
FRAMEWORK="$W/../../worktrees/xr1_loader_reliability_candidate/.venv/lib/python3.11/site-packages"
BASE="$A/shared/pretrained/model_states.pt"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$W/xr1:$FRAMEWORK" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$K/evidence/tmp"
export TMPDIR="$K/evidence/tmp"

"$PY" -B "$K/contract.py" verify
sha256sum --strict -c "$K/SOURCE.sha256"
(
    set -Eeuo pipefail
    while read -r hash file; do
        git show "96b61e5a41298685c4f0bc249658f787aad4a8c4:$file" |
            sha256sum --check <(printf '%s  -\n' "$hash")
    done < "$K/historical_source.sha256"
)
"$PY" -B "$K/inventory.py" "$BASE"
"$PY" -B "$K/cpu_fixtures.py" --train-root "$D/train" --schedule-dir "$D/schedules/natural" \
    --framework --archived-base "$BASE" --archived-muon "$MUON"
"$PY" -B -m unittest xr1.tests.test_doosan_motion_focus xr1.tests.test_doosan_motion_loss \
    xr1.tests.test_doosan_motion_optimizer xr1.tests.test_claix_checkpoint xr1.tests.test_claix_replay
"$PY" -B - "$K" <<'PYTHON'
from pathlib import Path
import sys
files = sorted(Path(sys.argv[1]).glob('*.py')) + [Path('xr1/tools/run_natural_longrun.py'),
                                               Path('xr1/tests/test_claix_replay.py')]
for f in files:
    compile(f.read_bytes(), str(f), 'exec')
print(f'Compiled {len(files)} Python source files')
PYTHON
for f in "$K"/*.sh "$K"/*.sbatch; do bash -n "$f" || exit; done
git diff --check
```

The optional sibling site-packages path supplies existing Lightning 2.5.3, MMEngine and Transformers. The laptop check restores the saved job 5692780 Muon checkpoint and reads its moment slots. Its runnable interruption fixture uses the existing AdamW control. The pinned Muon update, real B24 packing and full-weight B1 memory and continuation checks are part of the CLAIX CPU gate.

## Laptop · publish the reviewed branch

```bash
cd "$W"
BRANCH=thesis/xr1-motion-muon-l2-48k-ablation-v1
test "$(git branch --show-current)" = "$BRANCH"
git add xr1/tools/run_natural_longrun.py xr1/tests/test_claix_replay.py \
    "$K"/*.py "$K"/*.json "$K"/*.sha256 "$K"/*.md "$K"/*.sh "$K"/*.sbatch
git diff --cached --check
git diff --cached --stat
git diff --cached
git commit -m "Add fresh XR-1 Muon48 Last2 ablation"
git push -u origin "$BRANCH"
git rev-parse HEAD
```

The implementation evidence archive is separate from the source commit. The source verifier prints both the raw `SOURCE.sha256` file hash and the canonical hash of the JSON path-to-file-hash map. A source change requires regenerating the manifest with `contract.py generate`, reviewing the diff, and qualifying that source before dispatch.

## CLAIX login · pin source and submit independent CPU qualification

```bash
B=/home/zk443626/robotics_thesis
H=/hpcwork/zk443626/robotics_thesis
E=xr1_motion_muon_l2_48k_ablation_v1
BRANCH=thesis/xr1-motion-muon-l2-48k-ablation-v1
W="$B/worktrees/${E}_source_01"
K="$W/xr1/experiments/$E"
P="$H/preparations/$E/qual-01"
L="$H/logs/$E/cpu"
R="$H/runs/$E/run-01"
X="$H/exports/$E/run-01-every4k"
git clone --branch "$BRANCH" https://github.com/Raunak-Chakraborty/xr1_thesis.git "$W"
REV="$(git -C "$W" rev-parse HEAD)"
printf 'Review this commit against the published laptop SHA: %s\n' "$REV"
source "$K/claix_environment.sh" "$W"
cd "$W"
"$XR1_PY" -B "$K/contract.py" verify
sha256sum --strict -c "$K/SOURCE.sha256"
mkdir -p "$(dirname "$P")" "$L"
CPU="$(sbatch --parsable --output="$L/cpu-%j.out" --error="$L/cpu-%j.err" \
    "$K/prepare_cpu.sbatch" "$W" "$P" "$REV")"
printf '%s\n' "$CPU"
```

```bash
squeue --start -j "$CPU" -o '%.12i %.12T %.19S %.19e %.12M %R'
sacct -j "$CPU" --format=JobID,State,Elapsed,Timelimit,ExitCode,MaxRSS
tail -F "$L/cpu-$CPU.out" "$L/cpu-$CPU.err"
```

When Slurm reports completion, verify the receipt. A failed gate writes `failure.json` when Python can catch the failure. Slurm stderr and accounting cover terminations such as OOM. Use a new preparation directory for a new attempt.

```bash
(cd "$P" && sha256sum --strict -c cpu_receipt.json.sha256)
"$XR1_PY" -B "$K/operations.py" receipt "$P"
```

## CLAIX login · actual H100 training and monitoring

```bash
J="$("$XR1_PY" -B "$K/operations.py" submit "$P" "$R" fresh)"
printf '%s\n' "$J"
squeue --start -j "$J" -o '%.12i %.12T %.19S %.19e %.12M %R'
squeue -j "$J"
sacct -j "$J" --format=JobID,State,Start,End,Elapsed,Timelimit,ExitCode,MaxRSS
tail -F "$R/segments/$J/training.log"
```

Slurm can leave the pending start time unspecified. `XR1_LAST2_PROGRESS` includes the globally completed updates, consumed draws, measured updates/s for this allocation, projected remaining seconds, and peak allocated/reserved GPU bytes. The first 64 actual updates check loss, selected gradients, optimizer state and selected weights. `first64.json` records the successful boundary. The original safe-stop convention uses USR1 at 23 hours and reserves 45 minutes for checkpointing. Use the same marker for an operator-requested graceful stop after the job starts.

```bash
watch -n 30 -t "squeue -j '$J'; tail -n 25 '$R/segments/$J/training.log'"
# Run only to request a graceful stop
test -d "$R/segments/$J" && touch "$R/segments/$J/STOP_REQUESTED"
```

## CLAIX login · safe continuation

Wait for the allocation to exit successfully. Read its final receipt. If `finished_target` is false, submit the next allocation against the same preparation and run roots. The dispatcher selects and hashes the most recent verified graceful checkpoint. The job rechecks the full state and reloads the original frozen base. Missing or invalid graceful state blocks dispatch or startup. A node failure with only numbered checkpoints available requires separate recovery review.

```bash
sacct -j "$J" --format=JobID,State,Elapsed,Timelimit,ExitCode,MaxRSS
cat "$R/segments/$J/final_receipt.json"
J="$("$XR1_PY" -B "$K/operations.py" submit "$P" "$R" resume)"
printf '%s\n' "$J"
squeue --start -j "$J" -o '%.12i %.12T %.19S %.19e %.12M %R'
tail -F "$R/segments/$J/training.log"
```

## CLAIX login · export 4,000 through 48,000

After the 48,284-step graceful receipt, export the twelve original numbered checkpoint files by hardlink. For separate filesystems, use a fresh output directory and add `--copy-checkpoints`. Export verifies full-state structure and hashes the actual source and destination bytes. The other numbered checkpoints and graceful files remain in the run tree.

```bash
"$XR1_PY" -B "$K/operations.py" export "$R" "$X"
(cd "$X" && sha256sum --strict -c MANIFEST.sha256 CHECKPOINTS.sha256)
```

## Laptop · resumable transfer

```bash
E=xr1_motion_muon_l2_48k_ablation_v1
REMOTE=zk443626@login23-1.hpc.itc.rwth-aachen.de
REMOTE_EXPORT="/hpcwork/zk443626/robotics_thesis/exports/$E/run-01-every4k"
DEST="$HOME/robotics_thesis/xr1_claix/transfers/$E/run-01-every4k"
mkdir -p "$DEST"
rsync -ah --partial-dir=.rsync-partial --info=progress2 \
    -e 'ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3' \
    "$REMOTE:$REMOTE_EXPORT/" "$DEST/"
(cd "$DEST" && sha256sum --strict -c MANIFEST.sha256 CHECKPOINTS.sha256)
```

## Workstation · VAL476 evaluation on both RTX A5000s

Place the verified export at `$TRANSFER`. Use the source clone of the already verified post48k evaluator at `$REFSRC` and the committed Last2 checkout at `$W`. The reference manifest pins the exact archived helpers and saved observations. Existing workstation assets include the verified Qwen cache, restore-input processor, released base, validation split, and `job6271818_v1/reference476.npz`. The Last2 entry point verifies the original VAL observation bytes and reads the saved historical comparison. It loads only new Last2 candidates for inference.

```bash
SSD=/mnt/robotics_ssd/ktt_rc_robotics_thesis
E=xr1_motion_muon_l2_48k_ablation_v1
ROOT="$SSD/xr1_offline_evaluation/$E"
W="$ROOT/source"
K="$W/xr1/experiments/$E"
REFSRC="$SSD/xr1_offline_evaluation/tcp_muon48_targeted_continuation_v1/source_02_from_laptop_verified"
TRANSFER="$ROOT/transfers/run-01-every4k"
OUT="$ROOT/results/run-01-val476"
PY="$HOME/miniforge3/envs/xr1_inference_py311/bin/python"
export HF_HOME="$SSD/xr1_inference_workspace_v1/hf_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W/xr1" MAX_LENGTH=12288
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
unset XR1_DOOSAN_ZIP_CACHE_ROOT XR1_DOOSAN_OFFLINE_FRAME_ROOT
cd "$W"
"$PY" -B "$K/contract.py" verify
(cd "$REFSRC" && sha256sum --strict -c "$K/evaluator_reference.sha256")
CUDA_VISIBLE_DEVICES='' "$PY" -B "$K/evaluate.py" preflight "$REFSRC" "$TRANSFER"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
"$PY" -u -B "$K/evaluate.py" run "$REFSRC" "$TRANSFER" "$OUT" --gpus 0 1
cat "$OUT/evaluation_receipt.json"
```

Run it in the foreground. Each physical GPU checks cold A/B against persistent A→B→A on six frozen observations, then handles six candidates. Running the same command after interruption revalidates the plan and completed candidate artifacts before continuing. The successful result includes 5,712 predictions, the archived trajectory reports, a comparison CSV, and an evaluation receipt.
