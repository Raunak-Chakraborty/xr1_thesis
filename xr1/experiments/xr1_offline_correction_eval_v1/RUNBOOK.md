# XR-1 offline correction evaluation

Use one foreground terminal on the workstation. Review the evaluator source and [REPORT.md](REPORT.md) before running inference. Commands assume the workstation account and paths in the supplied inventory. The evaluator checks the live assets, processor, source, two physical GPUs and free space before inference.

## Laptop CPU tests and source bundle

From the checkout root:

```bash
set -Eeuo pipefail
umask 077
E="$PWD/xr1/experiments/xr1_offline_correction_eval_v1"
P=/home/horus/anaconda3/envs/rust_seg/bin/python
N="$(cat ../context/native_source_root.txt)"
L=/home/horus/robotics_thesis
D="$L/dataset/xr1_claix_transfer_v1"
R="$L/xr1_claix"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
(cd "$E" && sha256sum --strict -c SOURCE.sha256)
(cd "$E" && "$P" -B -m unittest discover -s tests -v)
"$P" -B "$E/tests/laptop_assets.py" \
  "$D/dataset_v2/splits" ../context/reference/selection476.json "$N" \
  "$R/evidence/motion_focus_v1/job1_5614826/checkpoint_transfer/config/resolved_compact_config.json" \
  "$D/pretrained/Xiaomi-Robotics-1-5B/model_states.pt" \
  "$R/checkpoints/job_5888912_every4k/trials/motion_muon_l1/checkpoints/motion-048000.ckpt"
"$P" -B "$E/tests/laptop_media.py" "$D/dataset_v2/splits/val" "$D/media/source_videos/splits/val" \
  "$D/portable_runtime_v1/hf_home/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17" \
  ../context/reference/selection476.json
"$P" -B "$E/evaluate.py" prepare --splits "$D/dataset_v2/splits" \
  --selection ../context/reference/selection476.json --out "$(mktemp -d /tmp/xr1-correction-cpu.XXXXXXXX)"
SRC_TMP="$(mktemp -d /tmp/xr1-correction-source.XXXXXXXX)"
"$P" -B "$E/transfer.py" package "$SRC_TMP/xr1-offline-correction-source.zip" --native-source "$N"
(cd "$SRC_TMP" && sha256sum --strict -c xr1-offline-correction-source.zip.sha256)
```

For Muon48-only transfer, the same package command without `--native-source "$N"` produces the evaluator only. Put the ZIP and sidecar from the printed path in `/home/ktt_rc/Downloads` on the workstation via the established file transfer. The combined bundle holds the changed evaluator and the part of the qualified native source manifest unavailable under matching hashes in the verified historical source. Native checkpoint export is an independent, existing workflow.

## Workstation source installation

```bash
set -Eeuo pipefail
umask 077
SSD=/mnt/robotics_ssd/ktt_rc_robotics_thesis
PY=/home/ktt_rc/miniforge3/envs/xr1_inference_py311/bin/python
ROOT="$SSD/xr1_offline_evaluation/xr1_offline_correction_eval_v1"
OLD="$SSD/xr1_motion_job1_5614826/results/five_models_20261111_203437/isolated_xr1_source"
DL=/home/ktt_rc/Downloads
ZIP="$DL/xr1-offline-correction-source.zip"
mountpoint -q /mnt/robotics_ssd
test -x "$PY"
(cd "$DL" && sha256sum --strict -c xr1-offline-correction-source.zip.sha256)
mkdir -p "$ROOT/installations"
INSTALL="$(mktemp -d "$ROOT/installations/source.XXXXXXXX")"
"$PY" -B - "$ZIP" "$INSTALL" <<'PY'
from pathlib import Path, PurePosixPath
import hashlib, sys, zipfile

archive, root = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
with zipfile.ZipFile(archive) as z:
    names = z.namelist()
    if len(set(names)) != len(names) or z.testzip() is not None:
        raise SystemExit("Corrupt or duplicate ZIP members")
    manifest = {}
    for line in z.read("SHA256SUMS").decode().splitlines():
        checksum, name = line.split("  ", 1)
        if name in manifest:
            raise SystemExit("Duplicate ZIP checksum")
        manifest[name] = checksum
    if set(manifest) != set(names) - {"SHA256SUMS"} or sum(i.file_size for i in z.infolist()) > 32*2**20:
        raise SystemExit("Unexpected ZIP inventory or size")
    for name in manifest:
        relative = PurePosixPath(name)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name
                or name != relative.as_posix() or name.endswith("/")
                or (name != "NATIVE_INHERITED" and relative.parts[0] not in ("evaluator", "native-delta"))):
            raise SystemExit(f"Unsafe ZIP member {name}")
        content = z.read(name)
        if hashlib.sha256(content).hexdigest() != manifest[name]:
            raise SystemExit(f"ZIP member hash mismatch {name}")
        path = root.joinpath(*relative.parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
print(root)
PY
EV="$INSTALL/evaluator"
(cd "$EV" && sha256sum --strict -c SOURCE.sha256)
printf '%s\n' "$INSTALL"
```

Keep these shell variables for subsequent commands. Resume a run using the same installed directory and output paths printed by the initial run. The GPU runner checks the source manifest again.

## Workstation CPU re-score and preselect pairs

```bash
RUN="$(mktemp -d "$ROOT/session.XXXXXXXX")"
printf '%s\n' "$RUN"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4
"$PY" -B "$EV/evaluate.py" prepare --out "$RUN/prepared"
"$PY" -B "$EV/evaluate.py" rescore --prepared "$RUN/prepared/natural-plan.json" --out "$RUN/historical-rescore"
```

The same `rescore` command with `--reference-only` scores the two pinned arrays. Keep a separate output directory for that operation. Pass `--last2-archive` only with an explicitly located Last2 VAL476 result tree containing the audited `predictions.npz` format from the cited Last2 evaluator. The historical import reads existing arrays and does zero model forwards. It lists missing campaign paths or qualified arrays. A target, mask, seed, processor digest or archive checksum mismatch stops the affected command and yields failure evidence.

## Workstation Muon48 CPU preflight and dual-GPU run

```bash
"$PY" -B "$EV/evaluate.py" preflight --family muon48 --source-root "$OLD" --out "$RUN/muon48-preflight"
"$PY" -B "$EV/evaluate.py" parity --preflight "$RUN/muon48-preflight/preflight.json" --out "$RUN/muon48-parity"
"$PY" -B "$EV/evaluate.py" run \
  --preflight "$RUN/muon48-preflight/preflight.json" --parity "$RUN/muon48-parity/parity.json" \
  --prepared "$RUN/prepared/natural-plan.json" --pairs final --out "$RUN/muon48-natural"
```

The parity command uses six fixed VAL476 windows on each A5000. It checks an independent cold load and persistent repeated restores and reports cross-device and archived-reference deltas. Only passing parity unlocks natural pairs. The natural run uses the prepared pairs and controls with eight deterministic paired noise seeds. It reuses archived Muon48 predictions for VAL476 scoring. Each run prints GPU rates, ETA and memory and saves predictions in local shards. Repeat the identical command with the same `--out` to skip complete checksum-bound shards. A new source, plan or checkpoint requires a new output directory. Both workers terminate on failure and leave partial artifacts and logs in place.

## Later Native Motion6 checkpoints

Use only the completed, existing Native Motion6 evaluation export for job 7127741. The declared location below is from the qualified Native Motion6 runbook. Point `NATIVE_TRANSFER` at the actual verified local copy when it is available. Preserve the export's checksums and candidate receipt.

```bash
NATIVE_SOURCE="$INSTALL/qualified-native"
NATIVE_TRANSFER="$SSD/xr1_offline_evaluation/xr1_native_tcp_motion6_v1/transfers/run-01-every4k"
"$PY" -B "$EV/transfer.py" provision-native "$INSTALL" "$NATIVE_SOURCE" "$OLD"
(cd "$NATIVE_TRANSFER" && sha256sum --strict -c candidates.json.sha256 CHECKPOINTS.sha256)
"$PY" -B "$EV/evaluate.py" preflight --family native --source-root "$NATIVE_SOURCE" \
  --transfer "$NATIVE_TRANSFER" --out "$RUN/native-preflight"
"$PY" -B "$EV/evaluate.py" parity --preflight "$RUN/native-preflight/preflight.json" --out "$RUN/native-parity"
"$PY" -B "$EV/evaluate.py" run \
  --preflight "$RUN/native-preflight/preflight.json" --parity "$RUN/native-parity/parity.json" \
  --prepared "$RUN/prepared/natural-plan.json" --pairs final --out "$RUN/native-offline"
```

This evaluates VAL476 at every verified 4,000-step milestone and the true final step. `--pairs final` runs the natural protocol on the final checkpoint. For natural pairs at each milestone, choose `--pairs all` before the campaign. If VAL476 results already exist, use `--suite natural --pairs all` with a fresh output directory to avoid recomputing VAL476. With multiple checkpoints, parity compares independent cold A and B against persistent A→B→A on each GPU. The finalizer reports matched VAL476 H15 selection skill and paired physical errors against saved Muon48.

## Evidence verification

Each invocation prints a ZIP and SHA256 path. The ZIP includes status, compact metrics and relevant worker logs. Predictions, data and images stay local. For a printed path stored in `EVIDENCE`:

```bash
EV_DIR="$(dirname "$EVIDENCE")"
EV_FILE="$(basename "$EVIDENCE")"
(cd "$EV_DIR" && sha256sum --strict -c "$EV_FILE.sha256")
"$PY" -B - "$EVIDENCE" <<'PY'
import hashlib, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    rows = [line.split("  ", 1) for line in z.read("SHA256SUMS").decode().splitlines()]
    names = [name for _, name in rows]
    if z.testzip() or len(set(names)) != len(names) or set(z.namelist()) != {*names, "SHA256SUMS"}:
        raise SystemExit("Evidence ZIP inventory or CRC mismatch")
    for checksum, name in rows:
        if hashlib.sha256(z.read(name)).hexdigest() != checksum:
            raise SystemExit(f"Evidence hash mismatch: {name}")
print("EVIDENCE=PASS")
PY
```

## Read job 7127741 telemetry on the existing CLAIX login shell

Read the existing job identity and log paths first. The qualified runbook uses the following run and log namespace. If `scontrol` reports a different log location, point `LOG` at its recorded `StdOut`. Use the failure receipt when the run did not finish.

```bash
scontrol show job -o 7127741
H=/hpcwork/zk443626/robotics_thesis
E=xr1_native_tcp_motion6_v1
RUN_GPU="$H/runs/$E/run-01"
LOG="$H/logs/$E/h100-7127741.log"
python3 - "$RUN_GPU" "$LOG" <<'PY'
import hashlib, json, pathlib, sys
run, log = map(pathlib.Path, sys.argv[1:])
assert str(json.loads((run / "run.json").read_bytes())["job_id"]) == "7127741"
for name in ("first64.json", "final_receipt.json", "failure.json"):
    path = run / name
    if path.is_file():
        expected, published = (run / (name + ".sha256")).read_text().split()
        raw = path.read_bytes()
        assert published == name and hashlib.sha256(raw).hexdigest() == expected
        receipt = json.loads(raw)
        print(name, receipt.get("summary", {k: receipt.get(k) for k in (
            "completed_step", "reason", "peak_allocated_bytes", "peak_reserved_bytes")}))
if log.is_file():
    rows = [json.loads(line.split("NATIVE_PROGRESS ", 1)[1]) for line in log.read_text().splitlines()
            if "NATIVE_PROGRESS " in line]
    if rows:
        print("last periodic training sample", {k: rows[-1][k] for k in (
            "step", "peak_allocated_bytes", "peak_reserved_bytes")})
PY
```

The single `torch.cuda.reset_peak_memory_stats()` in `train.py` runs before model construction. First64 and later progress rows capture cumulative allocator peaks since that reset. The final success receipt has no final peak fields. The last periodic sample can precede the final update or checkpoint, and startup before the reset is outside the measurement. Failure receipts can capture failure-time peaks when CUDA was initialized.
