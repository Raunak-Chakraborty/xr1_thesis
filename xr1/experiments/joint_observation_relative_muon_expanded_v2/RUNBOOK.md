# Joint observation-relative Muon expanded v2

The isolated source checkout starts at rollback commit `6124c4908fdd6375d518b520cb3c0aa81aba0b3a` with December parent `3803b1f5211c3257ad691d79c11f57f39f6cf15f`. This experiment uses the untrimmed Muon48 train view from the `96b61e5a41298685c4f0bc249658f787aad4a8c4` lineage. The historical December verification command still authenticates the December archive.

The finalized TCP package outer SHA256 is `25cf6cb1d1343067c644df57307c6648983afd14a01b366c0db67e1ae9bea674`. The package and supplied extracted snapshot passed `PACKAGE.sha256`. The source review compared the actual Git parents. December changes cap training windows at trim boundaries, clamp proposed async prefixes to valid contiguous rows, change motion emphasis to suffix-relative indexing, handle zero prefix weights, and add its own launcher and health monitoring. V2 uses the finalized TCP policy selector, optimizer routing and checkpoint machinery, the fresh training diagnostics and the persistent validation preparation design. The joint runner uses its own action, normalization and checkpoint contract.

## Recipe

| Setting | Value |
|---|---|
| Experiment and representation | `joint_observation_relative_muon_expanded_v2` and `joint_observation_relative_v2` |
| Start | Released XR-1 SHA256 `94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7`, fresh step zero |
| Data | 255 train, 34 validation and 34 sealed test episodes. CPU preparation reads train only |
| Training | 48,284 updates, batch 24, world 1, accumulation 1, repeat 4, seed 42, rank/update seed `900100 + 997 * step + rank` |
| Replay | Epoch-zero DistributedSampler permutation, four ordered persistent workers, prefetch 2, pin memory false |
| Action | `(30,60)`, row `k-1` is measured `q[t+k]-q[t]` for J1–J6 in rad, original binary gripper in channel 6 |
| Decoder | Add each denormalized joint row to the same raw measured `q[t]`. Decode rows independently |
| State and inference | 19 meaningful force-free values in `(1,60)`, original q01/q99, external camera 2 then wrist, original processor and resolution, five steps, BF16 inference |
| Optimizer | `pytorch-optimizer==4.1.0` Hybrid Muon LR `7.5e-5`, AdamW LR `2e-5`, warmup 500, cosine floor 0.25, norm clip 1 |
| Precision | FP32 selected masters, BF16 frozen weights, BF16 mixed precision, TF32 disabled |
| Loss | 0.5 flow MSE + 1.0 complete-series motion FFT + 0.5 choice + 0.5 score, motion weights 2/1.25/0.75. Async training explicitly false |
| Endpoint term | H3/5/8 direct rows, reconstruct `x_t+(1-t)*v_pred` in FP32, compare denormalized radian errors with smooth-L1 beta 1 after dividing by fixed row `max(std + 1e-6, 1e-6)`. Equal weight over nonempty horizon/joint cells. Coefficient rises from 0 at step 500 to 0.1 at step 2000 |
| Saves and stop | Full-state compact every 2000 updates and at graceful exit. USR1 1200 seconds before walltime and 23h35 fallback from allocation start. Fresh training only |

Each repeated sample draws its own noise and timestep. Training uses `x_t=(1-t)*noise+t*action` and velocity target `action-noise`. The endpoint term emphasizes the sampled endpoints at each flow timestep. It uses Huber error on the estimated clean endpoint, so it weights velocity errors by reconstruction time and uses a linear tail for large errors. The model uses the same forward pass for all losses. A zero maximum is exercised in regression fixtures. The FFT uses only complete supervised J1–J6 velocity series. Historical TCP's generic loss included gripper among its active frequency channels. The submitted expanded TCP loss already uses only the six motion channels. Joint V2 also keeps gripper in flow MSE and in valid auxiliary targets.

The exact `last1_expanded_dit2_v1` policy has 75 tensors and 245,234,944 elements. It retains vision block 23, language layer 35, DiT layer 35 and six baseline interfaces. It adds the three choice/score projectors, visual merger, final language norm and DiT layer 34. Tied embedding/vocabulary and earlier/deepstack parameters are frozen. Routing totals 147,075,072 Muon, 98,113,024 AdamW decay, and 46,848 AdamW no decay. The archived and locally read released inventories agree on selected keys `d790f7e72b04f618c65e86f64f5754491c4c589059d692eebcf35f69789d70c3`, shapes `5835816169bdb7fea41d483a307c299ef816d7d8af9f3fe99fb0dda630c4676a`, and routing `3db2fe0942a1eb8e390235449596fc9faf2cdb606beb6b891f453e0fe8eab4dd`.

The static increase over Last-1 is 1.68 GiB from weights, gradients, optimizer, temporary and DDP allowances. Activation peak remains unmeasured. The first 64 actual updates report memory and throughput, eligibility, output gradients and real module updates. Connected zero gradients, unchanged sampled values and low reserved memory headroom are diagnostic. Full-state save and scheduler ordering are CPU fixture checks. Resume is rejected until independently qualified.

## Converter source and terminal labels

Use the supplied `portable_converter` directory. It contains the original archive, the six internally checksummed files, their verified listing, the byte-pinned documentary source and the reviewed policy with real line citations. The archive SHA256 is `809bb4c075936672c3fb199febd8acd74339b7c739d7e616dbb56bc048a3e4c5`. It is a checksum-pinned workstation export with matching listed Git blobs of commit `29776c5ddd4cf1e7d575612443e416d5e56d5b9d`. The optional `export-converter --repo PATH --output PATH` command still supports verification using raw Git commit and tree objects.

The converter sources establish J1–J6 in rad and rad/s from the same selected RobotStateRt as TCP, and identity pass-through of an action targeting the immediately next original reference for every row. The timing policy is `documented_nominal_diagnostic_only`. The separate handoff has SHA256 `90ed7c3f8bbc8ec691dd55178a604e5782edc42254ab267f718487b3ba2336a7` and supplies 33.300781 ms as the effective nominal timebase. Use it for descriptive qdot residuals on reference-adjacent pairs only. Position supervision requires reference continuity. The local export has no per-frame timestamp candidates.

A gripper label at a gap can supervise its own next original reference from an earlier contiguous anchor. A later exported row across that gap has a different horizon from that anchor and is masked. Where the next original reference is also the next exported observation, the binary target must match that observation. Anchors on the far side of the gap start their own reference grid. Joint endpoints across a gap are masked. All 255 terminal rows have an original binary release value aimed at the next original source reference, so a contiguous window can include terminal gripper with the corresponding joint row masked. Terminal observations are excluded from train anchors. There is no padding supervision, interpolation, joint wrapping or continuity threshold.

## Stage the standalone source

The locally generated artifacts are under `/tmp/xr1-joint-finalize.X7eu2Dur/evidence`. The already packed `source_snapshot.tar.gz`, `SOURCE_IDENTITY.env`, `portable_converter.tar.gz` and `TRANSFER.sha256` are the transfer inputs. Keep their independently retained hashes from `LOCAL_AUDIT_SUMMARY.txt`. The source manifest SHA is in the delivered `SOURCE_IDENTITY.env` because `RUNBOOK.md` is itself included in the hash. To regenerate from the reviewed checkout locally, invoke `/usr/bin/python3 -B xr1/tools/prepare_joint_expanded.py pack-source --output /tmp/xr1_joint_expanded_v2_source` into a fresh directory. The regenerated `SOURCE.sha256` must match the delivered identity.

After transferring the supplied files into the incoming directory below, verify the outer checksums against the independently retained values. Stage to a fresh directory on CLAIX and run both verification commands.

```bash
H=/hpcwork/zk443626/robotics_thesis
IN="$H/incoming/joint_expanded_v2"
W=/home/zk443626/robotics_thesis/worktrees/xr1_joint_observation_relative_muon_expanded_v2
K="$W/xr1/experiments/joint_observation_relative_muon_expanded_v2"
TOOL="$W/xr1/tools/prepare_joint_expanded.py"
(cd "$IN" && sha256sum -c TRANSFER.sha256)
source "$IN/SOURCE_IDENTITY.env"
CONVERTER_SHA256=228c45c153258e9233f6e0d6c325db62c84b082a7d2a608f84dc80ded5698e94
POLICY_SHA256=5ed0819067370a802da580fde40af7aca7152e3020b2ecd29751ed68069ec393
mkdir "$W"
tar -C "$W" -xzf "$IN/source_snapshot.tar.gz"
V="$IN/portable_converter"
mkdir "$V"
tar -C "$V" -xzf "$IN/portable_converter.tar.gz"
source "$K/claix_environment.sh"
"$XR1_PY" -B "$TOOL" verify-snapshot --source-sha256 "$SOURCE_MANIFEST_SHA256"
"$XR1_PY" -B "$TOOL" verify-converter-policy --converter "$V/converter.json" \
  --converter-sha256 "$CONVERTER_SHA256" --policy "$V/joint_policy.json" --policy-sha256 "$POLICY_SHA256"
```

The staged source uses the existing `/home/zk443626/robotics_thesis/configs/xr1_hf_offline.env`, `envs/xr1_fp32`, and `envs/xr1_motion_addons_v1`. Its source manifest covers the staged Python modules, tools, fixtures and selected immutable references. CPU and GPU load the same snapshot directory. Git is optional for using the staged package.

## One CPU allocation

Prepare a new run ID and these isolated roots. Keep the per-run preparation directory absent until the CPU job claims it.

```bash
E=joint_observation_relative_muon_expanded_v2
H=/hpcwork/zk443626/robotics_thesis
ID=joint-v2-001
P="$H/preparations/$E/$ID"
R="$H/runs/$E/$ID"
L="$H/preparations/$E/slurm"
mkdir -p "$H/preparations/$E" "$H/runs/$E" "$L"
CPU_ID=$(sbatch --parsable --output="$L/cpu-%j.out" --error="$L/cpu-%j.err" \
  "$K/prepare_joint_cpu.sbatch" "$P" "$SOURCE_MANIFEST_SHA256" \
  "$V/converter.json" "$CONVERTER_SHA256" "$V/joint_policy.json" "$POLICY_SHA256")
```

The CPU allocation reads the canonical `/hpcwork/zk443626/robotics_thesis/transfer/xr1_claix_transfer_v1/dataset_v2/splits/train` and existing `cache/frames_zip/v1`. It checks actual train bytes and metadata, does a bounded real four-worker batch plus terminal/release/anomaly fixtures, and verifies the released SHA, offline processor files, real framework fixture, exact meta inventory, ordered pinned Muon slots and checkpoint disk capacity. It records the reconstructed epoch-zero position permutation and scheduled global index checksums. Its source, base model, train allowlist, converter, policy, stats, effective config, exact schedule and approved-replacement identities are bound into the receipt. Historical Muon48's effective async flag is informational. Live CLAIX cache, disk, model registry, optimizer and framework checks are pending this allocation. The laptop survey publishes no CPU receipt.

Reports in `$P` include `audit.json`, `anomalies.json`, `episodes.json`, `statistics.json`, `train_inventory.json`, `train_cache.json`, `policy_inventories.json`, `optimizer_contract.json`, `qualification.json[.sha256]` and the three `tests_*.log` files. The audit reports observed dimensions, actual index mismatches, release and terminal rows, q/qdot/TCP context and exact per-episode quantiles. It masks suspect joint transitions and all joint endpoints crossing them, preserves independently valid gripper labels, and retains stationary and post-release segments.

Per-cell statistics are float64 population moments and exact valid-only quantiles over each naturally eligible nonterminal anchor once. A temporary disk-backed array fits in under 0.5 GB. Denominators, quantiles, outer-IQR counts, near-zero scales and flagged cells are in `statistics.json`. Near-zero describes saved std at or below epsilon. Constants with stable normalized values can qualify. Zero-count supervised cells, nonfinite normalization and nonconstant scale underflow block finalization. q01/q99 retain their original array hashes. The gripper is fit on this valid-only population because equivalence to the historical stats population has not been established. Inactive channels have zero mean, scale and supervision.

## Schedule review and the single H100 run

The exact original array is `$H/runs/xr1_motion_muon_l1_20261119_161501/schedules/natural/sample_global_indices.npy` with SHA256 `6f76453e8f92443532cdd4c3c082409aea1144c7900b1c66df54a5caa89e0a79`. Its manifest is `e991a00f1f9b94e57ed4fbc3fec7735c88732f44589ba481feba62c9961f6c66`. The 811,173 natural and 115,881 draws each for translation, rotation and quiet use historical TCP-defined strata. The proposal derives route identities from the exact original reconstruction against the original bytes. If replay or either historical hash differs, preparation stops before producing a candidate.

The source-reviewed local survey verified 255 TRAIN JSON hashes, all 289,703 source/target pairs and binary labels, and 289,448 possible nonterminal anchors. It found 33 reference gaps including all 27 original nonterminal XYZ anomalies. The result has 289,415 eligible natural anchors, 80 original anomaly-anchor draws, 2,743 anomaly-affected draws and 97 unusable draws. The local candidate changes exactly 94 natural and three rotation draws. The other 1,158,719 draw positions retain their original indices and order. The candidate SHA256 is `4f34a6d6ea020af745ea37d29d96a80bacc704e513631f46687831c32f0ce96f`. Review the later CPU-qualified audit and the proposed per-draw changes for the approval decision.

With zero unusable anchors the canonical array finalizes automatically. With a proposal the CPU job writes `candidate_indices.npy`, `historical_route_ids.npy`, `schedule_proposal.json` and the qualification sidecar, then exits 3 so it cannot satisfy an `afterok` dependency. Review the per-draw list and anomaly decisions. Create the pending review template, then set `decision` to `approved` and add a real reason only after approving the exact hash. Finalization checks the immutable audit and reuses the bounded loader and framework results without a second CPU allocation.

```bash
TOOL="$W/xr1/tools/prepare_joint_expanded.py"
REVIEW="$H/preparations/$E/schedule_review-$ID.json"
sacct -X -j "$CPU_ID" -n -o JobID,State,ExitCode
(cd "$P" && sha256sum -c qualification.json.sha256)
"$XR1_PY" -B "$TOOL" schedule-review-template --preparation "$P" --output "$REVIEW"
# Run the next commands after the approved decision and reason have been recorded in REVIEW.
REVIEW_SHA256=$(sha256sum "$REVIEW" | cut -d' ' -f1)
"$XR1_PY" -B "$TOOL" finalize --output "$P" --source-sha256 "$SOURCE_MANIFEST_SHA256" \
  --schedule-review "$REVIEW" --schedule-review-sha256 "$REVIEW_SHA256"
```

A successful exact or approved preparation publishes `cpu_receipt.json` and `cpu_receipt.json.sha256`. Validate before submitting the single fresh run.

```bash
"$XR1_PY" -B "$TOOL" validate-only --receipt "$P/cpu_receipt.json"
sbatch --output="$L/train-%j.out" --error="$L/train-%j.err" \
  "$K/train_joint.sbatch" "$P/cpu_receipt.json" "$R"
```

For the exact branch of a successful CPU job, the equivalent dependency option is `--dependency=afterok:$CPU_ID --kill-on-invalid-dep=yes`. The review branch uses the validation and single-submit sequence above. The GPU script uses c23g, one visible H100 and 23:55:00. It runs the startup checks inside the single fresh allocation. It checks prepared provenance, base file identity and small cache sidecars, then enters the full training budget directly. The run writes `final_receipt.json[.sha256]`, selected masters and full optimizer/scheduler/loop/RNG state under `checkpoints/`, and metrics under `metrics/`. Per-tensor hashes bind FP32 checkpoint values. A final receipt can describe a graceful stop below the target. For an offline integrity check after training, add `--checkpoint "$R/checkpoints/<actual-name>.ckpt"` to `validate-only`.

## Offline evaluation

Use `xr1/tools/export_joint_expanded_eval.py --run-root "$R" --output "$H/exports/$E/$ID" joint-XXXXXX.ckpt joint-YYYYYY-graceful.ckpt` against a completed run with two distinct selected checkpoints. Create the export parent beforehand and substitute actual completed checkpoint basenames. Copy the metadata directory and the listed checkpoint files to its `checkpoints/` subdirectory on the workstation. Verify `CHECKPOINTS.sha256` there and keep the source snapshot used for training. The evaluator binds the exported receipts, checkpoint semantics, full selected inventory, five-step architecture and exact state statistics.

```bash
PY=/home/ktt_rc/miniforge3/envs/xr1_inference_py311/bin/python
K=/absolute/staged/joint-v2-source/xr1/experiments/joint_observation_relative_muon_expanded_v2
TRANSFER=/absolute/offline/joint-v2-export
RESULTS=/mnt/robotics_ssd/ktt_rc_robotics_thesis/xr1_offline_evaluation/joint_observation_relative_muon_expanded_v2/results
"$PY" -B "$K/evaluate_joint_expanded.py" prepare "$TRANSFER" val476
"$PY" -B "$K/evaluate_joint_expanded.py" run "$TRANSFER" val476 "$RESULTS/$ID" --gpus 0 1
```

`worker` is internal to the runner. It receives the transfer, `val476` and a checksummed per-device plan. Each worker prepares the frozen windows once, checks token/pixel hashes, records state and paired BF16 noise identities, and switches compatible compact checkpoints. It tests cold A and B against hot A–B–A. Generation uses only observation-side inputs and the same zero-prefix `30×7` active mask across all windows. Target validity participates only in reporting. Saved predictions and all per-window checksums remain under the dedicated results root, with `comparison.json` and `evaluation_receipt.json` and sidecars. Reports give direct per-joint rad/deg errors and stationary q-copy errors on joint-valid and common valid rows, endpoints H3/5/6/8/30 and labeled nominal derivative estimates on continuous rows. Cross-representation normalized MAEs have different units/statistics. This process uses saved historical VAL476 identities and targets and runs only the new checkpoints. Workstation parity remains pending.

Optional CPU-only FK uses `xr1/tools/evaluate_joint_expanded_fk.py --results <one completed candidate directory> --val <frozen workstation val> --calibration <reviewed calibration JSON> --calibration-sha256 <SHA> --qualification <reviewed measured-q FK receipt> --qualification-sha256 <SHA> --output <new report.json>`. It verifies the real M1013 model, joint conventions, TCP transform and measured-q qualification to their checksums and tolerances, then computes pose errors at joint-valid common endpoints. The calibration evidence is pending. Calibrated FK and workstation parity are independent of fresh training.

## Local verification commands

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B xr1/tests/run_joint_relative_cpu_tests.py --suite numpy
CUDA_VISIBLE_DEVICES='' /home/horus/anaconda3/envs/forcevla_thesis_env/bin/python -B \
  xr1/tests/run_joint_relative_cpu_tests.py --suite torch
CUDA_VISIBLE_DEVICES='' /home/horus/anaconda3/envs/forcevla_thesis_env/bin/python -B \
  xr1/tests/run_joint_relative_cpu_tests.py --suite framework
/usr/bin/python3 -B xr1/tools/prepare_doosan_joint_relative.py verify-source \
  --base-commit 3803b1f5211c3257ad691d79c11f57f39f6cf15f \
  --evidence /home/horus/robotics_thesis/xr1_claix/logs/joint_action/20261211_jaipJC0s/evidence
```

The local survey runs with NumPy and no cluster or full framework. For an exact repeat, use a fresh output directory and the original sampler and state configuration. The delivered `local_inputs` directory mirrors the hash-verified laptop inputs.

```bash
A=/tmp/xr1-joint-finalize.X7eu2Dur/evidence
V="$A/portable_converter"
T=/home/horus/robotics_thesis/dataset/xr1_claix_transfer_v1/dataset_v2/splits/train
S=/tmp/xr1-schedule.8LG6NV/reproduced/natural
I=/home/horus/robotics_thesis/xr1_claix/evidence/motion_focus_v1/job1_5614826/checkpoint_transfer/config/resolved_compact_config.json
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -B xr1/tools/prepare_joint_expanded.py survey \
  --train "$T" --schedule "$S" --state-config "$I" --output /tmp/joint-v2-source-reviewed-survey \
  --converter "$V/converter.json" --converter-sha256 228c45c153258e9233f6e0d6c325db62c84b082a7d2a608f84dc80ded5698e94 \
  --policy "$V/joint_policy.json" --policy-sha256 5ed0819067370a802da580fde40af7aca7152e3020b2ecd29751ed68069ec393
```

If the original scratch directory has disappeared, use `S="$A/local_inputs/natural"`. The historical builder can also reproduce it with `/usr/bin/python3 -B xr1/experiments/longrun_motion_lr_v1/build_motiononly_schedule.py --source-manifest xr1/experiments/motion_focus_v1/motion_focus_manifest.json --train "$T" --out /tmp/joint-v2-original-replay`, then use `S=/tmp/joint-v2-original-replay/natural`. The survey checks the inherited config SHA256 `8f7bedb153ce13058a329bf7c2562ef21ee62234d83225354d6e5491bd42092d` and the original schedule/manifest hashes before it publishes results. Use `I="$A/local_inputs/resolved_compact_config.json"` if the original config copy is unavailable.
