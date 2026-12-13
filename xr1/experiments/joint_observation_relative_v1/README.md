# Joint observation-relative XR-1

`joint_observation_relative_v1` trains six measured joint deltas in J1–J6 radians. At horizon row `j`, the target is `q[t+j+1] - q[t]`. Decode each row by adding the raw observed `q[t]` to its denormalized delta. Channel 6 retains the verified next-observation binary gripper target. The experiment retains the original force-free 60D state, including joint and TCP values, and the original two-camera preprocessing. It has a dedicated dataset, data module, model registration, runner and checkpoint dispatch.

The implementation is uncommitted on `thesis/xr1-joint-observation-relative-v1`, based on `3803b1f5211c3257ad691d79c11f57f39f6cf15f`. The experiment contract records the user-supplied Astra plan digest. The archived job effective config is the configuration input. Its hash, the archived recipe, train episode manifest, boundary CSV and frozen schedule hashes are pinned in the code and recorded in receipts. The archived launcher’s schedule comment and its embedded older source SHA are historical metadata.

## Local checks

Run from the source checkout with the laptop’s `/usr/bin/python3`. These commands use archived metadata and synthetic fixtures.

```bash
E=/home/horus/robotics_thesis/xr1_claix/logs/joint_action/20261211_jaipJC0s/evidence
/usr/bin/python3 -B xr1/tools/prepare_doosan_joint_relative.py verify-source \
  --base-commit 3803b1f5211c3257ad691d79c11f57f39f6cf15f --evidence "$E"
/usr/bin/python3 -B xr1/tests/run_joint_relative_cpu_tests.py --suite numpy
PYTHONPATH=xr1 /usr/bin/python3 -B -m unittest discover -s xr1/tests -p test_doosan_motion_focus.py
bash -n xr1/experiments/joint_observation_relative_v1/prepare_joint_cpu.sbatch
bash -n xr1/experiments/joint_observation_relative_v1/train_joint.sbatch
bash -n xr1/experiments/joint_observation_relative_v1/claix_environment.sh
git diff --check
```

Source verification matched 32 archived evidence files and 15 archived Git blobs, all 255 archived episode boundaries, 275,327 natural candidates, 271,925 unique scheduled anchors, and 1,158,816 scheduled draws. The 27 historical anomalies cover 71 anchor draws and 2,630 draws from 752 distinct anchors. Actual joint supervision counts and the 27 row-level decisions require the train audit. The 14 NumPy/source fixtures and three original motion-focus tests passed. The framework suite exits with status 2 in the laptop interpreter because Torch, torchvision, Transformers, Lightning, MMEngine, Liger and pytorch-optimizer are absent. It prints its pending modules. The baseline motion-loss test now expects suffix-relative weights. The legacy CPU test harness supplies the motion-loss helpers to its existing extracted-method fixture.

The CLAIX framework command runs `test_doosan_joint_framework`, `test_doosan_contract`, `test_doosan_dataset`, `test_doosan_datamodule`, `test_doosan_motion_focus`, `test_doosan_motion_loss`, `test_claix_collate`, `test_claix_replay`, `test_claix_checkpoint` and `test_doosan_io_cache`. The joint framework cases cover dataset/collator state, images and horizon tokens, real worker ordering, shared forward and gradients, strict FFT eligibility, the inherited runner seed site, and pinned Muon/fallback checkpoint state.

## Train audit and normalization

Prepare a reviewed policy JSON and its independently approved SHA256 before the CPU allocation. The policy is an input to the audit. Review evidence is attached by relative path and SHA256, and checked before any train JSON opens.

- Set `schema` to `doosan_joint_validity_v1`, `converter_commit` to `29776c5ddd4cf1e7d575612443e416d5e56d5b9d`, `train_manifest_sha256` to `ebd76174367d626be0200bb7c71e04620cfa4a196c1a5f32ec29123bdc77140d`, and `controller_alignment` to `same_record_q_qdot_tcp_in_source_order`. Declare `joint_order` as J1 through J6, `joint_unit` as `rad`, `joint_velocity_unit` as `rad/s` and `nominal_period_seconds` as `0.033300781`. The handoff identifies these conventions. The available local converter Git repository lacks that exact commit, so the real converter and timing review is pending.
- Use `provenance` entries named `converter`, `controller_timing`, `joint_continuity_policy` and `tcp_residual_policy` with `path` and `sha256`. Review the actual conversion and controller evidence for order, units, nominal sampling and synchronized record use. Provide finite positive `max_step_delta_rad`, `tcp_label_xyz_residual_m` and `tcp_label_rotation_residual_rad` from that review. The step test identifies discontinuity candidates. Physical-limit qualification is unavailable.
- Use `timing.kind=verified_nominal_only` for JSON without qualified actual timestamps. A scalar episode `time` is reported as such. Timestamp-dependent residuals and derivative qualification remain unavailable in that mode. With `controller_per_frame_seconds`, provide the actual dotted `timestamp_key`, `max_gap_seconds`, `qdot_residual_rad_s`, and additional hash-bound `timestamp_policy` and `qdot_residual_policy` provenance. Use `controller_record_index_key` and `controller_record_index_stride` when the converter exports qualified record identities. Actual residuals compare adjacent finite-difference velocity against the mean of endpoint qdot. A satisfactory qdot residual alone cannot confirm calibration or resolve a historical anomaly.
- For each reviewed historical finding, record `relative_episode`, original zero-based `frame`, `classification` (`tcp_label_only` or `joint_issue`), `basis`, `reason`, `path`, and `sha256`. Accepted bases are `independent_controller_record_alignment_review`, `calibrated_fk_and_record_review`, and `converter_label_corruption_review`. A TCP-label-only disposition additionally requires measured adjacent TCP disagreement and valid adjacent joint checks. Records without sufficient evidence remain unresolved. The historical mismatch scalar is an episode maximum and is recorded separately from row residuals.
- Supply `normalization_gate` with a reviewed `max_abs_normalized`, `path` and `sha256`. The audit stores every active cell’s exact-quantile report, valid population count, zero-count or zero-variance finding, and denominator `float32(std) + 1e-6`. The report also counts normalized values above absolute 8, a descriptive threshold. A near-zero saved scale at or below epsilon requires a separate approval bound to the exact statistics file and affected cells. The gate rejects nonfinite values and values exceeding the reviewed maximum without changing the normalization distribution.

The audit reads the 255 hash-allowlisted episode JSON files under the explicit `train` root. It stores original-length state, joint-transition and gripper masks, segment IDs, reason flags and episode diagnostics. The first unresolved transition ends motion supervision for that anchor. Independent gripper supervision remains subject to next-state verification and the original retained horizon. Any unusable scheduled draw produces a nonzero audit exit, its original position and identity in the audit, and a separate unapproved rescheduling proposal. An alternative needs independent review and its own representation experiment identity and sampling hashes.

Statistics use each eligible natural anchor once, with valid-only float64 population moments and exact, column-wise quantiles over bounded episode/chunk output. The scratch matrix is about 463 MB and is removed after statistics. The four arrays are little-endian contiguous float32 and have separate array-content and NPY file digests. The original TCP effective-config file and canonical q01/q99 hashes remain the state provenance. Gripper statistics use the historical column only when every retained target and supervision mask matches. Changing the mask triggers valid-only gripper recomputation. Invalid and padded positions are stored as neutral zero after normalization.

A permitted near-zero review uses schema `xr1_joint_near_zero_scale_review_v1`, `stats_sha256`, `decision=approved`, exact ordered `affected_cells` as zero-based `[row, channel]` pairs, and a reason. Set `XR1_JOINT_SCALE_REVIEW` and `XR1_JOINT_SCALE_REVIEW_SHA256` for the loader, preflight and training. A missing reviewed bound or a pathological normalized distribution still blocks launch. Continue from the existing artifacts after review with `verify-schedule`, `check-loader` and `--validate-only`, keeping the audit and normalization files intact.

## Later CLAIX CPU allocation

After independent diff review, make the approved implementation available in a fresh CLAIX checkout as a reviewed descendant commit. The launcher binds training to that commit and its actual source files. Generate the canonical source manifest using the following command and approve the printed digest independently.

```bash
XR1_PYTHON=/home/zk443626/robotics_thesis/envs/xr1_fp32/bin/python
"$XR1_PYTHON" -B xr1/tools/prepare_doosan_joint_relative.py source-manifest \
  --output /path/to/isolated/source.json
```

From that checkout, set these bindings to existing reviewed inputs and fresh outputs. The historical CLAIX interpreter, train root, cache and optimizer add-on defaults come from the archived launch evidence. Use the existing offline HuggingFace configuration in the allocation.

```bash
export XR1_REFERENCE_EVIDENCE=/path/to/verified/job6271818/evidence
export XR1_JOINT_POLICY=/path/to/reviewed/policy.json
export XR1_JOINT_POLICY_SHA256=REPLACE_WITH_APPROVED_POLICY_SHA256
export XR1_APPROVED_SOURCE_MANIFEST_SHA256=REPLACE_WITH_APPROVED_SOURCE_MANIFEST_SHA256
export XR1_NEW_AUDIT_DIR=/path/to/new/joint-audit
export XR1_FRAMEWORK_RECEIPT=/path/to/new/joint-framework.json
export XR1_NEW_RUN_ROOT=/path/to/new/joint-run
export XR1_HF_OFFLINE_ENV=/home/zk443626/robotics_thesis/configs/xr1_hf_offline.env
bash xr1/experiments/joint_observation_relative_v1/prepare_joint_cpu.sbatch
```

Inside the one CPU allocation, the script executes the following after setting the verified environment. It probes the actual pinned Muon and AdamW fallback with real CPU updates. The real loader gate reads two batches each with zero and four workers, uses the real tokenizer and ZIP/PNG cache pipeline, and checks permutation, replay offset, tensor hashes, camera count, token positions, and no sample dropping. Fixture processor/backbone tests are separate from that real loader gate.

```bash
prep=xr1/tools/prepare_doosan_joint_relative.py
"$XR1_PYTHON" -B xr1/tests/run_joint_relative_cpu_tests.py --suite framework \
  --receipt "$XR1_FRAMEWORK_RECEIPT"
"$XR1_PYTHON" -B "$prep" audit --train-root "$XR1_TRAIN_ROOT" \
  --reference-evidence "$XR1_REFERENCE_EVIDENCE" --output "$XR1_NEW_AUDIT_DIR"
"$XR1_PYTHON" -B "$prep" stats --audit "$XR1_NEW_AUDIT_DIR" --population natural-retained-eligible
"$XR1_PYTHON" -B "$prep" verify-schedule --audit "$XR1_NEW_AUDIT_DIR" --require-exact-job6271818
"$XR1_PYTHON" -B "$prep" check-loader --audit "$XR1_NEW_AUDIT_DIR" --workers 0 4
"$XR1_PYTHON" -B xr1/tools/run_joint_relative_longrun.py --validate-only --run-root "$XR1_NEW_RUN_ROOT"
```

## Later H100 allocation

Review all CPU artifacts, including the exact-schedule result, the build environment and the approved CPU preflight digest. With further authorization, run `bash xr1/experiments/joint_observation_relative_v1/train_joint.sbatch` inside the single allocated H100 job using the same bindings and `XR1_JOINT_PREFLIGHT_SHA256`. The fresh run keeps 48,284 updates, batch 24, four workers, ordered prefetch 2, five generation steps, training repeat 4, Last-1 FP32 trainables with BF16 frozen weights, hybrid Muon, the original LR schedule, and the original four loss coefficients. The callback seeds `202612060000 + step`. The runner then seeds `900100 + 997*step + rank`, which controls proposed prefixes. Sampling follows shuffled epoch-zero `DistributedSampler(seed=42)` over frozen schedule positions.

The first 64 real updates must exercise both effective prefix modes, change a selected parameter, and produce finite gradients/losses and verified frequency coverage. Joint validity changes how losses see masked targets. FFTs operate on whole valid motion-channel suffixes, with weights from those sequences only. Training logs all four losses, effective prefixes, frequency counts and contribution. Every 2,000 updates and at graceful termination the runner saves selected FP32 masters with full optimizer, scheduler, loop and cursor state. Each checkpoint receives a separate semantic dispatch receipt. Check job completion using Slurm accounting, for example `sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed`, and match the job ID and step to `final_training_receipt.json`. A graceful early stop records the last step and returns a nonzero status.

Resume is pending qualification. The new dispatch rejects semantic mismatch before invoking the existing TCP loader. Direct calls into a tensor loader or the generic deployment loader can bypass dispatch. Joint artifacts live only in their distinct experiment/run roots.

## Workstation evaluation and FK

The actual VAL476 selection bytes, historical evaluator, stored predictions, input fingerprints and calibrated M1013 assets were unavailable locally. `evaluate_joint_relative.py --kit-manifest ... --kit-sha256 ...` verifies an independently reviewed workstation export bound to the actual historical kit and selection SHA `90d90e94c370990a874dd51becf6cd1c9c8e9fb31efa608b4f1612bb6595ac96`. The workstation adapter and generation input construction still require inspection. The tool gates historical/candidate token, pixel, state, processor, camera, window and noise parity, zero prefix, and full seven-channel generation masking. Future-derived generation inputs or a parity mismatch block the paired comparison. The target side independently enumerates future measured q and next gripper observations after generation. The exported joint prediction grid must be decoded in physical units.

`qualify_doosan_fk.py --help` defines the calibration and synchronized measurement inputs. It requires independently approved model/order/sign/zero conventions, base and tool transforms, and predeclared translation and orientation tolerances. `compare_joint_tcp_saved.py --help` requires the separate passing FK receipt and the matching workstation kit. Both candidates score against the same measured endpoints. Legacy TCP endpoints require every contributing increment and use left composition in SO(3). The comparison also reports legacy-target-to-measurement residuals. Joint-space results, stationary baseline, gripper, held-prefix, fixed horizons and paired bootstrap can run without calibrated FK. Derivative metrics require qualified per-frame timing.

Real train data qualification, framework execution on CLAIX, checkpoint restore, H100 training, historical workstation parity and calibrated FK qualification are pending. This change contains no physical motion integration.
