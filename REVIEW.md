# Joint12k matched 20k continuation review

Both variants in `joint_observation_relative_fk_from12k_v1` start from the released XR-1 base and the exact 75 selected Joint12k FP32 masters (245,234,944 parameters). Each targets 20,000 local optimizer updates and ends at parent-equivalent update 32,000. Both start with fresh optimizer state. The independent shared CLAIX CPU job must complete and finalize both receipts before the reviewed submission command can launch the two independently scheduled H100 jobs.

| Run | Objective | Allocation | Training cutoff |
| --- | --- | --- | --- |
| `joint-control-001` | `matched_no_fk` | 11:30:00 (41,400 s) | 11:10:00 (40,200 s) |
| `joint-fk-001` | `balanced_cartesian_fk` | 13:00:00 (46,800 s) | 12:40:00 (45,600 s) |

Each wrapper requests one H100 on `c23g`, account `thes2452`, 12 CPUs, 96G host memory and `B:USR1@1200`. The final 1,200 seconds are reserved for checkpoint and evidence export. At the historical 0.608 updates/s, 20,000 updates would take about 9 h 8 min before startup and incremental checkpoint overhead. The required rates before startup are approximately 0.498 and 0.439 updates/s. The FK runtime cost is unmeasured.

## Parent identity and sampling

The worktree baseline is `472aea25c413a8bc64223565616c85a7eb04c7f7`. The original `SOURCE.sha256` hashes to `5dd0917d8d824a3f61f9d0bb89a34c6719fa0e9129d4d042985add6d5668f723` and stays in the source package as parent provenance. The previous child manifest is preserved in the implementation backup at digest `26c03baf58e6d1ea30ae1a3b6af3cafbf7b406575e256a4b111159283b3be81d`. The amended source has its own `SOURCE.child.sha256`. Qualification invokes the untouched parent validator and verifies the live base and Joint12k bytes before training.

The full parent schedule has 1,158,816 positions. Its candidate file hash remains `4f34a6d6ea020af745ea37d29d96a80bacc704e513631f46687831c32f0ce96f`. The seed-42 epoch-zero permutation produces `A[P[288000:768000]]`. The loader emits 480,000 draws in 20,000 batches. Reproduction used the checksum-verified independent CPU archive and the original train episode inventory. The first 288,000 draws match the previous segment across all six columns and reproduce its serialized file hash.

| Extended segment identity | SHA256 |
| --- | --- |
| Permutation positions within the segment | `bc2ff052c0a3a9eb35915f716845dd5b091be4bf7e2a362e1f549f50965de259` |
| Global anchors within the segment | `8f9ac26ef7c654e12ba57fea86f398c8610a36e8ca7df8ba13a8f6a98851006f` |
| Six-column draw array, little-endian int64 | `da4c971bf8cd56c1bdad2816c2e69ecd52e2d06c143943d721678d9051103abb` |
| Serialized `segment_draws.npy` | `83852dc293df68c6265af7e5d37581bc982319ccf64b51e4d27f5d7045d4173c` |

All ten blocks cover all 255 train episodes and 22 task groups. Route labels are in parent order. The first and last columns below give the candidate position and global anchor. Full episode paths, frame indices, task names and route/replacement identities are recorded in the handoff log and generated `segment.json`.

| Local block ends | Natural | Translation | Rotation | Quiet | Replacements | First position / anchor | Last position / anchor |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2,000 | 33,779 | 4,735 | 4,724 | 4,762 | 4 | 652315 / 108214 | 612655 / 281454 |
| 4,000 | 33,514 | 4,811 | 4,832 | 4,843 | 1 | 925784 / 95052 | 425646 / 163087 |
| 6,000 | 33,750 | 4,670 | 4,682 | 4,898 | 2 | 137689 / 253189 | 255747 / 23263 |
| 8,000 | 33,555 | 4,644 | 4,921 | 4,880 | 2 | 1041079 / 281792 | 331781 / 252150 |
| 10,000 | 33,518 | 4,742 | 4,897 | 4,843 | 6 | 361258 / 261467 | 1109107 / 113875 |
| 12,000 | 33,598 | 4,821 | 4,829 | 4,752 | 2 | 1064165 / 125945 | 275311 / 211627 |
| 14,000 | 33,506 | 4,972 | 4,765 | 4,757 | 6 | 634355 / 43509 | 645172 / 153495 |
| 16,000 | 33,591 | 4,881 | 4,721 | 4,807 | 6 | 732531 / 267634 | 900232 / 146184 |
| 18,000 | 33,495 | 4,795 | 4,958 | 4,752 | 4 | 338807 / 130433 | 399977 / 84636 |
| 20,000 | 33,531 | 4,862 | 4,907 | 4,700 | 5 | 413715 / 258248 | 423121 / 121152 |

The common training path retains batch24, repeat four, two cameras, BF16 model execution, original observation-relative actions, original normalization and validity masks, and the five-step horizon-30 inference pipeline. Both variants use the model seed `2026121301 + 997 * local_step + rank`, 250-update warmup, cosine multiplier ending at 0.25, Muon peak 2.5e-5 and AdamW peak 7.5e-6. Checkpoints are written every 2,000 local updates. The final optimizer scheduler rates are 6.25e-6 and 1.875e-6.

## Cartesian objective and CPU qualification

The dataset passes raw FP64 observed joints and H3/H5/H8 deltas through the collator, and the continuation model removes those inputs before the original BF16 wrapper. The active branch uses the parent's repeat order, reconstructs clean normalized actions in FP32, and converts them with the original row statistics and FP32 epsilon. FP64 FK acts on observed joints plus the predicted displacement. The loss combines robust XYZ and SO(3) chordal terms with equal weights, sanitizes excluded values before FK, and requires a contiguous six-joint validity prefix. The joint endpoint coefficient is fixed at 0.1. The control retains the original optimized scalar. Both variants share the training seed and replay segment.

The fixed chain retains the URDF's original translations and local positive Z axes, with recorded rounding corrections for quarter turns. Train-only evidence reproduces the fixed `tool0` transform with 142 mm translation and the reviewed rotation. The archived FK maxima were approximately 0.000095 mm and 0.0000213° across 8,160 train samples, and 0.000090 mm and 0.0000220° across 1,088 validation samples. The numeric registered tool setting and physical metrology remain unverified.

Train-population scale estimates include stationary anchors and use the per-horizon 75th-percentile displacement and chordal angle. The CPU job fixes the FK maximum using `min(0.1, 0.1/max(r))` from the actual warm-start batch, small and large residual probes, and a stationary train fixture. On H100, the coefficient ramps over 1,000 updates. Scheduled diagnostics warn above a 0.20 projected output-gradient ratio and fail above 0.25 before the update.

The proposed shared CPU job requests 16 CPUs, 192G host memory and 04:00:00 on `c23ms`. It scans the qualified population, verifies the extended replay, prepares the real batch24 and builds the released model once. Each variant must execute a full-weight CPU Lightning optimizer step with all 75 FP32 gradients, a fresh pinned Muon/AdamW optimizer, unchanged frozen weights and a compact checkpoint validation. The first optimizer is released before the second variant. The job reports stage, required capability, exception and peak RSS. The same source invokes both real framework suites and writes two finalized receipts after common qualification succeeds.

The laptop passed a small CPU BF16 SDPA backward and FP32 FFT probe. The next probe hit `ModuleNotFoundError: mmengine` at the production Qwen import. Liger RMSNorm and rotary are called directly by the released Qwen path. The earlier staged gate attempted to probe the CUDA-oriented operators on CPU. The recovery amendment below explicitly qualifies CPU reference operators instead; full-weight CPU activation memory, attention memory and optimizer execution remain unverified. CUDA Liger is not qualified by the CPU job.

## VAL476 and evidence

The continuation supervisor and both active workers check physical RTX A5000 UUIDs and the default 16,384 MiB free startup threshold. The workers verify CUDA logical device 0 matches their assigned UUID. Sunshine, GNOME and other GPU processes are logged as informational. Runtime guards preserve the zero-MiB minimum used after loading. Both workers prepare observations once and report progress in one terminal with separate durable logs. Ctrl+C targets only the launched workers.

Each active worker evaluates six frozen windows with the old token, pixel, action and noise identities through the actual five-step inference pipeline. The worker compares complete prediction bytes for cold A and B against persistent A/B/A output and verifies every selected master on restore. Parity uses one checkpoint from each variant when both are available. Audited checkpoint results can be reused after digest, campaign and worker parity verification. Partial attempts retain their own paths. Finalization collects verified checkpoint audits, runs the CPU report and automatically exports a ZIP and SHA256 sidecar. Completed inference also supports CPU-only recovery after a report or archive error.

A full 20-checkpoint evaluation produces 9,520 VAL476 predictions. Archived Joint16k, Joint20k, Joint24k, Joint28k and Joint32k support equal-exposure comparisons at +4k, +8k, +12k, +16k and +20k. The report retains Joint12k, Muon48 and all twelve saved historical joint candidates. Historical prediction identities were verified from their archive. Expanded TCP results require actual saved evidence. The report uses common contiguous validity through each horizon, measured endpoint TCP, paired episode bootstrap, quiet and square-peg strata, gripper metrics, and the held-within-5-mm pre-release TCP proxy.

## Local verification and outstanding evidence

| Check | Local result |
| --- | --- |
| Child NumPy and Torch | 23 and 7 passed |
| Parent NumPy and Torch | 12 and 6 passed |
| Legacy system NumPy | 26 passed, including 14 pytest cases |
| Legacy I/O and targeted regression suites | 38 passed with documented I/O framework stubs, and 30 targeted checks passed |
| Archived handoff | Extended sampler and prefix verified, sampled FK reproduced, all twelve historical VAL476 identities verified |
| Real parent and child framework suites | Blocked by missing `lightning`, `mmengine`, `liger_kernel` and `pytorch_optimizer` |
| Broad legacy CLAIX suite | Blocked by missing `lightning` |
| Legacy experimental launch suite | Blocked by absent `scripts/claix_b24_launch.py` |

Production CPU qualification, H100 throughput and training telemetry, and real dual-GPU prediction parity and measured-Cartesian results await their respective runtimes and assets. The laptop has neither the released weights nor the Joint12k checkpoint bytes. See the [runbook](RUNBOOK.md) for staging and recovery commands and the [test inventory](implementation_evidence/test_inventory.json) for local evidence.

## CPU qualification recovery after job 6528827

The archived failure is `ModuleNotFoundError: scipy` before model/kernel qualification. FK provenance now uses the existing NumPy rotation-vector implementation, fixed-axis URDF XYZ rotations and the SO(3) chordal mean via SVD. No dependency is installed into the shared environment. The full-weight independent CPU gate uses explicit CPU-only Torch reference RMSNorm/RoPE operators in its own process. It still checks real batch24 inputs, the actual warm start, both full-model objectives, finite gradients and fresh optimizer steps. This is not qualification of the original Liger CUDA kernels or bitwise CPU/GPU parity; the H100 jobs use the untouched original Qwen/Liger module and first64 real-training telemetry. The CPU operator backend evidence is mandatory and hash-bound. Original GPU architecture, learning rates, sampler, precision and walltimes are unchanged.

## CPU qualification recovery after job 6529186

Job 6529186 passed dependency and CPU reference probes, parent checkpoint validation, the 480,000-draw segment and full measured-pose qualification. It failed before batch packing because config_for_variant replaced the inherited dataset's population horizon (48,284) with the local Trainer horizon (20,000). The dataset uses max_steps * batch * world size to construct its full schedule table. Preserve 48,284 in data.params.max_steps; limit only the Trainer and bounded sampler to 20,000. The original 1,158,816-position table and seed-42 permutation remain unchanged. The production gate now records and validates both lengths, and the framework constructor regression is run before the full-weight model. Scalar parity compares the same grad/autocast path and immediately detaches the reference outputs. No GPU objective, weights, recipes' numerical settings, or walltimes are changed.

## Bounded full-weight CPU recovery

Job 6529288 died from cgroup OOM during the first full-model batch24 autograd forward (201322312 KiB MaxRSS), not a Python assertion. The CPU qualification now checks real batch24 packing and exact parent payload, the whole 480k sampler, all measured FK poses, batch24/repeat4 output-gradient perturbations, and a real full-weight one-sample CPU path for both optimizers and losses. The receipt explicitly distinguishes packed batch24 from the full-model probe batch1 and requires a real batch24 GPU first-update gate. No production batch, model architecture, objective, optimizer, H100 job duration, inference contract or robot controller was changed. Do not interpret CPU success as CUDA parity or full-model batch24 completion.
