# Fresh XR-1 Muon48 Last2 implementation review

The experiment `xr1_motion_muon_l2_48k_ablation_v1` starts from the released XR-1 base and runs the historical Muon48 TCP recipe for 48,284 cumulative updates. The trainable scope is the original Last2 policy with **79 FP32 tensors and 271,570,944 elements**. The production path uses the existing historical Lightning launcher, optimizer, model, loss, collator and sampler.

## Historical source and effective recipe

- Job 5888912 completed at 48,284 updates in 22:21:55. All twelve files in its historical source manifest matched the isolated checkout at `96b61e5a41298685c4f0bc249658f787aad4a8c4` before editing. The final source check verifies the original bytes with `git show`. The masters, handoff, runbook, audit, experiment contract, submission script, final receipt, archived effective metadata and inherited config were inspected.
- The original Slurm script runs `run_motion_muon_longrun.py` through single-process `torch.distributed.run`. That wrapper derives a profile from `natural_adamw_l1` and applies Hybrid Muon with Muon LR `7.5e-5` and fallback AdamW LR `2e-5`. It reuses the schedule directory named `natural`, which in this allocation holds Job 5834320's 70/10/10/10 motion mixture. The balanced profile from Job 5692780 supplies existing Last2 support and evidence. Its LR and schedule differ from the 48k profile.
- `run_natural_longrun.py` sets 48,284 steps and builds the actual Trainer for one H100. `run_fresh_balanced_campaign.py` removes the inherited optimizer and scheduler, sets the fresh runner and motion weighting, selects the requested Last-N policy, and wires the schedule, deterministic replay, B24 and four ordered workers with prefetch 2. The inherited JSON is retained byte-for-byte as an input to that same builder. The builder's effective Last1 motion digest reproduced job 5888912's `1587c7d02680788130e08c76b6e0da2d29b1aa140f54ed2656fe5bf9a0be05d7`.
- The archived 48,000-step checkpoint records Muon weight decay .01, momentum .95, Nesterov, 5 Newton–Schulz steps, coefficients `[[3.4445,-4.775,2.0315]]`, reset steps `[2]` and `use_adjusted_lr=false`. AdamW uses betas .9/.95 and epsilon 1e-10, with .01 or zero decay by route. The implementation uses historical `pytorch-optimizer==4.1.0` construction and checks actual group settings and state. The first update uses the index-zero multiplier .1, the completed-step scheduler index reaches 1.0 at 500 and the .25 floor at 48,284.
- The released base SHA256 is `94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7`. The source-config raw hash is `8f7bedb153ce13058a329bf7c2562ef21ee62234d83225354d6e5491bd42092d`. Its architecture is synchronous (`async_train=false`), SDPA, with FFN/vision checkpointing disabled, frequency coefficient 1.0 and exclusions 17/18/19. The historical audit did not recover an independent job-time raw resolved config for 5888912. The new run uses the hash-verified input and the actual historical override code.
- Original TCP action semantics, state, normalization, language, image path, auxiliary choice/score losses, and motion masks are inherited through the verified source and inputs. Motion weights remain 2.0 for the first five steps, 1.25 for the next five and .75 for the remaining twenty on the six motion channels. The original action mask and normalization participate at their original call sites. B24, repeat4, clipping norm 1, accumulation1, world1, seed42, selected FP32 masters, frozen BF16, BF16 mixed compute and TF32 disabled remain in force. Inference uses two cameras, zero prefix, horizon30 and five flow-matching steps.
- The frozen schedule contains 1,158,816 entries and has raw SHA256 `6f76453e8f92443532cdd4c3c082409aea1144c7900b1c66df54a5caa89e0a79`. Both allocators copy those bytes from the original allocation path. The historical sampler applies the epoch-zero seed-42 permutation to schedule positions before reading their global frame IDs. The 255 ordered train JSONs, their raw hashes, offsets and 289,703 frame counts produced canonical population SHA256 `623091538722d7184c47426ebeb8b99e4c45a803592dc2d2184cb8b233d23b86`. Explicit release sampling is zero. No geometry audit was rerun.

## Last2 selection and routing

`git show` and `git diff` were used to inspect AdamW Job 5545821 at `51c21a89478b4bf0c5719c66a5e99e17989ed127` and balanced Muon Job 5692780 at `77c491371909831a13c69581da41bca42d856f23`. The former's validator enumerates the six exact block roots and the six approved interfaces. The latter already used `apply_last_n_policy`, `route_last_n`, the pinned Hybrid Muon builder and the `xr1-motion-compact-lightning-v1` partial-state installer. The archived job 5545821 checkpoint independently reported the exact 79 keys and FP32 master count. The archived job 5692780 checkpoint independently matched both new Last2 inventory digests and complete optimizer-slot shapes and dtypes. Neither prior checkpoint supplies training initialization.

The selected model roots are vision blocks 22 and 23, language layers 34 and 35, and DiT layers 34 and 35. The interfaces are `state_projector`, `action_projector`, `action_output_layer`, `t_embedder`, `t_projector` and `sink`. The three choice/score interfaces remain frozen. Their respective losses remain in the upstream gradient path. The December 75-tensor policy was excluded.

| Policy | Total tensors | Elements | Muon tensors / elements | AdamW decay tensors / elements | AdamW no-decay tensors / elements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last1 | 45 | 141,255,168 | 17 / 130,291,712 | 10 / 10,933,248 | 18 / 30,208 |
| Last2 | 79 | 271,570,944 | 34 / 260,583,424 | 10 / 10,933,248 | 35 / 54,272 |

| Policy | Selected keys SHA256 | Routing SHA256 |
| --- | --- | --- |
| Last1 | `b628108cb91afc9eb570235952f9cdf670bdc73f6135e0c146f44f7b69f4a134` | `6d9a2375435b6c7f175cc03dfd6971cb13de081fba2b2c06d830e37457891ecf` |
| Last2 | `9f68925624f3e8d29c50dd271e9e5dd0930bc2789c0d59bfd5a540f08e49c876` | `cac07278f2fb8605def127a1b5d9a63a57b25ca6fabe48e3c5148022d9f86ea6` |

`inventory.json` lists every selected parameter, shape, element count, route and ordered optimizer group. The comparison used the released checkpoint with Torch metadata mapping, original freeze policy and route, independent prefix/shape rules, then the actual saved Last2 checkpoints. The selected-key algorithm hashes sorted names joined with newlines and no trailing newline. The routing algorithm hashes compact JSON of sorted `[name, group, shape]` rows.

## Source and execution changes

- `xr1/tools/run_natural_longrun.py` adds optional Last2 hooks for preflight, a segment stop marker, callbacks, and segment-specific final receipt. With no hooks the historical CLI, marker, checkpoint alias and final receipt retain their original behavior. The new path keeps all numbered and graceful checkpoints and omits the rotating `last.ckpt` alias.
- `xr1/tests/test_claix_replay.py` initializes the missing optional motion-plan attribute in a pre-existing legacy test that constructs the dataset with `__new__`. The production dataset remains byte-identical.
- In this experiment directory, `train.py` attaches the new identity and checks the first 64 actual updates. `checkpoint.py` validates the historical compact and replay payloads plus the added Last2 provenance and RNG. `contract.py`, `inventory.py` and `operations.py` verify inputs, build the independently checked inventory, dispatch and export.
- `qualify.py`, `cpu_fixtures.py` and `cpu_reference.py` implement the independent CPU gate and the laptop regression. `claix_environment.sh`, `prepare_cpu.sbatch` and `train_only.sbatch` pin machine paths and runtime controls.
- `evaluate.py` restores Last2 through the existing partial-state installer, imports the archived VAL476 input, metric and device helpers, and runs persistent workers on the workstation. `evaluator_reference.sha256` pins the helpers and saved observations. Both workers compare cold A and B against persistent A→B→A, verify all restored FP32 masters, and retain the existing TCP metrics.
- `inherited_config.json` and `motion_focus_manifest.json` are exact small historical inputs. `recipe.json`, `inventory.json`, `historical_source.sha256` and `SOURCE.sha256` describe the actual run. The deterministic source manifest covers the entry points, implementation, experiment contracts and historical dependencies. Review and test logs are separate from that runtime hash.

| Identity | SHA256 |
| --- | --- |
| Raw `SOURCE.sha256` bytes | `b1026186900d4807c85b603d1d4c07bed519c2b681dd292905d5e53c4bd1b6b9` |
| Canonical JSON source mapping | `3ba5211ea4a65fc23b4ca4743bfb932eeded2e12d0ba4c24f4cf537028adc97d` |
| Canonical recipe | `7f9566e5b15d802c77186564943630ec6d170fbc506c3713641ddc2543a93114` |
| Raw `recipe.json` bytes | `7c0eeb881e90323232ee7c8a43c3a9ad5b55ab61ca6f6698f5e9401c58872c73` |
| Effective Last2 motion settings | `05f5be00d6b834520b6175fa765937e3ab9bc4105a36da6806feb933d37c0461` |
| Canonical Last2 inventory | `f2c3f91f378b230fe317cd3fc2552815debe4e1db77949bb8ddb838f1193f05f` |

## Laptop testing

The designated Python ran with CUDA hidden. The released 10,226,684,862-byte base and the local frozen schedule matched their pinned hashes. The local historical train split and transferred processor archive were present. The laptop had about 15 GiB RAM and 10 GiB available. The read-only loader worktree site-packages supplied Lightning 2.5.3, MMEngine 0.10.7 and Transformers 4.57.1. Torch was 2.7.1+cu128. The pinned Muon backend, Liger and Decord were absent. The CPU reference definitions permit importing the actual prediction and loss code locally. The archived Job 5692780 FP32 payload was restored into the metadata-derived architecture with only selected tensors materialized.

| Executed check | Exit | Evidence |
| --- | ---: | --- |
| Historical Last2 AdamW checkpoint metadata and keys | 0 | `historical-last2-checkpoint.log` |
| Released-metadata Last1/Last2 freeze, names, shapes, counts, routing and digests | 0 | `laptop-inventory.log` |
| Effective launcher comparison, real loss/mask and auxiliary-gradient fixture, LR anchors, verified schedule offset and frame mapping, numbered and graceful checkpoint fixtures, exact bounded Lightning restart | 0 | `laptop-framework-final.log` |
| Job 5692780 original Hybrid Muon checkpoint and actual FP32 master restore plus complete moment inventory | 0 | `laptop-framework-and-archived-muon.log` |
| 28 existing motion, optimizer, checkpoint and replay tests, including ordered persistent-worker prefetch/restart | 0 | `legacy-unit.log` |
| Current source, original Git source, Python compilation, Bash syntax and whitespace | 0 | `source-and-syntax.log` |
| Evaluator reference imports, VAL476 selection and historical metrics self-test, missing/corrupt receipt rejection | 0 | `eval-reference-and-gate.log` |
| Laptop RAM, capabilities and asset inventory | 0 | `laptop-runtime.log` |
| Attempt to instantiate pinned Last2 Hybrid Muon locally | 1 | `hybrid-laptop-dependency.log` |

Initial fixture runs captured a CPU reference import issue, a true Lightning early-stop epoch issue, a mistyped archive checksum, and the missing legacy test fixture attribute. The import ordering, checkpoint epoch state, archive checksum and legacy fixture were corrected. The original failure logs are included. The final bounded Lightning test runs the historical AdamW-control constructor and compares exact model masters, consumed draws, optimizer state, scheduler state and RNG under interrupted versus uninterrupted execution. The archived Hybrid Muon test exercises actual saved slots and master loads. The laptop ran no model training forward/backward or Muon update on the full release. Real media/processor packing and actual B1 update/replay are deferred because of laptop dependencies, historical resource measurements and the absence of the production ZIP cache.

## CLAIX qualification and continuation

The independent CPU gate follows the successful recovery methodology from jobs 6529451 and 6568691. Slurm recorded 27,685,620 KiB and 21,325,292 KiB batch MaxRSS respectively. Their receipts and CPU preparation scripts show real full-weight B1 backward/optimizer tests and separate B24 packing and objective fixtures. This gate requests 80G on `c23ms`, records process peak RSS and implements the same separation. It hashes the released weights, language, schedule, motion mask manifest, train files and ZIP manifest. It verifies the actual offline processor files and package versions. The B24 batch uses actual historical train samples and the original collator. The separate `[96,30,60]` objective fixture uses the resulting production actions and masks. The real model runs B1 only, with CPU reference RMSNorm/RoPE. It checks all selected gradients, actual auxiliary gradient paths, frozen parameter bytes and the three optimizer groups. It updates step one and checks an uninterrupted second update against the second update after loading the saved FP32 masters, moments, scheduler and RNG. A separate bounded CPU Lightning fixture uses real Hybrid Muon to test the loop and cursor machinery. Success produces the source/recipe/base/schedule/population/inventory-bound CPU receipt required by both the GPU dispatcher and the batch script.

Lightning's graceful `Trainer.fit` exit increments the epoch counter after `should_stop`, even before the frozen data horizon is exhausted. The laptop regression reproduced that behavior and rejected the resulting restart at epoch 1. The Last2 callback reopens epoch zero in the serialized graceful checkpoint after verifying the completed optimizer and batch counters. The existing `RankOffsetSampler` starts at `24 × global_step`, the Loader reports the original epoch budget, and the checkpoint records Python, NumPy, Torch CPU and CUDA RNG state. Restore occurs at train start, after trainer initialization. The historical `LambdaLR` closure retains the original total and its cumulative index, with saved Muon momentum and AdamW moments. Resume uses the latest hash-verified graceful checkpoint. Every 2,000-step numbered checkpoint is retained and verified for coverage. A failed allocation without a graceful receipt needs recovery review.

H100 resource limits, CUDA operator behavior, full-production B24 memory and throughput, and GPU continuation behavior remain to be confirmed in the actual training allocations. The first 64 real updates check finite loss, gradients, masters and optimizer slots and write measured throughput and peak memory. Startup and the first update after a resume recheck the restored state and cursor. The CPU equality checks do not establish bitwise equality across H100 allocations. Workstation RTX A5000 cold/persistent parity and offline predictions remain pending. No new remote qualification, training, export or inference was performed.

## Remaining operational commands

The exact machine setup, path values, Git commands and verification steps are in [RUNBOOK.md](RUNBOOK.md). In that runbook's shell contexts, the dispatch and data handoff commands are:

```bash
# Laptop after review
git commit -m "Add fresh XR-1 Muon48 Last2 ablation"
git push -u origin thesis/xr1-motion-muon-l2-48k-ablation-v1

# CLAIX login
CPU="$(sbatch --parsable --output="$L/cpu-%j.out" --error="$L/cpu-%j.err" "$K/prepare_cpu.sbatch" "$W" "$P" "$REV")"
"$XR1_PY" -B "$K/operations.py" receipt "$P"
J="$("$XR1_PY" -B "$K/operations.py" submit "$P" "$R" fresh)"
squeue --start -j "$J" -o '%.12i %.12T %.19S %.19e %.12M %R'
tail -F "$R/segments/$J/training.log"
J="$("$XR1_PY" -B "$K/operations.py" submit "$P" "$R" resume)"
"$XR1_PY" -B "$K/operations.py" export "$R" "$X"
(cd "$X" && sha256sum --strict -c MANIFEST.sha256 CHECKPOINTS.sha256)

# Laptop transfer
rsync -ah --partial-dir=.rsync-partial --info=progress2 \
    -e 'ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3' "$REMOTE:$REMOTE_EXPORT/" "$DEST/"

# Workstation
CUDA_VISIBLE_DEVICES='' "$PY" -B "$K/evaluate.py" preflight "$REFSRC" "$TRANSFER"
"$PY" -u -B "$K/evaluate.py" run "$REFSRC" "$TRANSFER" "$OUT" --gpus 0 1
```
