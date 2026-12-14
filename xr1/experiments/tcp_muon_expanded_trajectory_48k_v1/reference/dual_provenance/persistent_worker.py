import sys
import os
import gc
import json
import copy
import random
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

import contextlib
from dual_common import (gpu_guard, verify_inputs, finish_candidate, parity_check,
                         ParityMismatch, Tee, sha, req)
plan=json.loads(Path(os.environ['XR1_DUAL_PLAN']).read_text())
entries=plan['entries']; finalroot=Path(plan['finalroot']); stage=Path(plan['stage']); gpu=plan['gpu']
policy, selection_file, valroot, assets, work, outroot = sys.argv[1:]
valroot = Path(valroot)
assets = Path(assets)
work = Path(work)
outroot = Path(outroot)
ckpath = Path(os.environ['XR1_EVAL_CHECKPOINT'])
config_path = Path(os.environ['XR1_EVAL_EFFECTIVE_CONFIG'])
recipe_path = Path(os.environ['XR1_EVAL_RECIPE'])
legacy_config = Path(os.environ['XR1_EVAL_LEGACY_CONFIG'])
step = int(os.environ['XR1_EVAL_STEP'])
recipe_sha = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
effective_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
recipe = json.loads(recipe_path.read_text())
effective = json.loads(config_path.read_text())
torch.set_num_threads(4)

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

with open(selection_file) as f:
    selection = json.load(f)

windows = selection["windows"]
require(len(windows) == 476, "Expected 476 frozen evaluation predictions")
require(selection["split"] == "val", "Wrong evaluation split")
require(selection["action_horizon"] == 30, "Wrong horizon")

info = dict(kind='hybrid_muon', last_n=1, step=step, checkpoint=ckpath)
cfg = json.loads(legacy_config.read_text())
require(effective['recipe_sha256'] == recipe_sha, 'Recipe/config mismatch')
require(recipe['source_commit'] == '3803b1f5211c3257ad691d79c11f57f39f6cf15f', 'Unexpected source')
require(recipe['last_n'] == 1 and recipe['async_train'] is True, 'Recipe mismatch')
require(policy == f'alignment_async_muon_l1_s{step}', 'Wrong candidate identity')
print(f"\n===== MODEL {policy.upper()} =====", flush=True)
print("SOURCE_POLICY=", policy)
print("CHECKPOINT_STEP=", info["step"])

train_data = copy.deepcopy(
    cfg["data"]["params"]["train_datasets"]
)

require(train_data["action_length"] == 30, "Horizon drift")
require(train_data["use_wrench"] is False, "Force policy drift")
require(
    train_data["semantic_action_key"] == "actions.semantic",
    "Action semantics drift",
)

# Both models must use the same frozen training statistics.
reference = json.loads(
    (
        work / "metadata/metadata/last_one/resolved_compact_config.json"
    ).read_text()
)
reference_data = reference["data"]["params"]["train_datasets"]

for name in ("mean", "std", "q01", "q99"):
    require(
        np.array_equal(
            np.asarray(train_data[name]),
            np.asarray(reference_data[name]),
        ),
        f"Frozen normalization differs: {name}",
    )

print("FROZEN_NORMALIZATION=PASS", flush=True)

# Training-only trim/sampler never enters the historical validation dataset.
train_data.pop('motion_focus_plan_dir', None)
for name in ('mean','std','q01','q99'):
    a = np.ascontiguousarray(train_data[name], dtype='<f4')
    b = np.ascontiguousarray(effective['data']['params']['train_datasets'][name], dtype='<f4')
    require(np.array_equal(a,b) and hashlib.sha256(a.tobytes()).hexdigest() == recipe['normalization_sha256'][name], 'New training normalization mismatch: '+name)
train_data["paths"] = [str(valroot)]
train_data["batch_size"] = 1
train_data["num_workers"] = 0
train_data["deterministic_replay"] = False

dataset_cfg = {
    "max_steps": 1,
    "train_datasets": train_data,
}

from mibot.data.datasets.doosan_json_dataset import DoosanValidationDataset
from mibot.data.collate import custom_collate
from mibot.utils.io import denormalize_action
from mibot.models.VLA.XR1 import xr1
from mibot.utils.doosan_last_n import apply_last_n_policy

processor_path = (
    work / "processor/processor/Qwen3-VL-4B-Instruct"
)

OriginalProcessor = AutoProcessor

class LocalProcessor:
    @staticmethod
    def from_pretrained(identifier, *args, **kwargs):
        require(
            identifier == "Qwen/Qwen3-VL-4B-Instruct",
            "Wrong processor identifier",
        )
        kwargs["local_files_only"] = True
        return OriginalProcessor.from_pretrained(
            str(processor_path),
            *args,
            **kwargs,
        )

custom_collate.AutoProcessor = LocalProcessor

dataset = DoosanValidationDataset(dataset_cfg)
require(
    len(dataset) == selection["validation_frame_count"],
    "Validation dataset index mapping changed",
)

collator = custom_collate.CustomCollate(
    strict_samples=True,
    expected_views=2,
)

prepared = []
prepared_by_key = {}
prep_start=time.monotonic()

print("PREPARING_SAMPLES=START", flush=True)

for index, window in enumerate(windows):
    sample_index = int(window["sample_index"])
    frame_index = int(window["frame_index"])

    record = dataset.samples[sample_index]

    actual_episode = (
        Path(record["file"]).relative_to(valroot).as_posix()
    )

    require(
        actual_episode == window["episode_relative"]
        and int(record["frame_index"]) == frame_index,
        f"Frozen sample mismatch at window {index+1}",
    )

    key=(sample_index,int(window["prompt_seed"]))
    if key in prepared_by_key:
        sample,batch,input_hash,pixel_hash=prepared_by_key[key]
        prepared.append((index,window,sample,batch,input_hash,pixel_hash))
        continue
    random.seed(int(window["prompt_seed"]))
    sample = dataset[sample_index]
    messages = sample["messages"][:2]
    require(len(messages) == 2 and messages[1]["role"] == "assistant",
            "Expected clean inference prompt")
    for message in messages:
        for part in message["content"]:
            if part["type"] == "text":
                require(not any(token in part["text"] for token in ("<a_", "<score>", "<state>")),
                        "Teacher-forced action-token leakage in inference")
    batch = dict(collator.processor.apply_chat_template(
        [messages], tokenize=True, return_dict=True,
        return_tensors="pt", padding=True,
        images_kwargs={"do_resize": False},
    ))
    batch["state"] = sample["state"].unsqueeze(0)
    batch["action"] = torch.zeros_like(sample["action"]).unsqueeze(0)
    batch["action_mask"] = torch.zeros_like(batch["action"], dtype=torch.int32)
    batch["action_mask"][..., :7] = 1

    require(batch["action"].shape == (1, 30, 60), "Action shape")
    require(batch["state"].shape == (1, 1, 60), "State shape")

    grid = batch.get("image_grid_thw")
    require(grid is not None and grid.shape[0] == 2,
            "Camera views missing")

    input_hash = hashlib.sha256(
        batch["input_ids"].numpy().tobytes()
    ).hexdigest()

    pixel_hash = hashlib.sha256(
        batch["pixel_values"].numpy().tobytes()
    ).hexdigest()

    prepared_by_key[key]=(sample,batch,input_hash,pixel_hash)
    prepared.append((index, window, sample, batch,
                     input_hash, pixel_hash))

    print(
        f"SAMPLE_{index+1}=READY "
        f"frame={frame_index} "
        f"tokens={batch['input_ids'].shape[1]}",
        flush=True,
    )

print("PREPARING_SAMPLES=PASS", flush=True)
try:
    verify_inputs(prepared, dataset, denormalize_action)
except ParityMismatch as e:
    print('PERSISTENT_INPUT_PARITY_FAILED='+str(e),flush=True)
    sys.exit(42)
print(f'INPUT_PREPARATION_SECONDS={time.monotonic()-prep_start:.2f} UNIQUE={len(prepared_by_key)}',flush=True)
require(torch.cuda.is_available(), "CUDA missing")
free, total = torch.cuda.mem_get_info(0)

print(f"GPU_FREE_BEFORE_GIB={free/2**30:.2f}", flush=True)
require(free >= 16 * 2**30, "Insufficient free GPU memory")

model_start=time.monotonic()
print("MODEL_CONSTRUCTION=START", flush=True)

model_cfg = copy.deepcopy(effective['model']['params']['model'])
require(model_cfg.pop('type') == 'xr1', 'Wrong architecture')
# The async training flag is inactive in model.eval(); no prefix supplied here.
require(model_cfg['async_train'] is True, 'Async recipe mismatch')
model = xr1(**model_cfg)

print("MODEL_CONSTRUCTION=PASS", flush=True)

base = torch.load(
    assets / "shared/pretrained/model_states.pt",
    map_location="cpu",
    mmap=True,
    weights_only=False,
)

require(set(base) == {"module"}, "Unexpected baseline format")

base_state = {
    k.removeprefix("model."): v
    for k, v in base["module"].items()
}

model.load_state_dict(base_state, strict=True)

del base, base_state
gc.collect()

print("ORIGINAL_BASE_RESTORED=PASS", flush=True)

selection_report = apply_last_n_policy(
    model,
    info["last_n"],
)

selected = set(selection_report["trainable_names"])
print(f'MODEL_BASE_SETUP_SECONDS={time.monotonic()-model_start:.2f}',flush=True)
def restore(entry):
    global step, policy, info
    step=int(entry['step']); policy=f'alignment_async_muon_l1_s{step}'
    info=dict(kind='hybrid_muon',last_n=1,step=step,checkpoint=Path(entry['path']))
    gpu_guard(gpu, own_pid=os.getpid(), min_free=0)
    require(sha(info['checkpoint'])==entry['sha256'],'Checkpoint hash mismatch')
    t=time.monotonic()
    checkpoint = torch.load(
        info["checkpoint"],
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )

    state = checkpoint["state_dict"]
    require(int(checkpoint["global_step"]) == info["step"], "Checkpoint step mismatch")
    expected_base_sha = "94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7"
    expected_lang_sha = "21d8ffbdbfec2f9833339faaf0c5818c85cd5a135dcf474fe2d3f76cda1cf34d"
    meta = checkpoint["xr1_motion_compact"]
    init = meta["initialization"]
    require(meta["schema"] == "xr1-motion-compact-lightning-v1", "Wrong fresh model schema")
    require(meta["optimizer_kind"] == info["kind"], "Optimizer mismatch")
    require(init["initialization"] == "released_pretrained_only", "Not fresh pretrained")
    require(init["pretrained_sha256"] == expected_base_sha, "Pretrained mismatch")
    require(init["language_sha256"] == expected_lang_sha, "Language mismatch")
    require(init["last_n"] == info["last_n"], "Trainable depth mismatch")
    expected_count, expected_elements = (45,141255168) if info["last_n"] == 1 else (79,271570944)
    require(init["trainable_tensor_count"] == expected_count, "Trainable tensor count mismatch")
    require(init["trainable_parameter_count"] == expected_elements, "Trainable element count mismatch")
    require(checkpoint["xr1_motion_replay"]["global_step"] == info["step"], "Replay cursor mismatch")
    require(checkpoint["xr1_motion_replay_contract"]["data_horizon"] == 48284, "Sampler horizon mismatch")
    require(checkpoint["xr1_motion_replay_contract"]["batch_size"] == 24, "Sampler batch mismatch")
    require(bool(checkpoint.get("optimizer_states")) and bool(checkpoint.get("lr_schedulers")), "Missing optimizer/scheduler states")
    require(all(v.dtype == torch.float32 for v in state.values()), "Checkpoint not FP32 trainable")
    motion_config = effective['model']['params']['motion_experiment']
    require(motion_config['alignment_recipe_sha256'] == recipe_sha, 'Experiment/recipe mismatch')
    require(motion_config['schedule_sha256'] == recipe['sample_schedule_sha256'], 'Schedule mismatch')
    config_sha = hashlib.sha256(json.dumps(motion_config,sort_keys=True,separators=(',', ':')).encode()).hexdigest()
    require(meta['experiment_config_sha256'] == config_sha, 'Experiment fingerprint mismatch')
    alignment = checkpoint['xr1_alignment_training']
    require(alignment['recipe_sha256'] == recipe_sha and alignment['effective_config_sha256'] == effective_sha, 'Checkpoint alignment provenance mismatch')
    require(checkpoint['xr1_motion_replay']['rank_sample_offset'] == step*24, 'Sample cursor mismatch')
    expected_full = {"model." + k for k in selected}

    require(set(state) == expected_full,
            "Fine-tuned parameter selection mismatch")

    key_hash = hashlib.sha256(
        "\n".join(sorted(expected_full)).encode()
    ).hexdigest()
    require(
        key_hash == meta["selected_keys_sha256"],
        "Fine-tuned key fingerprint mismatch",
    )

    parameters = dict(model.named_parameters())

    require(
        sum(parameters[k].numel() for k in selected)
        == init["trainable_parameter_count"],
        "Fine-tuned element count mismatch",
    )

    require(init["selected_keys_sha256"] == key_hash, "Fresh selected-key mismatch")
    require(len(selected) == expected_count, "Trainable tensor count mismatch")
    for name in selected:
        if parameters[name].dtype != torch.float32:
            parameters[name].data = parameters[name].detach().float().contiguous()

    partial = {
        name.removeprefix("model."): tensor
        for name, tensor in state.items()
    }

    for name,tensor in partial.items():
        require(tensor.shape == parameters[name].shape and torch.isfinite(tensor).all().item(), 'Bad checkpoint tensor '+name)
    loaded = model.load_state_dict(partial, strict=False)
    require(not loaded.unexpected_keys, "Unexpected checkpoint keys")
    require(
        set(loaded.missing_keys) == set(model.state_dict()) - selected,
        "Partial checkpoint load coverage mismatch",
    )

    for name in selected:
        require(
            parameters[name].dtype == torch.float32,
            f"FP32 master weight lost: {name}",
        )

    model.requires_grad_(False)
    model.eval()
    model.to("cuda:0")

    torch.cuda.synchronize()
    parameters = dict(model.named_parameters())
    for name,tensor in partial.items():
        require(torch.equal(parameters[name].detach().cpu(),tensor), 'Exact restored tensor check failed '+name)
    del checkpoint, partial, state, loaded
    gc.collect()

    print(
        f"FINETUNED_RESTORE=PASS "
        f"tensors={len(selected)} "
        f"GPU_ALLOCATED_GIB={torch.cuda.memory_allocated()/2**30:.3f}",
        flush=True,
    )
    print(f'RESTORE_SECONDS={time.monotonic()-t:.2f} STEP={step}',flush=True)
def predict(window,batch):
    seed = int(window["seed"])

    inputs = {
        k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.cuda.synchronize()
    start = time.monotonic()

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted = model.generate(dict(inputs))

    torch.cuda.synchronize()
    elapsed = time.monotonic() - start

    require(
        predicted.shape == (1, 30, 60)
        and torch.isfinite(predicted).all().item(),
        "Invalid model prediction",
    )

    pnorm = predicted.float().cpu().numpy()[0]
    return pnorm,elapsed
def evaluate(entry):
    outdir = stage / policy
    outdir.mkdir(parents=True, exist_ok=False)

    rows = []

    for index, window, sample, batch, token_hash, pixel_hash in prepared:
        if index % 32 == 0: gpu_guard(gpu,own_pid=os.getpid(),min_free=0)
        seed = int(window["seed"])
        pnorm,elapsed=predict(window,batch)
        gnorm = sample["action"].numpy()

        pred = denormalize_action(
            pnorm, dataset.mean, dataset.std
        ).astype(np.float64)

        truth = denormalize_action(
            gnorm, dataset.mean, dataset.std
        ).astype(np.float64)

        baseline = np.asarray(dataset.mean, dtype=np.float64)

        mask = sample["action_mask"].numpy().astype(bool)
        valid = mask[:, 0]
        require(valid.any(), "No valid action steps")

        delta = pred[valid, :7] - truth[valid, :7]
        baseline_delta = (
            baseline[valid, :7] - truth[valid, :7]
        )

        translation_mae = float(
            np.linalg.norm(delta[:, :3], axis=1).mean() * 1000
        )
        rotation_mae = float(
            np.linalg.norm(delta[:, 3:6], axis=1).mean()
            * 180 / np.pi
        )
        gripper_mae = float(np.abs(delta[:, 6]).mean())

        baseline_translation = float(
            np.linalg.norm(
                baseline_delta[:, :3], axis=1
            ).mean() * 1000
        )
        baseline_rotation = float(
            np.linalg.norm(
                baseline_delta[:, 3:6], axis=1
            ).mean() * 180 / np.pi
        )
        baseline_gripper = float(
            np.abs(baseline_delta[:, 6]).mean()
        )

        row = {
            "category": window["selection_category"],
            "suite": window["suite"],
            "repeat": int(window["repeat"]),
            "episode": window["episode_relative"],
            "frame_index": window["frame_index"],
            "sample_index": window["sample_index"],
            "seed": seed,
            "input_token_sha256": token_hash,
            "input_pixel_sha256": pixel_hash,
            "latency_seconds": elapsed,
            "first5_normalized_motion_mae": float(np.abs(pnorm[:5,:6] - gnorm[:5,:6]).mean()),
            "first5_translation_error_mm": float(np.linalg.norm(delta[:min(5,len(delta)),:3], axis=1).mean()*1000),
            "first5_rotation_error_deg": float(np.linalg.norm(delta[:min(5,len(delta)),3:6], axis=1).mean()*180/np.pi),
            "net_translation_error_mm": float(np.linalg.norm(delta[:,:3].sum(axis=0))*1000),
            "predicted_translation_mean_mm": float(np.linalg.norm(pred[valid,:3],axis=1).mean()*1000),
            "target_translation_mean_mm": float(np.linalg.norm(truth[valid,:3],axis=1).mean()*1000),
            "predicted_rotation_mean_deg": float(np.linalg.norm(pred[valid,3:6],axis=1).mean()*180/np.pi),
            "target_rotation_mean_deg": float(np.linalg.norm(truth[valid,3:6],axis=1).mean()*180/np.pi),
            "target_gripper_open_fraction": float(np.mean(truth[valid,6] >= .5)),
            "predicted_gripper_open_fraction": float(np.mean(pred[valid,6] >= .5)),
            "false_open_action_count": int(np.logical_and(pred[valid,6]>=.5, truth[valid,6]<.5).sum()),
            "any_false_open_in_window": bool(np.logical_and(pred[valid,6]>=.5, truth[valid,6]<.5).any()),
            "true_open_action_count": int((truth[valid,6]>=.5).sum()),
            "predicted_open_action_count": int((pred[valid,6]>=.5).sum()),
            "translation_error_mm": translation_mae,
            "rotation_error_deg": rotation_mae,
            "gripper_error": gripper_mae,
            "baseline_translation_error_mm": baseline_translation,
            "baseline_rotation_error_deg": baseline_rotation,
            "baseline_gripper_error": baseline_gripper,
            "target_gripper_range": float(
                np.ptp(truth[valid, 6])
            ),
            "predicted_gripper_range": float(
                np.ptp(pred[valid, 6])
            ),
        }

        rows.append(row)

        np.savez_compressed(
            outdir / f"window_{index+1:02d}.npz",
            prediction_normalized=pnorm,
            target_normalized=gnorm,
            prediction_physical=pred,
            target_physical=truth,
            action_mask=mask,
            sample_index=window["sample_index"],
            seed=seed,
        )

        print(
            f"WINDOW_{index+1}=PASS "
            f"category={row['category']} "
            f"translation_mm={translation_mae:.5f} "
            f"rotation_deg={rotation_mae:.5f} "
            f"gripper={gripper_mae:.5f} "
            f"latency_s={elapsed:.3f}",
            flush=True,
        )

    with (outdir / "metrics.json").open("x") as f:
        json.dump(
            {
                "model": policy,
                "checkpoint_step": info["step"],
                "windows": rows,
            },
            f,
            indent=2,
        )
        f.write("\n")

    print(f"MODEL_{policy.upper()}_EVALUATION=PASS", flush=True)
    print("INFERENCE_PROMPT_TARGET_LEAKAGE=NO", flush=True)
    print(f"RESULTS={outdir}", flush=True)
    print(
        f"GPU_PEAK_GIB={torch.cuda.max_memory_allocated()/2**30:.3f}",
        flush=True,
    )
    finish_candidate(entry,stage,finalroot)

# A -> B -> A exercises actual checkpoint switching with independent audited outputs.
try:
    for pentry in plan['parity']:
        restore(pentry)
        parity_check(pentry,prepared,predict,finalroot)
except ParityMismatch as e:
    print('PERSISTENT_PARITY_FAILED='+str(e),flush=True)
    sys.exit(42)
print('PERSISTENT_SWITCH_PARITY=PASS',flush=True)
for entry in entries:
    name=f"alignment_async_muon_l1_s{entry['step']}"
    with (stage/(name+'.log')).open('x') as lf:
        with contextlib.redirect_stdout(Tee(sys.stdout,lf)),contextlib.redirect_stderr(Tee(sys.stderr,lf)):
            restore(entry)
            evaluate(entry)
print('PERSISTENT_WORKER=PASS',flush=True)
