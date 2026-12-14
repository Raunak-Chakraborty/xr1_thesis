#!/usr/bin/env python3
"""Qualify both continuations in one independent CUDA-hidden CLAIX CPU job."""
import argparse
import copy
import gc
import importlib.metadata
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_replay import AUX, prepare
from mibot.utils.tcp_continuation_operations import training_environment
from tools import prepare_tcp_expanded as historical

p = c.parent


def stage(name):
    print(f"CPU_GATE {name} peak_self_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", flush=True)


def config_from_parent(config):
    cfg = copy.deepcopy(config)
    params = cfg["model"]["params"]
    params["model"]["async_train"] = False
    params.pop("motion_experiment")
    cfg["model"]["type"] = "DoosanTCPContinuationRunner"
    p.require(cfg["data"]["params"]["max_steps"] == p.STEPS, "Parent population horizon changed")
    return cfg


def load_arrays(prepared):
    return [np.load(prepared / name, mmap_mode="r", allow_pickle=False) for name in ("draws.npy", "anchor_fields.npy")]


def packed_probe(dm, draws, out):
    import torch
    import torch.distributed as dist
    from mibot.data.datamodule.doosan_datamodule import shutdown_loader
    from mibot.utils.tcp_continuation_cpu_reference import extract_packed_probe

    loader = iterator = None
    with tempfile.TemporaryDirectory(dir=out) as temp:
        dist.init_process_group("gloo", init_method=(Path(temp) / "gloo").as_uri(), rank=0, world_size=1)
        try:
            loader = dm.train_dataloader()
            p.require(len(loader) == c.STEPS and loader.num_workers == 4 and loader.in_order
                      and next(iter(loader.batch_sampler)) == draws[:c.BATCH].tolist(), "Child packing sampler mismatch")
            iterator = iter(loader)
            batch = next(iterator)
        finally:
            shutdown_loader(loader, iterator)
            dist.destroy_process_group()
    eligible = (batch["action_mask"][:, :8, :6].bool().all(dim=(1, 2))
                & (batch[AUX][:, 5:7] >= 8).all(dim=1))
    ordinary = (torch.arange(c.BATCH) % 5 != 4)
    hits = (eligible & ordinary).nonzero().flatten()
    p.require(len(hits) > 0 and batch["action"].shape == (24, 30, 60),
              "No ordinary contiguous H8 probe in real batch24")
    slot = int(hits[0])
    probe = extract_packed_probe(batch, slot, c.BATCH)
    independent = dm.collate_fn([dm.train_set[int(draws[slot])]])
    p.require(set(probe) == set(independent) and all(
        torch.equal(value, independent[key]) if isinstance(value, torch.Tensor) else value == independent[key]
        for key, value in probe.items()), "Packed B1 differs from independently processed sample")
    return batch, probe, slot


def batch24_fixture(batch, mean, std, scales):
    import torch
    from mibot.utils.tcp_continuation_loss import components, grad_norm, historical_flow_safe
    from mibot.utils.doosan_motion_loss import motion_multipliers, validate_motion_profile

    normalized = batch["action"].repeat_interleave(c.REPEAT, 0)
    mask = batch["action_mask"].repeat_interleave(c.REPEAT, 0).bool()
    fields = batch[AUX].repeat_interleave(c.REPEAT, 0)
    noise = torch.randn(normalized.shape, generator=torch.Generator().manual_seed(971))
    t = torch.full((len(noise), 1, 1), .4)
    noisy = (1 - t) * noise + t * normalized
    target = normalized - noise
    focus = motion_multipliers(mask, prefix_length=0, profile=validate_motion_profile(p.MOTION))
    report = {}
    near_slots = (torch.arange(len(batch["action"])) % 5 == 4)
    p.require(bool(batch[AUX][near_slots, 0].all()), "Targeted production batch slots lost their metadata")
    for run_id, spec in c.VARIANTS.items():
        pred = (target + noise * .12).requires_grad_()
        mse, fft = historical_flow_safe(pred, target, mask, focus, [17, 18, 19])
        geometry = components(noisy, t, pred, normalized, mask, mean, std, fields, scales, spec)
        output = {k: float(v.detach()) for k, v in geometry.items()}
        output.update(mse_grad=float(grad_norm(.5 * mse, pred)), freq_grad=float(grad_norm(fft, pred)),
                      geometry_grad=float(grad_norm(geometry["loss_geometry"], pred)))
        p.require(all(np.isfinite(list(output.values()))) and min(output[k] for k in (
            "mse_grad", "freq_grad", "geometry_grad", "near_windows", "h8_xyz_axes")) > 0,
            f"Production batch24/repeat4 output fixture failed for {run_id}")
        (.5 * mse + fft + geometry["loss_geometry"]).backward()
        p.require(bool(torch.isfinite(pred.grad).all()), "Output fixture backward nonfinite")
        report[run_id] = output
    return report


def qualify(out, source_sha):
    import torch
    from mibot.utils.tcp_continuation_cpu_reference import install_cpu_reference
    from mibot.utils.tcp_continuation_checkpoint import restore_masters, validate_checkpoint, verify_policy
    from mibot.utils.tcp_expanded_policy import optimizer_contract, released_inventories

    p.require(not torch.cuda.is_available(), "CPU qualification cannot use CUDA")
    stage("framework_suites")
    for script, args in (
        ("run_tcp_expanded_cpu_tests.py", ["--suite", "framework", "--require-full"]),
        ("test_tcp_continuation.py", []),
    ):
        with (out / f"{script}.log").open("x") as stream:
            subprocess.run([sys.executable, "-B", str(p.SOURCE_ROOT / "xr1/tests" / script), *args],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    stage("cpu_reference_operators")
    install_cpu_reference()
    from mmengine import Config, DATASETS
    import mibot.data
    from mibot.models.runner.doosan_tcp_continuation_runner import DoosanTCPContinuationRunner, fresh_optimizer
    from mibot.utils.tcp_continuation_loader import attach
    from mibot.utils.tcp_continuation_loss import Objective

    x = torch.linspace(-1, 1, 128).reshape(1, 1, 8, 16).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        attn = torch.nn.functional.scaled_dot_product_attention(x, x, x)
        p.require(attn.dtype == torch.bfloat16, "CPU BF16 SDPA missing")
        torch.fft.rfft(attn.float()).abs().mean().backward()
    p.require(bool(torch.isfinite(x.grad).all()), "CPU BF16 SDPA backward failed")
    stage("historical_launch_release_and_optimizer")
    reconstructed, log, history = historical.historical()
    hf = Path(os.environ["HF_HOME"]).resolve(strict=True)
    files = p.processor_file_paths(hf)
    processor = {key: p.sha(path) for key, path in files.items()}
    archived = p.read(c.KIT / "archived_tcp_recipe.json")
    p.require(processor == archived["processor_files_sha256"], "Offline processor differs from archived TCP run")
    base_stamp = p.file_stamp(p.BASE)
    p.require(p.sha(p.BASE) == p.BASE_SHA and p.file_stamp(p.BASE) == base_stamp, "Released model checksum changed")
    inventory = released_inventories(p.BASE)[c.POLICY]
    verify_policy(inventory)
    prior_groups = historical.historical_optimizer(reconstructed, inventory)
    parent_stamp = p.file_stamp(c.PARENT_CHECKPOINT)
    source_manifest = p.manifest(p.KIT / "historical/source_sha256.txt")
    stage("train_population_cache_epoch0_epoch1")
    rows, videos, releases, data_audit = historical.train_inventory(p.TRAIN)
    values, records = historical.check_schedule(p.SCHEDULE, rows)
    perm = historical.permutation_identity(values)
    for key in ("positions_sha256", "global_indices_sha256", "first_24_dataset_indices"):
        p.require(perm[key] == archived["schedule_permutation"][key], f"Historical epoch0 replay changed: {key}")
    route_report = p.read(p.SCHEDULE.parent / "schedule_report.json")
    p.require(route_report["route_seed"] == 20261117, "Historical route RNG changed")
    p.require([record["release_frame"] for record in records] == releases, "Historical release frames differ")
    cache = historical.check_cache(videos)
    coverage = prepare(p.TRAIN, values, records, rows, out)
    p.require(coverage["historical_task_groups"] == route_report["task_group_counts"],
              "Historical task group quotas differ from actual parent identities")
    p.exclusive_json(out / "coverage.json", coverage)
    p.exclusive_json(out / "train_audit.json", dict(rows=rows, masks=data_audit, epoch0=perm, route_report=route_report))
    p.exclusive_json(out / "train_cache.json", cache)
    config = config_from_parent(reconstructed)
    params = config["model"]["params"]
    data = config["data"]["params"]["train_datasets"]
    p.normalizations(data)
    p.exclusive_json(out / "effective_config.json", config)
    p.exclusive_json(out / "policy.json", inventory)
    runtime = {str(path): processor[key] for key, path in files.items()}
    runtime.update({str(p.BASE): p.BASE_SHA, str(c.PARENT_CHECKPOINT): p.MUON48_SHA,
                    str(p.CACHE / "media_manifest.jsonl"): historical.CACHE_MANIFEST_SHA})
    runtime.update({str(p.HIST / name): checksum
                    for name, checksum in p.manifest(p.KIT / "historical/stage3_artifacts.sha256").items()})
    runtime.update({str(p.HIST_SOURCE / name): checksum for name, checksum in source_manifest.items()})
    runtime[str(p.INHERITED)] = p.INHERITED_SHA
    runtime.update({str(p.TRAIN / row["episode"]): row["sha256"] for row in rows})
    stage("legacy_mask_fixture_and_production_batch24_pack")
    original_config = historical.new_effective_config(reconstructed)
    legacy_stage = out / "legacy_loader"
    legacy_stage.mkdir()
    legacy_mask = historical.loader_fixture(original_config, perm, records, releases, legacy_stage)
    dm = DATASETS.build(Config(config["data"]))
    draws, fields = load_arrays(out)
    attach(dm, draws, fields, coverage)
    batch, probe, slot = packed_probe(dm, draws, out)
    mean, std = (torch.as_tensor(data[k], dtype=torch.float32) for k in ("mean", "std"))
    fixture = batch24_fixture(batch, mean, std, coverage["scales"])
    p.exclusive_json(out / "batch24_cpu.json", dict(synthetic_velocity=fixture, legacy_mask=legacy_mask,
                     samples=24, views=int(batch["image_grid_thw"].shape[0]),
                     packed_tokens=int(batch["input_ids"].shape[1]), probe_slot=slot, probe_repack_exact=True,
                     full_model_batch_size=1))
    del batch
    stage("full_released_b1_warm_start")
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "16")) - p.WORKERS))
    runner = DoosanTCPContinuationRunner(params, inventory)
    runner.configure_model()
    frozen = runner.frozen_snapshot()
    p.exclusive_json(out / "parent_masters.json", runner.parent_masters)
    initial_opt = fresh_optimizer(list(runner.named_parameters()), inventory)
    contract = optimizer_contract(initial_opt)
    for group in prior_groups:
        group["lr"] = c.MUON_LR if group["use_muon"] else c.ADAMW_LR
    p.require(p.digest(prior_groups) == p.digest(contract["groups"]), "Historical optimizer settings drift")
    del initial_opt
    stage("bounded_full_weight_real_train_calibration")
    # Three unique real samples are selected deterministically from the common order.
    ordinary = int(draws[slot])  # independently repacked, contiguous H8, non-targeted slot
    tar_pos = draws.reshape(-1, 5)[:, 4]
    labels = fields[values[tar_pos], 5].astype(bool)
    distinct = values[tar_pos] != values[ordinary]
    p.require((labels & distinct).any() and (~labels & distinct).any(),
              "Calibration requires distinct ordinary, quiet-near and active-near anchors")
    positions = [ordinary, int(tar_pos[labels & distinct][0]), int(tar_pos[~labels & distinct][0])]
    calibration = {key: [] for key in c.VARIANTS}
    data_records = []
    for stratum, position in zip(("ordinary", "quiet_near", "active_near"), positions, strict=True):
        real = dm.collate_fn([dm.train_set[position]])
        objectives = {run_id: Objective(mean, std, coverage["scales"], run_id) for run_id in c.VARIANTS}

        def audit_both(**inputs):
            for run_id, objective in objectives.items():
                result = objective(**inputs)
                calibration[run_id].append(objective.record)
            return result

        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = runner.step_outputs(real, 1, audit_both)
        del result, objectives
        gc.collect()
        data_records.append(dict(stratum=stratum, position=position, global_index=int(values[position])))
        del real
    # Both variants share exactly the same base flow reference outputs.
    a, b = calibration.values()
    p.require(all(x["original_frequency_grad"] == y["original_frequency_grad"] and x["mse_grad"] == y["mse_grad"]
                  and x["frequency_grad"] == y["frequency_grad"] for x, y in zip(a, b, strict=True)),
              "Base flow calibration differs across variants")
    freq_ratios = [row["original_frequency_ratio"] for row in a]
    if any(ratio is None for ratio in freq_ratios):
        frequency, frequency_status = 1., "unavailable_nonfinite_original_fft"
    else:
        frequency, frequency_status = c.frequency_coefficient(freq_ratios), "audited_original_fft"
    p.exclusive_json(out / "calibration_cpu.json", dict(samples=data_records, norms=calibration,
                     frequency=frequency, frequency_status=frequency_status,
                     train_only=True, full_model_batch_size=1, gpu_parity=False))
    run_audits = {}
    for run_id in c.VARIANTS:
        variant = out / run_id
        variant.mkdir()
        ratios = [row["geometry_ratio"] for row in calibration[run_id]]
        recipe = c.recipe_identity(run_id) | dict(
            source_sha256=source_sha, position_sha256=coverage["position_sha256"], global_sha256=coverage["global_sha256"],
            scales=coverage["scales"], frequency=frequency, frequency_ratios=freq_ratios,
            frequency_status=frequency_status,
            calibration=c.choose_lambda(ratios, c.VARIANTS[run_id]), calibration_ratios=ratios,
            config_sha256=p.sha(out / "effective_config.json"), optimizer_contract=contract,
            processor_files_sha256=processor, parent_masters_sha256=p.sha(out / "parent_masters.json"))
        c.validate_recipe(recipe)
        p.exclusive_json(variant / "recipe.json", recipe)
        stage(f"{run_id}_full_weight_b1_backward")
        runner.arm(recipe, mean, std)
        configured = runner.configure_optimizers()
        optimizer = configured["optimizer"]
        scheduler = configured["lr_scheduler"]["scheduler"]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = runner.step_outputs(probe, 1)["loss"]
        loss.backward()
        gradients = runner.audit_gradients()
        torch.nn.utils.clip_grad_norm_([param for param in runner.parameters() if param.requires_grad],
                                       c.CLIP, error_if_nonfinite=True)
        stage(f"{run_id}_cpu_optimizer_update_checkpoint")
        optimizer.step()
        scheduler.step()
        p.require(runner.frozen_snapshot() == frozen, "Frozen CPU release changed during update")
        with tempfile.TemporaryDirectory(dir=out) as temp:
            path = Path(temp) / "probe.ckpt"
            torch.save(runner.checkpoint(1, optimizer, scheduler, cpu_probe=True), path)
            reloaded = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            p.require(validate_checkpoint(reloaded, recipe, inventory, production=False) == 1, "CPU checkpoint invalid")
            hashes = restore_masters(dict(runner.named_parameters()), reloaded["state_dict"], inventory["rows"])
            p.require(any(hashes[k] != runner.parent_masters[k] for k in hashes), "CPU optimizer changed no selected master")
            del reloaded
        run_audits[run_id] = dict(run_id=run_id, selected_gradients=gradients,
                                  checkpoint_masters=hashes, diagnostics=runner.objective.record)
        runner.zero_grad(set_to_none=True)
        del loss, configured, optimizer, scheduler
        parent = torch.load(c.PARENT_CHECKPOINT, map_location="cpu", mmap=True, weights_only=False)
        p.require(restore_masters(dict(runner.named_parameters()), parent["state_dict"], inventory["rows"])
                  == runner.parent_masters, "Variant reset lost exact parent master bytes")
        del parent
        gc.collect()
    p.exclusive_json(out / "cpu_gate.json", dict(status="QUALIFIED", train_only=True, sealed_test_opened=False,
                     full_released_model=True, b1_only=True, cuda_parity=False, runs=run_audits,
                     peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     framework={name: importlib.metadata.version(name) for name in
                                ("torch", "lightning", "transformers", "mmengine", "pytorch-optimizer")},
                     historical_effective_config="UNRESOLVED", historical_launch=history,
                     historical_source_manifest_sha256=p.digest(source_manifest)))
    p.require(p.file_stamp(p.BASE) == base_stamp and p.file_stamp(c.PARENT_CHECKPOINT) == parent_stamp,
              "Model input changed while qualifying")
    prepared_files = {file.relative_to(out).as_posix(): p.sha(file) for file in sorted(out.rglob("*")) if file.is_file()}
    common = dict(schema=c.GATE, source_sha256=source_sha, job_id=int(os.environ["SLURM_JOB_ID"]),
                  status="FINALIZED", runtime_files=runtime, base_stamp=base_stamp, parent_stamp=parent_stamp,
                  hf_home=str(hf), prepared_files=prepared_files)
    p.exclusive_json(out / "common.json", common)
    p.write_sidecar(out / "common.json")
    for run_id in c.VARIANTS:
        variant = out / run_id
        receipt = variant / "cpu_receipt.json"
        p.exclusive_json(receipt, dict(schema=c.GATE, status="FINALIZED", run_id=run_id,
                                     job_id=common["job_id"], common_sha256=p.sha(out / "common.json"),
                                     source_sha256=source_sha, recipe_sha256=p.sha(variant / "recipe.json"),
                                     independent_cpu=True, gpu_parity=False))
        p.write_sidecar(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p.require(os.getenv("SLURM_JOB_ID", "").isdigit() and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
              and os.getenv("HF_HUB_OFFLINE") == os.getenv("TRANSFORMERS_OFFLINE") == "1"
              and os.getenv("MAX_LENGTH") == "12288" and c.PREPARATIONS.resolve() == args.output.resolve().parent,
              "Use a fresh dedicated CLAIX CPU preparation with the audited offline environment")
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    try:
        training_environment()
        qualify(out, c.verify_source())
    except Exception as error:
        p.exclusive_json(out / "failure.json", dict(type=type(error).__name__, detail=str(error),
                         traceback=traceback.format_exc(), rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        raise


if __name__ == "__main__":
    main()
