#!/usr/bin/env python3
"""Train a single finalized fresh-base joint experiment in its own Slurm run."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import joint_expanded_contract as c


def runtime_assets(receipt_dir):
    records = c.read(receipt_dir / "train_inventory.json")
    c.require(c.digest(records) == c.FROZEN_TRAIN_SHA, "Original train inventory drift")
    actual_names = sorted(path.relative_to(c.TRAIN).as_posix() for path in c.TRAIN.rglob("*.json"))
    c.require(actual_names == [row["episode"] for row in records], "Train episode path inventory changed")
    c.verify_files(c.TRAIN, {row["episode"]: row["sha256"] for row in records})
    for path, expected in c.read(receipt_dir / "train_cache.json").items():
        archive = Path(path)
        c.require(c.file_stamp(archive) == expected["archive_stamp"]
                  and c.sha(archive.with_suffix(".metadata.json")) == expected["sidecar_sha256"],
                  f"Frozen cache changed: {archive}")


def build_health(root, recipe, started_at, signal_path):
    import numpy as np
    import torch
    from lightning.pytorch.callbacks import Callback
    from mibot.utils.doosan_replay import RankOffsetSampler
    from mibot.utils.tcp_expanded_checkpoint import validate_optimizer_state
    from mibot.utils.tcp_expanded_policy import BASE_ROOTS, POLICIES, within

    def witness(param):
        flat = param.detach().view(-1)
        return flat[::max(1, flat.numel() // 8)][:8].float()

    def memory():
        free, capacity = torch.cuda.mem_get_info()
        return dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                    capacity_bytes=capacity, free_bytes=free,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())

    class IntegratedHealth(Callback):
        startup = (1, 16, 64)

        def __init__(self):
            self.termination = None
            self.eligible = {}
            self.episodes = set()
            self.frames = set()
            self.startup_observed = False

        def on_train_start(self, trainer, runner):
            c.require(trainer.world_size == 1 and trainer.global_step == 0, "Training must start at fresh step zero")
            c.require(str(torch.__version__) == recipe["schedule_permutation"]["torch_version"],
                      "Live Torch version differs from the attested sampler environment")
            sampler = trainer.train_dataloader.sampler
            c.require(isinstance(sampler, RankOffsetSampler) and sampler.offset == 0
                      and sampler.base.num_replicas == 1 and sampler.base.epoch == 0,
                      "Live training sampler is incompatible")
            positions = np.fromiter(iter(sampler), dtype="<i8", count=c.STEPS*c.BATCH)
            c.require(hashlib.sha256(positions.tobytes()).hexdigest() ==
                      recipe["schedule_permutation"]["positions_sha256"], "Live sampler permutation differs")
            self.dataset = trainer.datamodule.train_set
            expected = recipe["action_contract"]["normalization_sha256"]
            live_stats = {name: getattr(self.dataset, name) for name in expected}
            c.validate_normalizations(live_stats, expected)
            objective = runner.model.endpoint_objective
            for name in ("mean", "std"):
                tensor = getattr(objective, name)
                c.require(tensor.dtype == torch.float32, f"Trajectory normalization dtype changed: {name}")
                live_stats[name] = tensor.detach().cpu().numpy()
            c.validate_normalizations(live_stats, expected)
            indices = np.asarray(self.dataset.samples.indices, dtype="<i8")
            c.require(hashlib.sha256(indices[positions].tobytes()).hexdigest() ==
                      recipe["schedule_permutation"]["global_indices_sha256"], "Live global action indexes differ")
            self.first = positions[:64*c.BATCH].tolist()
            self.selected = dict(runner.selected_parameters)
            self.groups = {name: next(r for r in BASE_ROOTS + POLICIES[c.PRIMARY] if within(name, r))
                           for name in self.selected}
            self.frozen = {name: (p, p._version) for name, p in runner.model.named_parameters()
                           if not p.requires_grad}
            names = sorted(self.frozen)
            # Evenly spaced over the ordered names, plus the last name.
            self.frozen_witnesses = sorted({names[i * (len(names) - 1) // 23] for i in range(24)})
            with torch.no_grad():
                released = torch.load(c.BASE, map_location="cpu", mmap=True, weights_only=True)["module"]
                self.frozen_initial = torch.cat([witness(released["model." + n]) for n in self.frozen_witnesses])
                self.selected_initial = torch.cat([witness(p) for p in self.selected.values()]).cpu()
                del released
                self.check_frozen(runner)
            torch.cuda.reset_peak_memory_stats()
            print("XR1_JOINT_START " + json.dumps(dict(
                step=0, policy=c.PRIMARY, trainable_tensors=runner.policy_report["tensors"],
                trainable_elements=runner.policy_report["elements"], expected_rate_to_finish=(
                    c.STEPS / max(1.0, c.STOP_AFTER_SECONDS - (time.time() - started_at))),
                target_steps=c.STEPS, budget_seconds=c.STOP_AFTER_SECONDS, **memory())), flush=True)

        def check_frozen(self, runner):
            actual = dict(runner.model.named_parameters())
            c.require(set(actual) == self.selected.keys() | self.frozen.keys(), "Live parameter inventory changed")
            for name, (param, version) in self.frozen.items():
                c.require(actual[name] is param and not param.requires_grad and param.dtype == torch.bfloat16
                          and param.grad is None and param._version == version, f"Frozen parameter drifted: {name}")
            for name, param in self.selected.items():
                c.require(actual[name] is param and param.requires_grad and param.dtype == torch.float32,
                          f"Selected parameter drifted: {name}")
            observed = torch.cat([witness(self.frozen[n][0]) for n in self.frozen_witnesses]).cpu()
            c.require(torch.equal(observed, self.frozen_initial), "Frozen representative values differ from released base")

        def on_train_batch_end(self, trainer, runner, outputs, batch, batch_idx):
            step = int(trainer.global_step)
            if step <= 64:
                for index in self.first[(step - 1)*c.BATCH:step*c.BATCH]:
                    sample = self.dataset.samples[index]
                    self.episodes.add(sample["file"])
                    self.frames.add((sample["file"], sample["frame_index"]))
                for name, value in outputs.items():
                    if name.endswith(("_axes", "_windows", "_rows", "_channels")):
                        self.eligible[name] = self.eligible.get(name, 0) + value.detach()
                if step in self.startup:
                    self.audit_update(trainer, runner, step)
                if step == 64:
                    self.startup_observed = True
                    print("XR1_JOINT_STARTUP_OBSERVATION=COMPLETE", flush=True)
            if step % c.TRAINER_CONFIG["checkpoint_every_n_train_steps"] == 0:
                self.check_frozen(runner)
            if step in self.startup or step % 500 == 0:
                elapsed = max(1.0, time.time() - started_at)
                rate = step / elapsed
                print("XR1_JOINT_THROUGHPUT " + json.dumps(dict(
                    step=step, examples_per_second=c.BATCH * rate, updates_per_second=rate,
                    projected_updates_by_usr1=min(c.STEPS, round(rate * c.STOP_AFTER_SECONDS)), **memory())),
                      flush=True)
            if signal_path.exists() or time.time() >= started_at + c.STOP_AFTER_SECONDS:
                self.termination = "slurm_stop_marker" if signal_path.exists() else "23h35_elapsed_fallback"
                if not (root / "STOP_REQUESTED").exists():
                    (root / "STOP_REQUESTED").touch(exist_ok=False)
                trainer.should_stop = True

        @torch.no_grad()
        def audit_update(self, trainer, runner, step):
            if step == 1:
                validate_optimizer_state(trainer.optimizers[0].state_dict(), runner.optimizer_order,
                                         runner.policy_report["rows"], step, check_values=False)
            self.check_frozen(runner)
            norms = runner.startup_gradient_norms.tolist()
            runner.startup_gradient_norms = None
            current = torch.cat([witness(p) for p in self.selected.values()]).cpu()
            c.require(torch.isfinite(current).all(), "Nonfinite selected parameter witness")
            delta = current - self.selected_initial
            offset = 0
            stats = defaultdict(lambda: dict(grad_squares=0.0, zero_gradient_tensors=0,
                                             unchanged_witness_tensors=0, diff_squares=0.0, references=0.0))
            for (name, p), norm in zip(self.selected.items(), norms, strict=True):
                count = min(p.numel(), 8)
                diff = float(delta[offset:offset + count].square().sum())
                initial = float(self.selected_initial[offset:offset + count].square().sum())
                group = stats[self.groups[name]]
                group["grad_squares"] += norm**2
                group["zero_gradient_tensors"] += int(norm == 0)
                group["unchanged_witness_tensors"] += int(diff == 0)
                group["diff_squares"] += diff
                group["references"] += initial
                offset += count
            for group in stats.values():
                group["gradient_l2"] = group.pop("grad_squares")**0.5
                group["update_witness_relative_l2"] = (group.pop("diff_squares") /
                                                        max(group.pop("references"), 1e-24))**0.5
            values = torch.stack(list(self.eligible.values())).tolist()
            eligible = dict(zip(self.eligible, values, strict=True))
            telemetry = memory()
            if telemetry["capacity_bytes"] - telemetry["peak_reserved_bytes"] < 2 * 2**30:
                print("XR1_JOINT_WARNING reserved_memory_headroom_below_2_GiB", flush=True)
            print("XR1_JOINT_STARTUP_HEALTH " + json.dumps(dict(
                step=step, groups=stats, episodes=len(self.episodes), unique_anchors=len(self.frames),
                eligibility=eligible, frozen_tensors_checked=len(self.frozen),
                frozen_witness_tensors=len(self.frozen_witnesses), **telemetry)), flush=True)

    return IntegratedHealth()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--resume-ckpt", type=Path)
    args = parser.parse_args()
    c.require(args.resume_ckpt is None, "GPU resume is unqualified. Use offline checkpoint validation only.")
    c.require(os.getenv("SLURM_JOB_ID") and os.getenv("MAX_LENGTH") == "12288"
              and os.getenv("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
              and os.getenv("XR1_DOOSAN_ZIP_CACHE_ROOT") == str(c.CACHE)
              and not os.getenv("XR1_DOOSAN_OFFLINE_FRAME_ROOT") and os.getenv("HF_HUB_OFFLINE") == "1"
              and os.getenv("TRANSFORMERS_OFFLINE") == "1", "Unqualified Slurm/offline environment")
    started = float(os.environ["XR1_JOINT_ALLOCATION_START"])
    receipt_path = args.receipt.resolve(strict=True)
    receipt = c.validate_receipt(receipt_path)
    c.require(Path(os.environ["HF_HOME"]).resolve(strict=True) == Path(receipt["hf_home"]),
              "Runtime HF configuration differs from the CPU audit")
    root = args.run_root.resolve()
    c.require(root.parent == c.TRAIN_RUNS.resolve(), "Use a new child of the isolated joint experiment run directory")
    # Shell creates only the pending signal path's parent. Actual run is claimed here.
    root.mkdir(exist_ok=False)
    (root / "checkpoints").mkdir()
    prepared = receipt_path.parent
    runtime_assets(prepared)
    config_path = prepared / "effective_config.json"
    cfg = c.read(config_path)
    params, data = c.validate_model_data(cfg)
    recipe = c.read(prepared / "recipe.json")
    report = c.read(prepared / "policy_inventories.json")[c.PRIMARY]
    opt = c.read(prepared / "optimizer_contract.json")
    c.require(c.digest(opt) == recipe["optimizer_contract_sha256"] and receipt["source_sha256"] == recipe["source_sha256"],
              "Effective runtime recipe binding differs")
    for path in (receipt_path, receipt_path.with_name(receipt_path.name + ".sha256"), config_path,
                 prepared / "recipe.json", prepared / "policy_inventories.json", prepared / "optimizer_contract.json", prepared / "qualification.json"):
        shutil.copyfile(path, root / path.name)
    params["joint_expanded"] = dict(recipe=recipe, inventory=report, optimizer_contract=opt,
                                  effective_config_sha256=receipt["effective_config_sha256"],
                                  mean=data["mean"], std=data["std"])

    import torch
    from lightning import Trainer, seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from lightning.pytorch.strategies import DDPStrategy
    from lightning.pytorch.plugins.environments import TorchElasticEnvironment
    from mmengine import Config, DATASETS
    import mibot.data.datamodule.doosan_joint_datamodule
    import mibot.models.VLA.XR1_joint
    from mibot.data.datamodule.doosan_datamodule import shutdown_loader
    from mibot.models import MIMODEL
    import mibot.models.runner.doosan_joint_expanded_runner
    from mibot.utils.joint_expanded_checkpoint import validate_checkpoint

    c.require(torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0),
              "Exactly one H100 GPU must be visible")
    processor_files = c.processor_file_paths(Path(receipt["hf_home"]))
    c.require({name: receipt["runtime_files"].get(str(file)) for name, file in processor_files.items()}
              == recipe["processor_files_sha256"], "Live HF processor/model configuration changed")
    seed_everything(42, workers=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    # Shell handler writes this file even when torchrun is waiting on its child.
    signal_path = Path(os.environ["XR1_JOINT_SIGNAL_PATH"]).resolve()
    c.require(signal_path == root.parent / (root.name + ".STOP_REQUESTED"), "Stop path does not match run")
    health = build_health(root, recipe, started, signal_path)

    checkpoints = ModelCheckpoint(dirpath=str(root / "checkpoints"), filename="joint-{step:06d}",
                                  auto_insert_metric_name=False, save_top_k=-1, save_last="link",
                                  every_n_train_steps=cfg["trainer"]["checkpoint_every_n_train_steps"],
                                  save_weights_only=False, save_on_train_epoch_end=False)
    runner = MIMODEL.build(Config(cfg["model"]))
    datamodule = DATASETS.build(Config(cfg["data"]))
    trainer = Trainer(accelerator="gpu", devices=1, num_nodes=1,
                      strategy=DDPStrategy(find_unused_parameters=True), plugins=[TorchElasticEnvironment()],
                      precision=cfg["trainer"]["precision"], max_steps=cfg["trainer"]["max_steps"],
                      accumulate_grad_batches=cfg["trainer"]["accumulate_grad_batches"], use_distributed_sampler=False,
                      logger=CSVLogger(save_dir=str(root), name="metrics"),
                      callbacks=[health, checkpoints], enable_progress_bar=False, num_sanity_val_steps=0,
                      gradient_clip_val=cfg["trainer"]["gradient_clip_val"],
                      gradient_clip_algorithm=cfg["trainer"]["gradient_clip_algorithm"],
                      log_every_n_steps=10, default_root_dir=str(root))
    try:
        trainer.fit(runner, datamodule=datamodule)
        step = int(trainer.global_step)
        c.require(step > 0, "No completed update to checkpoint")
        path = root / "checkpoints" / f"joint-{step:06d}-graceful.ckpt"
        tmp = path.with_suffix(".pending")
        c.require(not path.exists() and not tmp.exists(), "Final checkpoint path already exists")
        trainer.save_checkpoint(str(tmp), weights_only=False)
        audit = torch.load(tmp, map_location="cpu", mmap=True, weights_only=False)
        c.require(validate_checkpoint(audit, runner.checkpoint_binding, report,
                                      names_by_group=runner.optimizer_order, optimizer_spec=opt) == step, "Final checkpoint cursor changed")
        del audit
        os.link(tmp, path)
        tmp.unlink()
        checksum = c.sha(path)
        c.write_sidecar(path, checksum)
        record = dict(schema="xr1-joint-expanded-final-receipt-v2", global_step=step, intended_steps=c.STEPS,
                      finished_target=step == c.STEPS, checkpoint=str(path), sha256=checksum,
                      cpu_receipt_sha256=c.sha(receipt_path), policy=c.PRIMARY,
                      slurm_job_id=int(os.environ["SLURM_JOB_ID"]),
                      stop_reason="target" if step == c.STEPS else health.termination or "trainer_stop",
                      startup_observation="COMPLETE" if health.startup_observed else "INTERRUPTED",
                      async_train=c.ASYNC_TRAIN, recipe_sha256=receipt["recipe_sha256"],
                      effective_config_sha256=receipt["effective_config_sha256"],
                      slurm_accounting="check allocation state separately")
        c.exclusive_json(root / "final_receipt.json", record)
        c.write_sidecar(root / "final_receipt.json")
        print("XR1_JOINT_FINAL_RECEIPT " + json.dumps(record, sort_keys=True), flush=True)
    finally:
        if trainer.train_dataloader is not None:
            loader = trainer.train_dataloader
            shutdown_loader(loader, getattr(loader, "_iterator", None))


if __name__ == "__main__":
    main()
