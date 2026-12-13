#!/usr/bin/env python3
"""Train either independently qualified H100 continuation and export evidence."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mibot.utils import joint_fk_contract as c
from mibot.utils.joint_fk_export import export_training
from tools.dispatch_joint_fk import cpu_completed
from tools.prepare_joint_fk import make_runner, verify_live_parent, verify_live_processor

p = c.parent


def publish_checkpoint(trainer, runner, root):
    import torch
    from mibot.utils import joint_fk_checkpoint as ck

    step = int(trainer.global_step)
    file = root / "checkpoints" / f"local-{step:06d}.ckpt"
    record = file.with_suffix(".json")
    if record.is_file():
        row = p.read(record)
        p.require(row["sha256"] == p.sha(file), "Previously published checkpoint hash changed")
        return row
    tmp = file.with_suffix(".pending")
    p.require(not file.exists() and not tmp.exists(), "Checkpoint path already claimed")
    trainer.save_checkpoint(str(tmp), weights_only=False)
    snapshot = torch.load(tmp, map_location="cpu", mmap=True, weights_only=False)
    p.require(ck.validate_checkpoint(snapshot, runner.checkpoint_binding, runner.policy_report,
                                     optimizer_spec=runner.optimizer_spec) == step, "Checkpoint cursor drift")
    del snapshot
    checksum = p.sha(tmp)
    os.link(tmp, file)
    tmp.unlink()
    p.write_sidecar(file, checksum)
    item = dict(run_id=runner.recipe["run_id"], local_step=step, parent_step=c.PARENT_STEP+step,
                file=file.relative_to(root).as_posix(), sha256=checksum, recipe_sha256=p.digest(runner.recipe))
    p.exclusive_json(record, item)
    return item


def progress(root, row):
    with (root / "progress.jsonl").open("a") as out:
        out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def build_callback(root, runner, recipe, prepared, marker, started):
    import torch
    from lightning.pytorch.callbacks import Callback
    from mibot.utils.joint_fk_replay import BoundedSampler, digest_indices
    from mibot.utils.tcp_expanded_policy import BASE_ROOTS, POLICIES, within

    def witness(param):
        flat = param.detach().view(-1)
        return flat[::max(1, flat.numel() // 8)][:8].float()

    def memory():
        return dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())

    class Health(Callback):
        reason = None
        first = None

        def request_stop(self, trainer):
            if marker.exists():
                self.reason = "slurm_stop_marker"
            elif time.time() >= started + recipe["cutoff_seconds"]:
                self.reason = "allocation_elapsed_cutoff"
            if self.reason:
                (root / "STOP_REQUESTED").touch(exist_ok=True)
                trainer.should_stop = True
            return self.reason

        def on_train_start(self, trainer, model):
            p.require(trainer.world_size == 1 and trainer.global_step == 0, "Training must start at local step zero")
            sampler = trainer.train_dataloader.sampler
            expected = p.read(prepared / "segment.json")
            p.require(isinstance(sampler, BoundedSampler) and len(trainer.train_dataloader) == c.STEPS
                      and str(torch.__version__) == p.read(prepared / "environment.json")["versions"]["torch"],
                      "Live replay loader or Torch environment differs")
            positions = np.fromiter(sampler, dtype="<i8")
            dataset = trainer.datamodule.train_set
            anchors = np.asarray(dataset.samples.indices, dtype="<i8")[positions]
            p.require(digest_indices(positions) == expected["positions_sha256"]
                      and digest_indices(anchors) == expected["anchors_sha256"], "Live segment differs")
            p.validate_normalizations({k: getattr(dataset, k) for k in ("mean", "std", "q01", "q99")},
                                      recipe["action_contract"]["normalization_sha256"])
            self.selected = dict(model.selected_parameters)
            self.initial = {n: witness(t).cpu() for n, t in self.selected.items()}
            self.frozen = {n: (t, t._version) for n, t in model.model.named_parameters() if not t.requires_grad}
            names = sorted(self.frozen)
            self.witness_names = sorted({names[i * (len(names) - 1) // 23] for i in range(24)})
            released = torch.load(p.BASE, map_location="cpu", mmap=True, weights_only=True)["module"]
            self.witnesses = {n: witness(released[f"model.{n}"]) for n in self.witness_names}
            del released
            self.check_frozen()
            p.exclusive_json(root / "initialization.json", model.initialization)
            torch.cuda.reset_peak_memory_stats()
            progress(root, dict(**c.cursor(0), fk_enabled=recipe["objective"]["fk_enabled"],
                                checkpoint_sha256=c.PARENT_SHA, **memory(),
                                required_updates_per_second=c.STEPS / max(1, started+recipe["cutoff_seconds"]-time.time())))
            self.request_stop(trainer)

        def check_frozen(self):
            current = dict(runner.model.named_parameters())
            p.require(set(current) == self.selected.keys() | self.frozen.keys(), "Live parameter inventory changed")
            for name, (t, version) in self.frozen.items():
                p.require(current[name] is t and not t.requires_grad and t.grad is None and t._version == version
                          and t.dtype == torch.bfloat16, f"Frozen parameter changed: {name}")
            for name in self.witness_names:
                p.require(torch.equal(witness(self.frozen[name][0]).cpu(), self.witnesses[name]),
                          f"Frozen released witness drift: {name}")

        def on_train_batch_start(self, trainer, model, batch, batch_idx):
            p.require(batch["action"].shape == (c.BATCH, 30, 60)
                      and batch["image_grid_thw"].shape[0] == c.BATCH * 2
                      and getattr(model, "_cpu_qualification_probe_slot", None) is None,
                      "Production H100 requires real batch24 with 48 views; CPU probe forbidden")
            if self.request_stop(trainer):
                return -1
            if self.first is None:
                self.first = time.monotonic()

        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            from mibot.models.runner.doosan_joint_fk_runner import diagnostics_due

            step = int(trainer.global_step)
            rate = step / max(.001, time.monotonic() - self.first)
            row = dict(**c.cursor(step), updates_per_second=rate, examples_per_second=rate*c.BATCH,
                       projected_finish_epoch=time.time()+(c.STEPS-step)/rate, **memory())
            row.update({name: float(value.detach()) for name, value in outputs.items()
                        if name.startswith("loss") or name in ("endpoint_weight", "fk_weight", "fk_enabled", "freq_contribution")})
            row["contributions"] = {name: float(outputs[name]) * weight for name, weight in
                                    (("loss_mse", .5), ("loss_freq", 1.), ("loss_l1", .5),
                                     ("loss_score", .5), ("loss_endpoint", .1))}
            if "loss_fk" in outputs:
                row["contributions"]["loss_fk"] = float(outputs["loss_fk"] * outputs["fk_weight"])
            if diagnostics_due(step - 1):
                self.check_frozen()
                by_module = {}
                for name, param in self.selected.items():
                    module = next(r for r in BASE_ROOTS + POLICIES[p.PRIMARY] if within(name, r))
                    stats = by_module.setdefault(module, dict(grad_squares=0., delta_squares=0., initial_squares=0.))
                    stats["grad_squares"] += model.gradient_audit[name]**2
                    stats["delta_squares"] += float((witness(param).cpu() - self.initial[name]).square().sum())
                    stats["initial_squares"] += float(self.initial[name].square().sum())
                telemetry = dict(row, **model.last_diagnostics, selected_gradient_norms=model.gradient_audit,
                                 modules=by_module, frozen_checked=len(self.frozen), initialized_from=c.PARENT_SHA)
                p.exclusive_json(root / f"telemetry-{step:06d}.json", telemetry)
            if step % 10 == 0 or step in (1, 16, 64):
                progress(root, row)
            if step % c.SAVE_EVERY == 0:
                publish_checkpoint(trainer, model, root)
            self.request_stop(trainer)

    return Health()


def run(args):
    import torch
    from lightning import Trainer, seed_everything
    from lightning.pytorch.loggers import CSVLogger
    from lightning.pytorch.plugins.environments import TorchElasticEnvironment
    from lightning.pytorch.strategies import DDPStrategy
    from mibot.data.datamodule.doosan_datamodule import shutdown_loader
    from mibot.utils.doosan_fk import verify_calibration
    from tools.train_joint_expanded import runtime_assets

    root = args.run_root.resolve()
    marker = Path(os.environ["XR1_JOINT_SIGNAL_PATH"])
    started = float(os.environ["XR1_JOINT_ALLOCATION_START"])
    p.require(root.parent == c.RUNS.resolve() and root.name in c.VARIANTS and marker == c.stop_marker(root)
              and os.getenv("SLURM_JOB_ID", "").isdigit() and c.ROOT == c.STAGED.resolve(),
              "Noncanonical or unqualified variant launch")
    p.require(os.getenv("XR1_JOINT_WALLTIME") == c.VARIANTS[root.name][1]
              and int(os.environ["XR1_JOINT_CUTOFF"]) == c.VARIANTS[root.name][2], "Allocation time binding drift")
    receipt_path = args.receipt.resolve(strict=True)
    prepared = receipt_path.parent.parent
    p.require(prepared == c.PREPARATION.resolve(), "Use the shared independent preparation")
    root.mkdir(exist_ok=False)
    (root / "checkpoints").mkdir()
    trainer = runner = None
    try:
        recipe, receipt = c.validate_receipt(receipt_path, root.name, args.source_sha256)
        cpu_completed(receipt["slurm_job_id"])
        p.exclusive_json(root / "run_binding.json", dict(
            receipt_sha256=p.sha(receipt_path), recipe_sha256=receipt["recipe_sha256"], source_sha256=args.source_sha256,
            run_id=root.name, parent_checkpoint_sha256=c.PARENT_SHA, slurm_job_id=int(os.environ["SLURM_JOB_ID"]),
            allocation_epoch=started, walltime=recipe["walltime"], allocation_seconds=recipe["allocation_seconds"],
            cutoff_seconds=recipe["cutoff_seconds"], reserve_seconds=recipe["reserve_seconds"], target=c.cursor(c.STEPS)))
        if marker.exists() or time.time() >= started + recipe["cutoff_seconds"]:
            p.exclusive_json(root / "final_receipt.json", dict(status="STOPPED_BEFORE_START", **c.cursor(0)))
            p.write_sidecar(root / "final_receipt.json")
            return
        parent_receipt = verify_live_parent()
        runtime_assets(c.PARENT_RECEIPT.parent)
        p.require(torch.cuda.device_count() == 1 and recipe["accelerator"] in torch.cuda.get_device_name(0),
                  "Exactly one H100 required per variant")
        p.require(os.getenv("HF_HUB_OFFLINE") == os.getenv("TRANSFORMERS_OFFLINE") == "1"
                  and os.getenv("XR1_DOOSAN_ZIP_CACHE_ROOT") == str(p.CACHE)
                  and os.getenv("MAX_LENGTH") == "12288" and os.getenv("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
                  "Training environment differs")
        seed_everything(42, workers=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        parent_cfg = p.read(prepared / "effective_config.json")
        _, data = p.validate_model_data(parent_cfg)
        parent_recipe = p.read(prepared / "parent_recipe.json")
        verify_live_processor(parent_recipe, parent_receipt)
        chain = None
        if recipe["objective"]["fk_enabled"]:
            _, chain = verify_calibration(prepared / "calibration.json", recipe["files"]["calibration.json"])
        spec = dict(recipe=recipe, chain=chain, scales=p.read(prepared / "fk_scales.json"),
                    draws=np.load(prepared / "segment_draws.npy", mmap_mode="r", allow_pickle=False),
                    mean=data["mean"], std=data["std"], parent_recipe=parent_recipe,
                    inventory=p.read(prepared / "policy_inventories.json")[p.PRIMARY],
                    optimizer_contract=p.read(prepared / "optimizer_contract.json"),
                    parent_checkpoint=str(c.PARENT_CKPT),
                    parent_tensor_sha256=p.read(prepared / "parent_verification.json")["tensor_sha256"],
                    config_sha256=recipe["effective_config_sha256"])
        runner, dm = make_runner(parent_cfg, spec, recipe["cutoff_seconds"],
                                 approved_config=p.read(prepared / f"effective_config-{root.name}.json"))
        health = build_callback(root, runner, recipe, prepared, marker, started)
        trainer = Trainer(accelerator="gpu", devices=1, num_nodes=1, max_epochs=1,
                          strategy=DDPStrategy(find_unused_parameters=True), plugins=[TorchElasticEnvironment()],
                          precision="bf16-mixed", max_steps=c.STEPS, accumulate_grad_batches=1,
                          use_distributed_sampler=False, logger=CSVLogger(save_dir=str(root), name="metrics"),
                          callbacks=[health], enable_checkpointing=False, enable_progress_bar=False,
                          num_sanity_val_steps=0, gradient_clip_val=1., gradient_clip_algorithm="norm",
                          log_every_n_steps=10, default_root_dir=str(root))
        trainer.fit(runner, datamodule=dm)
        step = int(trainer.global_step)
        p.require(step == c.STEPS or health.reason is not None, "Trainer stopped without a qualified cutoff")
        checkpoint = publish_checkpoint(trainer, runner, root) if step else None
        p.exclusive_json(root / "final_receipt.json", dict(
            status="COMPLETE" if step == c.STEPS else "GRACEFUL_STOP", run_id=root.name, **c.cursor(step),
            reason=health.reason or "target", checkpoint=checkpoint, cpu_receipt_sha256=p.sha(receipt_path),
            first64_complete=(root / "telemetry-000064.json").exists(),
            candidate_records=[p.read(f) for f in sorted((root / "checkpoints").glob("local-*.json"))]))
        p.write_sidecar(root / "final_receipt.json")
    except Exception as exc:
        saved = sorted((root / "checkpoints").glob("local-*.json"))
        p.exclusive_json(root / "failure.json", dict(
            type=type(exc).__name__, error=str(exc), last_good_checkpoint=p.read(saved[-1]) if saved else None,
            diagnostics=getattr(runner, "last_diagnostics", {})))
        try:
            export_training(root, prepared, root.name)
        except Exception as export_error:
            print(f"Failure evidence export also failed: {export_error}", file=sys.stderr, flush=True)
        raise
    finally:
        try:
            if trainer is not None and trainer.train_dataloader is not None:
                loader = trainer.train_dataloader
                shutdown_loader(loader, getattr(loader, "_iterator", None))
        finally:
            if (root / "final_receipt.json").exists() and not (root / "failure.json").exists():
                export_training(root, prepared, root.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--source-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
