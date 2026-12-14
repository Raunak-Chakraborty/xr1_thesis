#!/usr/bin/env python3
"""Run one prequalified continuation in its own one-H100 allocation."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_operations import (
    atomic_publish, evidence_zip, stop_marker, training_environment, validate_preparation,
)

p = c.parent


def publish(root, step, runner, trainer, final=False):
    import torch
    from mibot.utils.tcp_continuation_checkpoint import validate_checkpoint

    label = f"local-{step:06d}" + ("-graceful" if final else "")
    target = root / "checkpoints" / f"{label}.ckpt"
    temp = target.with_suffix(".pending")
    p.require(not (target.exists() or temp.exists()), "Existing checkpoint or pending artifact")
    checkpoint = runner.checkpoint(step, trainer.optimizers[0], trainer.lr_scheduler_configs[0].scheduler)
    torch.save(checkpoint, temp)
    audited = torch.load(temp, map_location="cpu", mmap=True, weights_only=False)
    p.require(validate_checkpoint(audited, runner.recipe, runner.report) == step, "Saved checkpoint cursor differs")
    del audited
    checksum = p.sha(temp)
    atomic_publish(temp, target)
    record = dict(label=label, step=step, exposure=c.PARENT_STEP + step, file=target.name, sha256=checksum,
                  recipe_sha256=p.digest(runner.recipe), calibration=checkpoint["calibration"],
                  run_id=runner.recipe["run_id"], graceful=final)
    p.exclusive_json(target.with_suffix(".json"), record)
    p.write_sidecar(target.with_suffix(".json"))
    return record


def audit_jsonl(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def training_callback(root, runner, started):
    import torch
    from lightning.pytorch.callbacks import Callback

    class Health(Callback):
        reason = None
        ratios = []
        first_update_at = None
        frozen = None

        def on_train_start(self, trainer, model):
            p.require(trainer.world_size == 1 and trainer.precision == "bf16-mixed"
                      and len(trainer.train_dataloader) == c.STEPS, "Training strategy/replay drift")
            self.frozen = runner.frozen_snapshot()
            self.stop(trainer)

        def stop(self, trainer):
            if stop_marker(root).exists():
                self.reason = "USR1"
            elif time.time() - started >= runner.recipe["objective"]["cutoff"]:
                self.reason = "allocation_cutoff"
            if self.reason:
                trainer.should_stop = True

        def on_train_batch_start(self, trainer, model, batch, batch_idx):
            # Avoid beginning another update when Slurm signals between callbacks.
            self.stop(trainer)
            if self.reason:
                return -1

        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            step = int(trainer.global_step)
            row = runner.objective.record
            p.require(row["step"] == step, "Reported loss and completed optimizer update disagree")
            self.ratios.append(row["effective_ratio"])
            if self.first_update_at is None:
                self.first_update_at = time.time()
            now = time.time()
            speed = (step - 1) / max(1e-6, now - self.first_update_at)
            if step <= 65 or step == c.RAMP or step % c.SAVE == 0:
                row = dict(row, selected_gradients=runner.gradient_audit, calibration=runner.objective.calibration.receipt())
            if step in (1, 64, 65, c.RAMP) or step % c.SAVE == 0:
                p.require(runner.frozen_snapshot() == self.frozen, "Frozen release parameter changed")
                row["frozen_integrity"] = "verified"
            if step <= 65 or step % 20 == 0:
                p50, p90 = np.quantile(self.ratios, [.5, .9]).tolist()
                audit_jsonl(root / "progress.jsonl", row | dict(
                    completed_step=step, exposure_step=c.PARENT_STEP + step,
                    elapsed_s=now - started, seconds_per_step=1 / speed if speed else None,
                    projected_finish_unix=now + (c.STEPS - step) / speed if speed else None,
                    ratio_summary=dict(p50=p50, p90=p90, max=max(self.ratios)),
                    gpu_peak_bytes=torch.cuda.max_memory_allocated()))
            if step % c.SAVE == 0:
                publish(root, step, runner, trainer)
            self.stop(trainer)

    return Health()


def run(prepared, root, approved_common):
    root, prepared = root.resolve(), prepared.resolve(strict=True)
    run_id = root.name
    p.require(root.parent == c.RUNS.resolve() and run_id in c.VARIANTS
              and os.getenv("SLURM_JOB_ID", "").isdigit(), "Use a dedicated Slurm variant run root")
    root.mkdir(exist_ok=False)
    (root / "checkpoints").mkdir()
    try:
        training_environment()
        p.require(p.sha(prepared / "common.json") == approved_common, "Selected preparation changed after dispatch")
        common, recipes = validate_preparation(prepared, live=True, all_files=True)
        for key, stamp, checksum in ((p.BASE, "base_stamp", p.BASE_SHA),
                                     (c.PARENT_CHECKPOINT, "parent_stamp", p.MUON48_SHA)):
            p.require(p.sha(key) == checksum and p.file_stamp(key) == common[stamp], f"Runtime checksum mismatch: {key}")
        recipe = recipes[run_id]
        p.require(Path(os.environ["HF_HOME"]).resolve() == Path(common["hf_home"]), "Wrong offline HF cache")
        p.exclusive_json(root / "run.json", dict(run_id=run_id, job_id=int(os.environ["SLURM_JOB_ID"]),
                         common_sha256=p.sha(prepared / "common.json"), recipe_sha256=p.digest(recipe)))

        import torch
        from lightning import Trainer, seed_everything
        from lightning.pytorch.plugins.environments import TorchElasticEnvironment
        from lightning.pytorch.strategies import DDPStrategy
        from mmengine import Config, DATASETS
        import mibot.data
        from mibot.data.datamodule.doosan_datamodule import shutdown_loader
        from mibot.models.runner.doosan_tcp_continuation_runner import DoosanTCPContinuationRunner
        from mibot.utils.tcp_continuation_loader import attach
        from tools.prepare_tcp_continuation import load_arrays

        p.require(torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0),
                  "Production requires exactly one H100")
        p.require({name: p.sha(path) for name, path in p.processor_file_paths(Path(common["hf_home"])).items()}
                  == recipe["processor_files_sha256"], "Live processor resolution drift")
        seed_everything(42, workers=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        config = p.read(prepared / "effective_config.json")
        data = config["data"]["params"]["train_datasets"]
        p.normalizations(data)
        dm = DATASETS.build(Config(config["data"]))
        attach(dm, *load_arrays(prepared), p.read(prepared / "coverage.json"))
        runner = DoosanTCPContinuationRunner(config["model"]["params"], p.read(prepared / "policy.json"))
        runner.configure_model()
        p.require(runner.parent_masters == p.read(prepared / "parent_masters.json"), "CPU/GPU initial masters differ")
        runner.arm(recipe, data["mean"], data["std"])
        health = training_callback(root, runner, float(os.environ["XR1_TCP_ALLOCATION_START"]))
        trainer = Trainer(accelerator="gpu", devices=1, num_nodes=1,
                          strategy=DDPStrategy(find_unused_parameters=True), plugins=[TorchElasticEnvironment()],
                          precision="bf16-mixed", max_steps=c.STEPS, max_epochs=1, accumulate_grad_batches=1,
                          use_distributed_sampler=False, gradient_clip_val=c.CLIP, gradient_clip_algorithm="norm",
                          logger=False, callbacks=[health], enable_progress_bar=False, enable_checkpointing=False,
                          num_sanity_val_steps=0, default_root_dir=str(root), enable_model_summary=False)
        try:
            trainer.fit(runner, datamodule=dm)
            step = int(trainer.global_step)
            p.require(step > 0 and runner.frozen_snapshot() == health.frozen, "No valid completed optimizer update")
            final = publish(root, step, runner, trainer, final=True)
            reason = "target" if step == c.STEPS else health.reason
            p.require(reason is not None, "Trainer stopped without a durable stop reason")
            p.exclusive_json(root / "final_receipt.json", final | dict(
                reason=reason, target_reached=step == c.STEPS, calibration_finalized=step >= c.FINALIZE,
                startup_observed=step >= 64, parent=p.MUON48_SHA, slurm_job_id=int(os.environ["SLURM_JOB_ID"])))
            p.write_sidecar(root / "final_receipt.json")
        finally:
            loader = trainer.train_dataloader
            if loader is not None:
                shutdown_loader(loader, getattr(loader, "_iterator", None))
    except BaseException as exc:
        import traceback
        p.exclusive_json(root / "failure.json", dict(type=type(exc).__name__, detail=str(exc),
                         traceback=traceback.format_exc()))
        raise
    finally:
        allowed = {".json", ".jsonl", ".sha256", ".log", ".txt"}
        evidence_zip(root / "training-evidence.zip",
                     {path.relative_to(root).as_posix(): path for path in root.rglob("*")
                      if path.is_file() and path.suffix in allowed
                      and path.name != "training-evidence.zip.sha256"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--common-sha256", required=True)
    args = parser.parse_args()
    run(args.preparation, args.run_root, args.common_sha256)
