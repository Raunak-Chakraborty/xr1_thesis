#!/usr/bin/env python3
"""Independent full-weight CPU qualification for the matched continuations."""
import argparse
import copy
import gc
import importlib.metadata
import os
import resource
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mibot.utils import joint_fk_contract as c

p = c.parent



class QualificationStages:
    def __init__(self):
        self.stage = ""
        self.capability = ""

    def enter(self, stage, capability):
        self.stage, self.capability = stage, capability
        print(f"CPU_QUALIFICATION_STAGE {stage} peak_self_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} capability={capability}", flush=True)

    def failure(self, exc):
        return dict(status="FAIL", stage=self.stage, required_capability=self.capability,
                    missing_module=getattr(exc, "name", None) if isinstance(exc, ModuleNotFoundError) else None,
                    exception_module=type(exc).__module__, type=type(exc).__name__, error=str(exc),
                    traceback=traceback.format_exc(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def probe_cpu_kernels(stages):
    """Probe the installed operators used by the full model before reading the population."""
    import torch

    stages.enter("cpu_bf16_sdpa_autocast_fft", "PyTorch CPU BF16 autocast, SDPA backward and FP32 rFFT")
    x = torch.linspace(-1, 1, 128, dtype=torch.float32).reshape(1, 1, 8, 16).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        attn = torch.nn.functional.scaled_dot_product_attention(x, x, x)
        p.require(attn.device.type == "cpu" and attn.dtype == torch.bfloat16, "CPU autocast did not select BF16 SDPA")
        torch.fft.rfft(attn.float(), dim=-1).abs().sum().backward()
    p.require(torch.isfinite(x.grad).all().item(), "Nonfinite CPU SDPA/FFT gradient")

    stages.enter("import_cpu_qwen_liger", "production Transformers, Qwen3VL and installed Liger modules")
    from mibot.models.VLM import qwen3vl
    from mibot.utils.joint_fk_cpu_reference import CPUReferenceRMSNorm, cpu_reference_rope
    p.require(not torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
              "CPU reference backend must not be installed in a CUDA process")
    qwen3vl.Qwen3VLTextRMSNorm = CPUReferenceRMSNorm
    qwen3vl.apply_rotary_pos_emb = cpu_reference_rope
    Qwen3VLTextRMSNorm = qwen3vl.Qwen3VLTextRMSNorm
    apply_rotary_pos_emb = qwen3vl.apply_rotary_pos_emb

    stages.enter("cpu_reference_rms_norm", "Torch reference RMSNorm CPU BF16 forward and backward")
    x = x.detach().to(torch.bfloat16).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        norm = Qwen3VLTextRMSNorm(16, eps=1e-6).to(device="cpu", dtype=torch.bfloat16)
        norm(x).float().sum().backward()
    p.require(torch.isfinite(x.grad).all().item(), "Nonfinite CPU reference RMSNorm gradient")

    stages.enter("cpu_reference_rotary", "Torch reference RoPE CPU BF16 forward and backward")
    query = x.detach().clone().requires_grad_()
    key = x.detach().clone().requires_grad_()
    angle = torch.linspace(-1, 1, 128).reshape(1, 8, 16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        q, k = apply_rotary_pos_emb(query, key, angle.cos().bfloat16(), angle.sin().bfloat16())
        (q.float().sum() + k.float().sum()).backward()
    p.require(all(torch.isfinite(t.grad).all().item() for t in (query, key)), "Nonfinite CPU reference RoPE gradient")

def verify_live_parent(*, original_validator=False):
    p.require(p.sha(p.BASE) == p.BASE_SHA and p.sha(c.PARENT_CKPT) == c.PARENT_SHA,
              "Released base or pinned Joint12k checkpoint bytes changed")
    path = p.verify_sidecar(c.PARENT_RECEIPT)
    receipt = p.read(path)
    p.require(receipt["source_sha256"] == c.PARENT_SOURCE and receipt["schedule_sha256"] == c.CANDIDATE_SHA
              and receipt["base_sha256"] == p.BASE_SHA, "Wrong parent receipt")
    p.verify_source(p.STAGED.resolve(strict=True), c.PARENT_SOURCE)
    if original_validator:
        tool = p.STAGED / "xr1/tools/prepare_joint_expanded.py"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(p.STAGED / "xr1"), os.environ["XR1_ADDONS"])))
        subprocess.run([sys.executable, "-B", str(tool), "verify-snapshot", "--source-sha256", c.PARENT_SOURCE],
                       env=env, cwd=p.STAGED, check=True)
        subprocess.run([sys.executable, "-B", str(tool), "validate-only", "--receipt", str(path),
                        "--checkpoint", str(c.PARENT_CKPT)], env=env, cwd=p.STAGED, check=True)
    return receipt


def verify_live_processor(parent_recipe, parent_receipt):
    hf_home = Path(os.environ["HF_HOME"]).resolve(strict=True)
    p.require(hf_home == Path(parent_receipt["hf_home"]).resolve(strict=True)
              and {name: p.sha(file) for name, file in p.processor_file_paths(hf_home).items()}
              == parent_recipe["processor_files_sha256"], "Live offline processor/config differs from the parent")


def config_for_variant(parent_cfg, spec, cutoff):
    cfg = copy.deepcopy(parent_cfg)
    params, _ = p.validate_model_data(cfg)
    cfg["model"]["type"] = "DoosanJointFKRunner"
    params["model"]["type"] = "xr1_joint_fk_from12k"
    params["joint_fk"] = spec
    cfg["data"]["type"] = "DoosanJointFKDataModule"
    # The inherited dataset constructor uses max_steps * batch * world_size
    # to construct the FULL parent sample table. The bounded sampler alone
    # controls local iteration length; only the Trainer receives c.STEPS.
    p.require(cfg["data"]["params"]["max_steps"] == c.PARENT_DATA_STEPS,
              "Parent dataset population horizon changed")
    cfg["trainer"].update(max_steps=c.STEPS, stop_after_seconds=cutoff)
    return cfg


def make_runner(parent_cfg, spec, cutoff, *, approved_config=None):
    from mmengine import Config, DATASETS
    import mibot.data.datamodule.doosan_joint_fk_datamodule
    import mibot.models.runner.doosan_joint_fk_runner
    from mibot.models import MIMODEL

    # Keep mmap arrays, paths and chain objects out of mmengine's Config conversion.
    cfg = config_for_variant(parent_cfg, {}, cutoff)
    p.require(approved_config is None or approved_config == cfg, "Live continuation effective configuration drift")
    model = Config(cfg["model"]).to_dict()
    model["params"]["joint_fk"] = spec
    return MIMODEL.build(model), DATASETS.build(Config(cfg["data"]))


def validate_pack(dm, parent_cfg, draws, out):
    import torch
    import torch.distributed as dist
    from mmengine import Config, DATASETS
    from mibot.data.datamodule.doosan_datamodule import shutdown_loader
    from mibot.data.datasets.doosan_joint_dataset import DoosanJointExpandedDataset, episode_sample_targets
    from mibot.utils.doosan_action_contract import ACTION_EPS
    from mibot.utils.joint_fk_loss import AUX, ROWS, eligible_rows
    from mibot.utils.joint_fk_replay import digest_indices

    dm.setup("fit")
    p.require(int(dm.params.max_steps) == c.PARENT_DATA_STEPS
              and len(dm.train_set) == dm.train_set.max_samples == c.POPULATION,
              "Continuation must construct the full parent dataset table")
    print(f"FULL_PARENT_DATASET_TABLE=PASS steps={c.PARENT_DATA_STEPS} samples={len(dm.train_set)}", flush=True)
    loader = iterator = None
    with TemporaryDirectory(dir=out) as rendezvous:
        dist.init_process_group("gloo", init_method=(Path(rendezvous) / "gloo").as_uri(), rank=0, world_size=1)
        try:
            loader = dm.train_dataloader()
            positions = np.fromiter(loader.sampler, dtype="<i8")
            p.require(len(loader) == c.STEPS and np.array_equal(positions, draws[:, 0])
                      and loader.in_order and loader.num_workers == p.WORKERS, "Production bounded loader drift")
            iterator = iter(loader)
            batch = next(iterator)
        finally:
            shutdown_loader(loader, iterator)
            dist.destroy_process_group()
    parent_dm = DATASETS.build(Config(parent_cfg["data"]))
    parent_dm.setup("fit")
    old_ds = parent_dm.train_set
    p.require(type(old_ds) is DoosanJointExpandedDataset, "Expected original production dataset")
    baseline = parent_dm.collate_fn([old_ds[int(i)] for i in draws[:c.BATCH, 0]])
    p.require(set(baseline) == set(batch) - set(AUX), "Production input keys drift")
    for key, value in baseline.items():
        equal = torch.equal(value, batch[key]) if isinstance(value, torch.Tensor) else value == batch[key]
        p.require(equal, f"Original production payload changed: {key}")
    p.require(batch["image_grid_thw"].shape[0] == 48 and batch["action"].shape == (24, 30, 60)
              and batch["state"].shape == (24, 1, 60) and np.array_equal(batch[AUX[2]].numpy(), draws[:24, :4]),
              "Wrong real production batch or auxiliaries")
    for i, index in enumerate(draws[:24, 0]):
        sample = old_ds.samples[int(index)]
        record = old_ds._record(sample["file"])
        obj = old_ds._read_json(sample["file"])
        frame = sample["frame_index"]
        target, _ = episode_sample_targets(obj, frame, record["num_frames"] - 1, old_ds._validity.slice(record),
                                           terminal_gripper=True)
        p.require(np.array_equal(batch[AUX[0]][i].numpy(), obj["proprios"]["joint_pos"][frame])
                  and np.array_equal(batch[AUX[1]][i].numpy(), target[list(ROWS), :6]), "Raw production rows drift")
    mean = np.asarray(old_ds.mean, dtype=np.float32)[list(ROWS), :6]
    scale = np.asarray(old_ds.std, dtype=np.float32)[list(ROWS), :6] + ACTION_EPS
    decoded = batch["action"][:, ROWS, :6].double().numpy() * scale + mean
    eligible = eligible_rows(batch["action_mask"]).numpy()
    error = np.abs(decoded - batch[AUX[1]].numpy())[eligible]
    p.require(error.size and np.isfinite(error).all() and error.max() < 1e-6,
              "Normalized production labels failed the raw-action round trip")
    return batch, dict(batch_views=48, packed_tokens=int(batch["input_ids"].shape[1]),
                       round_trip_max_rad=float(error.max()), round_trip_rms_rad=float(np.sqrt((error**2).mean())),
                       positions_sha256=digest_indices(positions), original_payload_exact=True,
                       dataset_population_steps=c.PARENT_DATA_STEPS, dataset_population_draws=len(dm.train_set),
                       bounded_loader_batches=c.STEPS)


def gradient_calibration(runner, probe, full_batch, plan, validity, scales, out):
    import random
    import torch
    from mibot.models.VLA.XR1_joint import xr1_joint_expanded
    from mibot.models.runner.doosan_joint_fk_runner import seed_update
    from mibot.utils.doosan_joint_validity import read_episode
    from mibot.utils.joint_fk_loss import AUX, CartesianObjective, ROWS, output_gradient_norm
    from mibot.utils.joint_fk_cpu_reference import perturbation_context, perturbation_gradients
    from mibot.data.datasets.doosan_joint_dataset import episode_sample_targets

    model = runner.model.train()
    model.endpoint_objective.step = c.PARENT_STEP
    model.cartesian_step = 0
    p.require(model.cartesian_objective is None, "CPU exact parity requires the coefficient-zero branch")
    seed_update(0)
    # Compare under identical autograd and autocast modes. no_grad can select
    # a different optimized operator path. Drop the reference graph immediately.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        old = {k: v.detach() for k, v in xr1_joint_expanded.forward(
            model, {k: v for k, v in probe.items() if k not in AUX}, return_loss=True).items()}
    old_rng = torch.random.get_rng_state()
    old_python = random.getstate()
    seed_update(0)
    model.calibration_capture = True
    with torch.autocast("cpu", dtype=torch.bfloat16):
        new = model(probe, return_loss=True)
    model.calibration_capture = False
    p.require(set(old) == set(new) and all(torch.equal(old[k], new[k]) for k in old)
              and torch.equal(old_rng, torch.random.get_rng_state()) and old_python == random.getstate(),
              "Coefficient-zero parent/continuation exact parity failed")
    noisy, timestep, pred, action, mask, q, delta = model.calibration_inputs
    model.calibration_inputs = None
    objective = CartesianObjective(runner.spec["chain"], runner.spec["mean"], runner.spec["std"], scales, 0.)

    def measure(velocity, mse, fields):
        xt, t, valid, observation, raw = fields
        loss = objective(xt, t, velocity, valid, observation, raw, 0)["loss_fk"]
        return dict(weighted_mse_grad=output_gradient_norm(.5*mse, velocity),
                    fk_grad=output_gradient_norm(loss, velocity, retain_graph=False))

    cases = {"warm_start": measure(pred, new["loss_mse"], (noisy, timestep, mask, q, delta))}
    del new, pred, noisy, timestep, action, mask, q, delta, old
    gc.collect()
    action, mask, q, delta = perturbation_context(full_batch, c.REPEAT)

    def perturb(normalized, valid, observation, raw, residual):
        return perturbation_gradients(objective, normalized, valid, observation, raw, residual,
                                      model.motion_focus_loss)

    cases["small_residual"] = perturb(action, mask, q, delta, .01)
    cases["large_residual"] = perturb(action, mask, q, delta, 1.)
    quiet = scales["quiet_fixture"]
    rec, frame = plan.records[quiet["episode"]], quiet["frame"]
    obj = read_episode(p.TRAIN, rec)
    raw, valid = episode_sample_targets(obj, frame, rec["num_frames"] - 1, validity.slice(rec), terminal_gripper=True)
    from mibot.utils.doosan_joint_action import normalize_joint_targets
    norm = normalize_joint_targets(raw, valid, runner.spec["mean"], runner.spec["std"])
    cases["quiet"] = perturb(torch.from_numpy(norm)[None], torch.from_numpy(valid)[None],
                             torch.tensor(obj["proprios"]["joint_pos"][frame], dtype=torch.float64)[None],
                             torch.from_numpy(raw[list(ROWS), :6])[None], .01)
    maximum = c.coefficient(cases)
    p.exclusive_json(out / "gradient_calibration.json", dict(
        cases=cases, maximum=maximum, train_only=True, quiet_identity=quiet,
        warm_start_batch=c.CPU_PROBE_BATCH, perturbation_batch=c.BATCH, training_repeat=c.REPEAT,
        warm_start_sample_identity=probe[AUX[2]][0].tolist(),
        perturbation_normalized={"small_residual": .01, "large_residual": 1., "quiet": .01},
        scope="output_velocity_weighted_flow_mse_and_balanced_cartesian_fk"))
    return maximum


def full_weight_gate(runner, dm, parent_cfg, draws, plan, validity, scales, out, common, stages):
    import torch
    from lightning import Trainer
    from lightning.pytorch.callbacks import Callback
    from lightning.pytorch.plugins.environments import LightningEnvironment
    from torch.utils.data import DataLoader
    from mibot.utils import joint_fk_checkpoint as ck
    from mibot.utils.tcp_expanded_policy import inventories
    from mibot.utils.joint_fk_loss import AUX
    from mibot.utils.joint_fk_cpu_reference import select_probe_slot, extract_packed_probe

    stages.enter("production_batch24_pack", "real offline processor, train cache, gloo and original batch24 loader")
    batch, proof = validate_pack(dm, parent_cfg, draws, out)
    slot = select_probe_slot(batch, c.BATCH)
    probe = extract_packed_probe(batch, slot, c.BATCH)
    # Independently re-run the real processor on the exact same real sample.
    direct = dm.collate_fn([dm.train_set[int(draws[slot, 0])]])
    p.require(set(direct) == set(probe) and all(
        torch.equal(direct[k], probe[k]) if isinstance(probe[k], torch.Tensor) else direct[k] == probe[k]
        for k in probe), "Extracted CPU sample differs from independently packed original sample")
    del direct
    identity = probe[AUX[2]][0].tolist()
    p.require(identity == draws[slot, :4].tolist(), "CPU probe sample identity differs from first batch24")
    p.exclusive_json(out / "production_batch24_pack.json", dict(
        **proof, packed_batch=c.BATCH, probe_slot=slot, probe_identity=identity,
        probe_repack_exact=True, probe_tokens=int(probe["input_ids"].shape[1]),
        probe_views=int(probe["image_grid_thw"].shape[0])))
    print(f"PRODUCTION_BATCH24_PACKED=PASS tokens={proof['packed_tokens']}; CPU_PROBE_BATCH=1 slot={slot} tokens={probe['input_ids'].shape[1]}", flush=True)
    runner._cpu_qualification_probe_slot = slot
    # Keep the actual batch24 only for small output-gradient calculations, not a full-model graph.
    # Dataset/cache objects can be released before creating the full-weight model.
    dm.train_set = None
    gc.collect()
    stages.enter("released_model_and_selected_masters", "CPU allocation and released/Joint12k weight restore")
    runner.configure_model()
    p.require(all(t.device.type == "cpu" and t.dtype == (torch.float32 if t.requires_grad else torch.bfloat16)
                  for t in runner.model.parameters()), "CPU warm-start device or master dtype changed")
    print("FULL_RELEASED_CPU_WARM_START=PASS", flush=True)
    stages.enter("bounded_full_weight_forward_and_fk_calibration", "one real two-camera sample through full Qwen/DiT, plus batch24/repeat4 output gradient checks")
    maximum = gradient_calibration(runner, probe, batch, plan, validity, scales, out)
    del batch
    gc.collect()
    expected_routes = {"muon_hidden_matrix": 147075072, "adamw_decay": 98113024, "adamw_no_decay": 46848}
    route_totals = {group: sum(np.prod(row["shape"]).item() for row in runner.policy_report["rows"]
                               if row["group"] == group) for group in expected_routes}
    p.require(route_totals == expected_routes and inventories(runner.model)[p.PRIMARY] == runner.policy_report,
              "CPU live routing inventory drift")
    frozen = {name: (t, t._version) for name, t in runner.model.named_parameters() if not t.requires_grad}
    runs, checkpoints = {}, {}

    class Capture(Callback):
        def on_train_batch_start(self, trainer, model, batch, batch_idx):
            p.require(trainer.strategy.root_device.type == "cpu" and trainer.precision == "bf16-mixed"
                      and trainer.world_size == 1, "CPU Lightning strategy or precision drift")
            p.require(batch["action"].shape == (c.CPU_PROBE_BATCH, 30, 60), "Unexpected full-weight CPU probe batch")
            stages.enter(f"{model.recipe['run_id']}_forward", "real BF16 single-sample loss and diagnostic kernels on CPU")

        def on_before_backward(self, trainer, model, loss):
            stages.enter(f"{model.recipe['run_id']}_backward", "real CPU mixed-precision backbone and DiT gradients")

        def on_before_optimizer_step(self, trainer, model, optimizer):
            stages.enter(f"{model.recipe['run_id']}_optimizer", "all 75 FP32 gradients, CPU clip and pinned Muon/AdamW update")

        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            p.require(trainer.global_step == 1 and len(model.gradient_audit) == 75
                      and ("loss_fk" in outputs) == model.recipe["objective"]["fk_enabled"],
                      "CPU trainer failed to execute the declared objective/update")
            for name, (tensor, version) in frozen.items():
                p.require(tensor.grad is None and tensor._version == version and tensor.dtype == torch.bfloat16,
                          f"Frozen production CPU parameter changed: {name}")

    for run_id in c.VARIANTS:
        stages.enter(f"{run_id}_lightning_setup", "single CPU Lightning strategy and fresh pinned optimizer")
        if runs:
            runner.zero_grad(set_to_none=True)
            runner.initialize_selected()
        # The independent smoke checkpoint uses a provisional binding. Final
        # recipes bind the published evidence after both paths have passed.
        runner.recipe = c.recipe("0" * 64, common, run_id, maximum)
        runner.spec["config_sha256"] = common["variant_config_sha256"][run_id]
        runner.recipe["files"] = {"segment_draws.npy": p.sha(out / "segment_draws.npy")}
        runner.set_cartesian(runner.recipe["objective"]["fk_maximum"])
        trainer = Trainer(accelerator="cpu", devices=1, precision="bf16-mixed", max_steps=1, max_epochs=1,
                          accumulate_grad_batches=1, use_distributed_sampler=False, logger=False,
                          callbacks=[Capture()], plugins=[LightningEnvironment()], enable_checkpointing=False, enable_progress_bar=False,
                          gradient_clip_val=1., gradient_clip_algorithm="norm", num_sanity_val_steps=0,
                          default_root_dir=str(out), enable_model_summary=False)
        loader = DataLoader([probe], batch_size=None, collate_fn=dict)
        print(f"FULL_WEIGHT_CPU_TRAINER_START {run_id} batch=1", flush=True)
        trainer.fit(runner, train_dataloaders=loader)
        stages.enter(f"{run_id}_checkpoint", "compact CPU checkpoint, optimizer buffers, counters and exact restore")
        with TemporaryDirectory(dir=out) as scratch:
            file = Path(scratch) / "smoke.ckpt"
            trainer.save_checkpoint(str(file))
            saved = torch.load(file, map_location="cpu", mmap=True, weights_only=False)
            p.require(ck.validate_checkpoint(saved, runner.checkpoint_binding, runner.policy_report,
                                             optimizer_spec=runner.optimizer_spec, cuda_rng_devices=0) == 1,
                      "CPU full-state checkpoint validation failed")
            ck.restore_validator(saved, runner.checkpoint_binding, runner.policy_report,
                                 optimizer_spec=runner.optimizer_spec, cuda_rng_devices=0, inspect_optimizer=False)
            runner.load_state_dict(saved["state_dict"])
            p.require(ck.tensor_checksums(runner.state_dict()) == saved["joint_fk_tensor_sha256"],
                      "CPU offline selected-master restore changed checkpoint bytes")
            runs[run_id] = dict(gradient_norms=runner.gradient_audit, loss_audit=runner.last_diagnostics,
                                initial_tensor_sha256=runner.initialization["tensor_sha256"],
                                checkpoint_tensors=saved["joint_fk_tensor_sha256"])
            checkpoints[run_id] = runner.checkpoint_binding
            other = dict(runner.checkpoint_binding, run_id=next(x for x in c.VARIANTS if x != run_id))
            try:
                ck.validate_checkpoint(saved, other, runner.policy_report, optimizer_spec=runner.optimizer_spec,
                                       cuda_rng_devices=0, check_values=False)
            except RuntimeError:
                pass
            else:
                raise RuntimeError("CPU checkpoint accepted wrong variant identity")
            del saved
        runner.live_optimizer = None
        runner.trainer = None
        del trainer, loader
        gc.collect()
        print(f"FULL_WEIGHT_CPU_TRAINER_PASS {run_id}", flush=True)
    del runner._cpu_qualification_probe_slot
    stages.enter("optimizer_contract", "exact pinned backend source, routing, defaults and peak rates")
    parent_opt = p.read(c.PARENT_RECEIPT.parent / "optimizer_contract.json")
    expected = copy.deepcopy(parent_opt)
    for group in expected["groups"]:
        group["lr"] = c.MUON_LR if group["use_muon"] else c.ADAMW_LR
    p.require(runner.optimizer_spec == expected, "Pinned optimizer settings differ beyond the declared peak learning rates")
    p.exclusive_json(out / "optimizer_contract.json", runner.optimizer_spec)
    p.exclusive_json(out / "production_cpu.json", dict(
        status="PASS", full_released_weights=True, batch=c.CPU_PROBE_BATCH, packed_batch=c.BATCH,
        scope=c.CPU_GATE_SCOPE, gpu_full_batch24_qualified=False, gpu_full_batch24_first_update_required=True,
        probe_slot=slot, probe_identity=identity, selected_gradients_each_variant=75,
        exact_zero_scalar_parity=True, runs=runs, checkpoint_schema_probes=checkpoints,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **proof))
    return maximum


def qualify(output, source, handoff):
    p.require(os.getenv("SLURM_JOB_ID", "").isdigit() and os.getenv("CUDA_VISIBLE_DEVICES") == ""
              and c.ROOT == c.STAGED.resolve(), "Independent preparation requires staged, CUDA-hidden Slurm CPU job")
    p.require(output.resolve() == c.PREPARATION.resolve(), "Use the dedicated shared preparation root")
    output = output.resolve()
    output.mkdir(exist_ok=False)
    stages = QualificationStages()
    try:
        stages.enter("dependencies_and_cpu_device", "PyTorch, Lightning and offline training dependencies")
        import torch
        from lightning import seed_everything
        from mibot.utils.doosan_action_contract import array_sha
        from mibot.utils.joint_expanded_checkpoint import TENSOR_HASHES
        from mibot.utils.joint_fk_provenance import build_calibration, population
        from mibot.utils.joint_fk_replay import build_segment
        from tools.train_joint_expanded import runtime_assets

        p.require(not torch.cuda.is_available(), "Production CPU gate unexpectedly sees CUDA")
        torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "16")) - p.WORKERS))
        seed_everything(42, workers=True)
        torch.use_deterministic_algorithms(True, warn_only=False)
        stages.enter("source_and_parent_assets", "reviewed child/parent sources and existing offline assets")
        c.verify_source(c.ROOT, source)
        c.validate_specs()
        probe_cpu_kernels(stages)
        p.exclusive_json(output / "cpu_operator_backend.json", dict(
            cpu_operator_backend="reference_torch_cpu", gpu_liger_qualified=False,
            rmsnorm_rope_forward_backward="PASS", scope="full_weight_cpu_reference_not_cuda_parity"))
        test_dir = output / "test_logs"
        test_dir.mkdir()
        for suite, entry in [(s, f"run_{name}_cpu_tests.py") for name in ("joint_relative", "joint_fk")
                             for s in ("numpy", "torch", "framework")]:
            with (test_dir / f"{entry}.{suite}.log").open("x") as log:
                stages.enter(f"{entry}.{suite}", "required parent/child CPU test suite; see test_logs")
                subprocess.run([sys.executable, "-B", str(c.ROOT / "xr1/tests" / entry), "--suite", suite],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        stages.enter("original_parent_validator", "untouched parent validator and actual released and Joint12k bytes")
        receipt = verify_live_parent(original_validator=True)
        parent_dir = c.PARENT_RECEIPT.parent
        runtime_assets(parent_dir)
        parent_cfg = p.read(parent_dir / "effective_config.json")
        _, data = p.validate_model_data(parent_cfg)
        parent_recipe = p.read(parent_dir / "recipe.json")
        verify_live_processor(parent_recipe, receipt)
        parent_snapshot = torch.load(c.PARENT_CKPT, map_location="cpu", mmap=True, weights_only=False)
        tensor_hashes = dict(parent_snapshot[TENSOR_HASHES])
        del parent_snapshot
        p.exclusive_json(output / "parent_verification.json", dict(
            receipt_sha256=p.sha(c.PARENT_RECEIPT), old_validator="PASS", source_sha256=c.PARENT_SOURCE,
            checkpoint_sha256=c.PARENT_SHA, base_sha256=p.BASE_SHA, step=c.PARENT_STEP,
            tensor_sha256=tensor_hashes, parent_recipe_sha256=p.sha(parent_dir / "recipe.json")))
        p.exclusive_json(output / "cache_validation.json", dict(
            status="PASS", train_cache_sha256=p.sha(parent_dir / "train_cache.json"),
            cache_manifest_sha256=p.CACHE_MANIFEST_SHA, frozen_train_inventory_sha256=p.FROZEN_TRAIN_SHA))
        for name in ("effective_config.json", "policy_inventories.json", "qualification.json", "recipe.json"):
            shutil.copyfile(parent_dir / name, output / ("parent_recipe.json" if name == "recipe.json" else name))
        for name, checksum in receipt["normalization_sha256"].items():
            file = parent_dir / f"{name}.npy"
            array = np.load(file, allow_pickle=False)
            p.require(array.dtype == np.dtype("<f4") and array_sha(array) == checksum,
                      f"Original normalization file bytes differ: {name}")
            shutil.copyfile(file, output / file.name)
        stages.enter("parent_20k_replay", "original data validity and extended parent sampler including the 12k prefix")
        plan, validity = p.runtime_dataset(data)
        original = p.original_schedule()
        routes_path = parent_dir / "historical_route_ids.npy"
        proposal = p.read(parent_dir / "schedule_proposal.json")
        p.require(p.sha(routes_path) == proposal["slot_routes_sha256"] == c.ROUTES_SHA
                  and p.sha(parent_dir / "schedule_proposal.json") == c.REPLACEMENTS_SHA,
                  "Historical route or replacement hashes differ")
        draws = build_segment(output, plan.indices, original.indices, np.load(routes_path, allow_pickle=False),
                              plan.records, Path(data["joint_schedule_path"]))
        stages.enter("full_measured_population", "fixed train/val measured poses and train-only FK scales")
        chain, samples = build_calibration(handoff, output)
        val = p.TRAIN.parent / "val"
        val_inventory = p.read(p.KIT / "reference/evaluator/local_preflight.json")["validation_json_sha256"]
        policy = p.read(parent_dir / "qualification.json")["policy"]
        scales = population(output, chain, samples, p.TRAIN, val, plan, validity, val_inventory, policy)
        stages.enter("variant_configs_and_runner", "real registry, bounded loader and immutable variant budgets")
        variant_config_sha = {}
        for run_id, (_, _, cutoff) in c.VARIANTS.items():
            path = output / f"effective_config-{run_id}.json"
            p.exclusive_json(path, config_for_variant(parent_cfg, {}, cutoff))
            variant_config_sha[run_id] = p.sha(path)
        common = dict(schema="xr1-joint-fk-common-v1", status="PASS", experiment=c.EXPERIMENT,
                      source_sha256=source, parent_source_sha256=c.PARENT_SOURCE, parent_checkpoint_sha256=c.PARENT_SHA,
                      base_sha256=p.BASE_SHA, slurm_job_id=int(os.environ["SLURM_JOB_ID"]),
                      action_contract=parent_recipe["action_contract"], files={}, variant_config_sha256=variant_config_sha)
        spec = dict(recipe=c.recipe("0"*64, common, "joint-control-001", 0), chain=chain, scales=scales, draws=draws,
                    mean=data["mean"], std=data["std"], parent_recipe=parent_recipe,
                    inventory=p.read(output / "policy_inventories.json")[p.PRIMARY],
                    parent_checkpoint=str(c.PARENT_CKPT), parent_tensor_sha256=tensor_hashes,
                    config_sha256=variant_config_sha["joint-control-001"])
        runner, dm = make_runner(parent_cfg, spec, spec["recipe"]["cutoff_seconds"])
        maximum = full_weight_gate(runner, dm, parent_cfg, draws, plan, validity, scales, output, common, stages)
        optimizer_backend = runner.optimizer_spec["backend_source_sha256"]
        del runner, dm, draws, plan, validity
        gc.collect()
        stages.enter("environment_receipt", "installed framework dependencies and optimizer source identity")
        versions = {name: importlib.metadata.version(name) for name in
                    ("torch", "lightning", "transformers", "mmengine", "liger_kernel", "numpy")}
        p.exclusive_json(output / "environment.json", dict(
            versions=versions, python=sys.version, threads=torch.get_num_threads(),
            optimizer_backend_sha256=optimizer_backend,
            cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES")))
        stages.enter("finalize_common_and_both_receipts", "complete validated CPU evidence and immutable variants")
        common["files"] = {file.relative_to(output).as_posix(): p.sha(file) for file in sorted(output.rglob("*"))
                           if file.is_file()}
        common_path = output / "common.json"
        p.exclusive_json(common_path, common)
        p.write_sidecar(common_path)
        verified = c.validate_common(common_path, source, check_source=False)
        for run_id in c.VARIANTS:
            dest = output / run_id
            dest.mkdir()
            r = dest / "recipe.json"
            p.exclusive_json(r, c.recipe(p.sha(common_path), common, run_id, maximum))
            rec = dest / "cpu_receipt.json"
            p.exclusive_json(rec, dict(schema="xr1-joint-fk-cpu-receipt-v1", status="FINALIZED", run_id=run_id,
                                       common_sha256=p.sha(common_path), recipe_sha256=p.sha(r),
                                       source_sha256=source, slurm_job_id=common["slurm_job_id"]))
            p.write_sidecar(rec)
            c.validate_receipt(rec, run_id, source, validated_common=verified)
        print("INDEPENDENT_MATCHED_CPU=PASS", flush=True)
    except Exception as exc:
        p.exclusive_json(output / "qualification_failure.json", stages.failure(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cpu = sub.add_parser("qualify")
    cpu.add_argument("--output", type=Path, required=True)
    cpu.add_argument("--handoff", type=Path, required=True)
    cpu.add_argument("--source-sha256", required=True)
    check = sub.add_parser("validate-only")
    check.add_argument("--preparation", type=Path, required=True)
    check.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    if args.command == "qualify":
        qualify(args.output, args.source_sha256, args.handoff)
    else:
        verified = c.validate_common(args.preparation / "common.json", args.source_sha256)
        for run_id in c.VARIANTS:
            c.validate_receipt(args.preparation / run_id / "cpu_receipt.json", run_id, args.source_sha256,
                               validated_common=verified)
        print("COMMON_AND_VARIANT_RECEIPTS=PASS")


if __name__ == "__main__":
    main()
