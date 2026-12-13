"""Bounded CLAIX CPU probe of real train samples and the actual collator."""
from __future__ import annotations

import hashlib
import itertools
import os
import tempfile
from pathlib import Path

from mibot.utils.doosan_action_contract import SCHEDULE, file_sha, write_json
from mibot.utils.doosan_joint_artifacts import AUDIT, LOADER, verified_training_artifacts


def cached_manifest():
    if os.environ.get("XR1_DOOSAN_OFFLINE_FRAME_ROOT"):
        raise ValueError("Conflicting PNG override")
    return Path(os.environ["XR1_DOOSAN_ZIP_CACHE_ROOT"]).resolve(strict=True) / "media_manifest.jsonl"


def batch_fingerprint(batch):
    import torch

    fingerprint = hashlib.sha256()
    for key, value in sorted(batch.items()):
        fingerprint.update(key.encode())
        if isinstance(value, torch.Tensor):
            fingerprint.update(str((value.dtype, tuple(value.shape))).encode())
            fingerprint.update(value.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        else:
            fingerprint.update(repr(value).encode())
    return fingerprint.hexdigest()


def validate_batch(batch):
    import torch
    from mibot.data.collate.custom_collate import SCORE_ID, STATE_ID

    mask = batch["action_mask"].bool()
    choices = mask.any(dim=-1)
    if (mask.shape != (24, 30, 60) or not mask[:, 0, :6].all()
            or mask[..., 7:].any() or batch["image_grid_thw"].shape[0] != 48
            or batch["state"].shape != (24, 1, 60)
            or not torch.equal(batch["vlm_action_actual_length"], choices.sum(dim=1))
            or not torch.equal(batch["vlm_action_mask"], batch["action_mask"][choices])
            or not torch.equal(batch["vlm_action_target"], batch["action"][choices])
            or not torch.isfinite(batch["action"]).all() or batch["action"][~mask].any()):
        raise ValueError("Actual joint collator payload mismatch")
    for row, (start, end) in zip(choices, batch["action_segments"].tolist(), strict=True):
        tokens = batch["input_ids"][0, start:end]
        action_ids = tokens[(tokens > STATE_ID) & (tokens <= STATE_ID + 60)]
        if (not torch.equal(action_ids - STATE_ID - 1, torch.nonzero(row).flatten())
                or int((tokens == SCORE_ID).sum()) != 1):
            raise ValueError("Actual tokenizer changed joint action position identity")


def check_loader(directory, workers):
    if workers != [0, 4] or os.environ.get("MAX_LENGTH") != "12288":
        raise ValueError("Loader gate requires ordered worker cases 0 and 4 and archived token budget")
    directory = Path(directory).resolve(strict=True)
    cache_sha = file_sha(cached_manifest())
    artifact = verified_training_artifacts(directory)
    from tools.run_joint_relative_longrun import derive_config
    config = derive_config(directory, artifact)
    import torch
    import torch.distributed as dist
    from mmengine import Config
    from mibot.data.datamodule.doosan_datamodule import shutdown_loader
    from mibot.data.datamodule.doosan_joint_datamodule import DoosanJointDataModule
    from mibot.data.datasets.doosan_zip_images import close_cache
    from mibot.utils.doosan_replay import RankOffsetSampler

    torch.set_num_threads(1)
    results, positions = {}, {}
    root = Path(os.environ.get("SLURM_TMPDIR", tempfile.gettempdir()))
    with tempfile.TemporaryDirectory(prefix="xr1-joint-loader-", dir=root) as rendezvous:
        dist.init_process_group("gloo", init_method=f"file://{rendezvous}/gloo", rank=0, world_size=1)
        try:
            for count in workers:
                params = Config(config["data"]["params"])
                params.train_datasets.num_workers = count
                dm = DoosanJointDataModule(params)
                loader = dm.train_dataloader()
                iterator = None
                try:
                    sampler = loader.sampler
                    if not isinstance(sampler, RankOffsetSampler) or sampler.offset != 0:
                        raise ValueError("Missing epoch-zero rank replay sampler")
                    original = torch.randperm(len(dm.train_set), generator=torch.Generator().manual_seed(42))
                    expected = original[:48].tolist()
                    actual = list(itertools.islice(sampler, 48))
                    if actual != expected:
                        raise ValueError("Actual replay sampler order drift")
                    replay = RankOffsetSampler(sampler.base, 24, batch_size=24)
                    if list(itertools.islice(replay, 24)) != expected[24:]:
                        raise ValueError("Actual replay cursor suffix drift")
                    positions[str(count)] = actual
                    iterator = iter(loader)
                    results[str(count)] = []
                    for _ in range(2):
                        batch = next(iterator)
                        validate_batch(batch)
                        results[str(count)].append(batch_fingerprint(batch))
                finally:
                    shutdown_loader(loader, iterator)
                    close_cache()
        finally:
            dist.destroy_process_group()
    if results["0"] != results["4"] or positions["0"] != positions["4"]:
        raise ValueError("Actual 0/4 worker replay mismatch")
    write_json(directory / LOADER, {
        "schema": "xr1_joint_loader_gate_v1", "status": "PASS", "audit_sha256": file_sha(directory / AUDIT),
        "action_contract": artifact[-1], "schedule_sha256": SCHEDULE, "cache_manifest_sha256": cache_sha,
        "sampler_positions": positions, "batch_sha256": results, "workers": workers, "batches_per_case": 2,
        "config_input": "archived_effective_config", "checked": ["two_views", "crop_and_start",
            "zip_png_crc", "token_positions", "no_drop", "data_masks", "model_inputs", "sampler_order_and_offset"],
    })
    print("JOINT_REAL_LOADER_GATE=PASS workers=0,4 batches_per_case=2")
