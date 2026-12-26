"""Family-local model and observation adapters. Imported only in isolated subprocesses."""
import copy
from functools import lru_cache
import gc
import os
import hashlib
from pathlib import Path
import random

import numpy as np

from artifacts import contained, digest, read, require, sha, verify
from corpus import CAMERAS
from historical import legacy_config, physical
from interventions import conditions
from workstation import BASE_SHA, LEGACY_COMMIT, MUON_SHA, asset, namespace, processor_identity


LANGUAGE_SHA = "21d8ffbdbfec2f9833339faaf0c5818c85cd5a135dcf474fe2d3f76cda1cf34d"
MUON_SCHEDULE = "6f76453e8f92443532cdd4c3c082409aea1144c7900b1c66df54a5caa89e0a79"


def base_state(path):
    import torch

    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    require(set(checkpoint) == {"module"} and all(k.startswith("model.") for k in checkpoint["module"]),
            "Unexpected released base format")
    return checkpoint["module"]


def configure(family):
    import torch

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    # Archived infer_one_muon did not override the Torch 2.8 cuDNN default.
    torch.backends.cudnn.allow_tf32 = family == "muon48"


def muon_checkpoint(path, step, contract_path, *, finite=False, released=None):
    """Validation follows infer_one_muon.py from the isolated historical campaign."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    state = checkpoint["state_dict"]
    meta = checkpoint["xr1_motion_compact"]
    init = meta["initialization"]
    replay = checkpoint["xr1_motion_replay"]
    contract = read(contract_path)
    require(contract["source_commit"] == LEGACY_COMMIT
            and contract["control_source_commit"] == "01dc24d0a0603b008106d52b96dbac994676cd3a"
            and contract["sampling_sha256"] == MUON_SCHEDULE and contract["sampling_reused_exactly"] is True
            and contract["steps"] == 48284 and contract["checkpoint_every_steps"] == 2000
            and contract["adamw_lr"] == 2e-5 and contract["muon_lr"] == 7.5e-5
            and contract["optimizer"] == "hybrid_muon", "Historical Muon experiment contract mismatch")
    trial = dict(initialization="released_pretrained_only", pretrained_sha256=BASE_SHA, language_sha256=LANGUAGE_SHA,
                 schedule_sha256=MUON_SCHEDULE, trial_id="motion_muon_l1", optimizer_kind="hybrid_muon",
                 adamw_lr=2e-5, muon_lr=7.5e-5, warmup_steps=500, schedule_total_steps=48284, trainable_last_n=1)
    names = hashlib.sha256("\n".join(sorted(state)).encode()).hexdigest()
    require(meta["schema"] == "xr1-motion-compact-lightning-v1" and meta["optimizer_kind"] == "hybrid_muon"
            and init["initialization"] == "released_pretrained_only" and init["pretrained_sha256"] == BASE_SHA
            and init["language_sha256"] == LANGUAGE_SHA and init["last_n"] == 1
            and checkpoint["global_step"] == replay["global_step"] == step
            and checkpoint["xr1_motion_replay_contract"]["data_horizon"] == 48284
            and checkpoint["xr1_motion_replay_contract"]["batch_size"] == 24
            and bool(checkpoint.get("optimizer_states")) and bool(checkpoint.get("lr_schedulers"))
            and meta["experiment_config_sha256"] == digest(trial)
            and meta["selected_keys_sha256"] == init["selected_keys_sha256"] == names
            and len(state) == init["trainable_tensor_count"] == 45
            and sum(v.numel() for v in state.values()) == init["trainable_parameter_count"] == 141255168,
            "Historical Muon checkpoint binding differs")
    for name, value in state.items():
        require(name.startswith("model.") and value.dtype == torch.float32 and (
            released is None or name in released and value.shape == released[name].shape)
            and (not finite or bool(torch.isfinite(value).all())), f"Invalid Muon master: {name}")
    return state


def inspect(job):
    """CPU schema and media gate. The parent starts this process with CUDA hidden."""
    import torch

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU inspection requires CUDA hidden")
    family = job["family"]
    configure(family)
    processor = processor_identity()
    released = base_state(job["base"]["path"])
    entries = []
    binding = None
    if family == "muon48":
        path = asset("muon48_checkpoint")
        verify(path, MUON_SHA)
        contract_path = path.parents[3] / "experiment_contract.json"
        state = muon_checkpoint(path, 48000, contract_path, finite=True, released=released)
        entries.append(dict(label="muon48", path=str(path), sha256=MUON_SHA, step=48000,
                            contract_path=str(contract_path), contract_sha256=sha(contract_path),
                            masters=len(state), elements=sum(v.numel() for v in state.values())))
        del state
    else:
        from checkpoint import load, validate
        from contract import stats
        from operations import exported
        from population import records

        for split in ("train", "val"):
            frozen = {name: row["source_sha256"] for name, row in records(split).items()}
            require(frozen == job["splits"][split], f"Native qualified {split} corpus differs")
        stats()
        transfer = Path(job["transfer"])
        export = exported(transfer, verify_files=False)
        binding = export["binding"]
        require(binding["identity"]["raw_source_manifest_sha256"] == job["source"]["raw_manifest"]
                and binding["identity"]["canonical_source_sha256"] == job["source"]["canonical"],
                "Native export does not belong to qualified source")
        for entry in export["checkpoints"]:
            if entry["step"] % 4000 and entry["step"] != export["completed_step"]:
                continue
            path = contained(transfer, entry["file"])
            verify(path, entry["sha256"])
            ck = load(path)
            require(validate(ck, binding, check_finite=True, optimizer=False) == entry["step"],
                    "Native checkpoint step differs")
            state = ck["masters"]
            require(len(state) == 91 and sum(v.numel() for v in state.values()) == 331487744
                    and all(k in released and released[k].shape == v.shape for k, v in state.items()),
                    "Native released/selected tensor shape or count differs")
            entries.append(dict(label=f"native-{entry['step']:06d}", path=str(path), sha256=entry["sha256"],
                                step=entry["step"], masters=91, elements=331487744))
            del ck, state
        require([e["step"] for e in entries] == sorted(set(
            list(range(4000, export["completed_step"] + 1, 4000)) + [export["completed_step"]])),
            "Native export lacks every 4k milestone plus final")
    base_schema = dict(tensors=len(released), elements=sum(v.numel() for v in released.values()),
                       tensors_by_dtype={str(dt): sum(v.dtype == dt for v in released.values())
                                         for dt in {v.dtype for v in released.values()}})
    del released
    inputs = Inputs(job)
    fixed = job["parity_rows"]
    from artifacts import HERE
    refs = read(HERE / "reference/val476_inputs.json")
    data = legacy_config(job["config"]["path"])["data"]["params"]["train_datasets"]
    if family == "native":
        from mibot.utils import doosan_native_tcp as nt
    with np.load(job["arrays"]["path"], allow_pickle=False) as archive:
        mask = archive["muon48_action_mask"]
        truth = archive["muon48_target_physical"]
        for i, win in enumerate(job["windows"]):
            if family == "native":
                from geometry import historical, target_check
                from corpus import Episode
                from inference import Observation, decode

                ep = Episode(win["episode_relative"], inputs.document(win))
                f = win["frame_index"]
                n = nt.steps_at(ep.document, f)
                require(n == ep.native_length[f], "Native/measured continuity differs")
                if n:
                    raw = nt.window(ep.document, f, n)
                    norm = nt.normalize_action(raw, inputs.stats["mean"], inputs.stats["std"], n)
                    dec = decode(norm, Observation.from_episode(ep.document, f), inputs.stats)
                    increments = np.column_stack((dec["delta_tcp_pos"], dec["delta_tcp_rotvec"]))
                    target_check(historical(increments[:n], ep.orientation[f]), ep.truth(f, n))
            if i not in fixed:
                continue
            batch, hashes, sample = inputs.clean(win, return_sample=True)
            require(list(hashes) == [refs[i]["input_token_sha256"], refs[i]["input_pixel_sha256"]],
                    f"Archived token/pixel identity differs at row {i}")
            require(np.array_equal(sample["action_mask"].numpy().astype(bool), mask[i].astype(bool)),
                    f"Archived target mask changed at row {i}")
            np.testing.assert_allclose(physical(sample["action"].numpy(), data), truth[i], atol=1e-8, rtol=0)
            require(tuple(batch["action"].shape) == (1, 30, 60), "Bad input horizon")
    namespace(job["source"], family)
    require(not torch.cuda.is_initialized(), "CPU inspection initialized CUDA")
    return dict(processor=processor, base_schema=base_schema, entries=entries, native_binding=binding,
                native_export_sha256=sha(Path(job["transfer"]) / "candidates.json") if binding else None,
                media_decoded_val476_rows=fixed, native_target_roundtrip_rows=476 if binding else 0)


class Inputs:
    def __init__(self, job):
        namespace(job["source"], job["family"])
        from transformers import AutoProcessor
        from mibot.data.collate import custom_collate
        from mibot.data.datasets.doosan_json_dataset import DoosanValidationDataset

        self.family = job["family"]
        self.val = asset("splits") / "val"
        data = copy.deepcopy(legacy_config(job["config"]["path"])["data"]["params"]["train_datasets"])
        data.pop("motion_focus_plan_dir", None)
        data.update(paths=[str(self.val)], batch_size=1, num_workers=0, deterministic_replay=False)
        self.dataset = DoosanValidationDataset(dict(train_datasets=data, max_steps=1))
        require(len(self.dataset) == 34652, "Archived validation index count differs")

        class LocalProcessor:
            @staticmethod
            def from_pretrained(identifier, *args, **kwargs):
                require(identifier == "Qwen/Qwen3-VL-4B-Instruct", "Historical processor identifier differs")
                kwargs["local_files_only"] = True
                return AutoProcessor.from_pretrained(str(asset("processor")), *args, **kwargs)

        prior = custom_collate.AutoProcessor
        try:
            custom_collate.AutoProcessor = LocalProcessor
            self.collator = custom_collate.CustomCollate(strict_samples=True, expected_views=2)
        finally:
            custom_collate.AutoProcessor = prior
        require(self.collator.max_length == 12288, "Expected source-bound MAX_LENGTH=12288")
        self.indices = {}
        offset = 0
        for path in self.dataset.files:
            name = Path(path).relative_to(self.val).as_posix()
            self.indices[name] = offset
            offset += self.dataset._read_json(path)["num_frames"]
        require(offset == len(self.dataset), "Legacy sample table differs from episode offsets")
        if self.family == "native":
            from contract import stats
            self.stats = stats()
        else:
            self.stats = data

    def document(self, window):
        return self.dataset._read_json(str(contained(self.val, window["episode_relative"])))

    @lru_cache(maxsize=128)
    def observation(self, name, frame, prompt_seed):
        index = self.indices[name] + frame
        record = self.dataset.samples[index]
        require(Path(record["file"]).relative_to(self.val).as_posix() == name
                and record["frame_index"] == frame, f"Sample mapping drift: {name} frame {frame}")
        random.seed(prompt_seed)
        sample = self.dataset[index]
        messages = sample["messages"][:2]
        require([m["role"] for m in messages] == ["user", "assistant"], "Expected instruction-only prompt")
        for msg in messages:
            for part in msg["content"]:
                if part["type"] == "text":
                    require(not any(t in part["text"] for t in ("<a_", "<score>", "<state>")),
                            "Teacher-forced tokens in inference prompt")
        doc = self.dataset._read_json(record["file"])
        require(tuple(doc["xr1_export"]["camera_order"]) == CAMERAS, "Camera order changed")
        if self.family == "native":
            from inference import Observation
            sample["native_obs"] = Observation.from_episode(doc, frame)
        return messages, sample

    def item(self, w):
        if "sample_index" in w:
            require(self.indices[w["episode_relative"]] + w["frame_index"] == w["sample_index"],
                    "Frozen sample index differs")
        return self.observation(w["episode_relative"], w["frame_index"], w["prompt_seed"])

    def pack(self, messages, sample):
        import torch

        if self.family == "native":
            from inference import pack
            batch = pack(self.collator, messages, sample["native_obs"], self.stats)
        else:
            batch = dict(self.collator.processor.apply_chat_template(
                [messages], tokenize=True, return_dict=True, return_tensors="pt",
                padding=True, images_kwargs={"do_resize": False}))
            batch["state"] = sample["state"].unsqueeze(0)
            batch["action"] = torch.zeros_like(sample["action"]).unsqueeze(0)
            batch["action_mask"] = torch.zeros_like(batch["action"], dtype=torch.int32)
            batch["action_mask"][..., :7] = 1
        require(tuple(batch["state"].shape) == (1, 1, 60) and tuple(batch["action"].shape) == (1, 30, 60)
                and batch["image_grid_thw"].shape[0] == 2, "Model input shape/view count drift")
        return batch

    @staticmethod
    def hashes(batch):
        return tuple(hashlib.sha256(batch[k].numpy().tobytes()).hexdigest()
                     for k in ("input_ids", "pixel_values"))

    @staticmethod
    def binding(batch):
        """Bind every model input: tokens, pixels, image grids, state, masks and action shape."""
        h = hashlib.sha256()
        for key in sorted(batch):
            value = batch[key]
            array = value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)
            h.update(f"{key}|{array.dtype}|{array.shape}|".encode() + np.ascontiguousarray(array).tobytes())
        return h.hexdigest()

    @lru_cache(maxsize=128)
    def packed(self, name, frame, prompt_seed):
        messages, sample = self.observation(name, frame, prompt_seed)
        batch = self.pack(messages, sample)
        return batch, self.hashes(batch), sample

    def clean(self, w, *, return_sample=False):
        if "sample_index" in w:
            require(self.indices[w["episode_relative"]] + w["frame_index"] == w["sample_index"],
                    "Frozen sample index differs")
        batch, hashes, sample = self.packed(w["episode_relative"], w["frame_index"], w["prompt_seed"])
        return (batch, hashes, sample) if return_sample else (batch, hashes)

    def decode(self, pred, window):
        if self.family == "muon48":
            return physical(pred, self.stats)[:, :6]
        from inference import decode

        _, sample = self.item(window)
        result = decode(pred, sample["native_obs"], self.stats)
        return np.column_stack((result["delta_tcp_pos"], result["delta_tcp_rotvec"]))


def interventions(inputs, pair):
    from PIL import Image, ImageChops
    import torch

    a, b = pair["a"], pair["b"]
    names = conditions(pair["kind"])
    ma, sa = inputs.item(a)
    mb, sb = inputs.item(b)

    def images(messages):
        views = [p for p in messages[0]["content"] if p["type"] == "image"]
        require(len(views) == 2, "Natural intervention needs external and wrist cameras")
        return views

    def swap(original, other, state, cameras):
        result = copy.deepcopy(original)
        for i in cameras:
            images(result)[i]["image"] = images(other)[i]["image"]
        return inputs.pack(result, state)

    # Keep one exact task instruction in all cells. BB keeps B's real images and state.
    b_in_a_prompt = copy.deepcopy(ma)
    for i in (0, 1):
        images(b_in_a_prompt)[i]["image"] = images(mb)[i]["image"]
    result = {"AA": inputs.clean(a)[0], "BB": inputs.pack(b_in_a_prompt, sb)}
    for suffix, cameras in (("", (0, 1)), ("_wrist", (1,)), ("_external", (0,))):
        result["AB" + suffix] = swap(ma, mb, sa, cameras)
        result["BA" + suffix] = swap(b_in_a_prompt, ma, sb, cameras)
    if any(name.endswith("_black") for name in names):
        for label, (messages, sample) in (("A", (ma, sa)), ("B", (b_in_a_prompt, sb))):
            state = dict(result[label * 2])
            state["state"] = state["state"].clone()
            # Channel 7 is the normalized measured gripper for both deployed contracts.
            state["state"][..., :7] = 0
            state["state"][..., 8:] = 0
            result[label + "_state_mask"] = state
            changed = copy.deepcopy(messages)
            for view in images(changed):
                view["image"] = Image.new("RGB", view["image"].size)
            result[label + "_black"] = inputs.pack(changed, sample)
            shifted = copy.deepcopy(messages)
            wrist = images(shifted)[1]
            image = ImageChops.offset(wrist["image"], 8, 0)
            image.paste((0, 0, 0), (0, 0, 8, image.height))
            wrist["image"] = image
            result[label + "_shift"] = inputs.pack(shifted, sample)
    # Repack the same two images/state through the intervention path for null control.
    result["AA_identical"] = swap(ma, ma, sa, (0, 1))
    original, control = result["AA"], result["AA_identical"]
    require(set(original) == set(control) and all(
        torch.equal(value, control[key]) if isinstance(value, torch.Tensor) else value == control[key]
        for key, value in original.items()), "Identical intervention packing changed inputs")

    def same(x, y, key):
        return torch.equal(result[x][key], result[y][key])
    require(all(same(x, y, "state") for x, y in (("AB", "AA"), ("BA", "BB"), ("AB_wrist", "AA"), ("BA_wrist", "BB")))
            and same("AB", "BB", "pixel_values") and same("BA", "AA", "pixel_values")
            and all(same(x, "AA", "input_ids") for x in ("BB", "AB", "BA")), "Factorial cells changed the wrong input")
    require(set(names) <= set(result), "Unbuilt intervention condition")
    return {name: result[name] for name in names}


def exact_masters(wrapper, state):
    import torch

    named = dict(wrapper.named_parameters())
    for name, tensor in state.items():
        require(named[name].dtype == tensor.dtype == torch.float32 and
                torch.equal(named[name].detach().cpu(), tensor), f"Inexact float32 master restore: {name}")


class Persistent:
    """One released model at a time, with exact family-specific selected-master restore."""

    def __init__(self, job):
        self.job = job
        self.family = job["family"]
        self.wrapper = None
        self.selected = set()
        self.current = None
        self.released = None
        self.verified_files = {}

    def reset(self):
        import torch

        self.wrapper = None
        self.current = None
        gc.collect()
        torch.cuda.empty_cache()

    def verify_frozen(self):
        import torch

        if self.released is None:
            self.released = base_state(self.job["base"]["path"])
        actual = self.wrapper.state_dict()
        require(set(actual) == set(self.released), "Released state coverage differs")
        for name in sorted(set(actual) - self.selected):
            old = self.released[name].to(dtype=actual[name].dtype)
            require(torch.equal(actual[name].detach().cpu(), old), f"Frozen released tensor drift: {name}")
        return len(actual) - len(self.selected)

    def restore(self, entry):
        import torch

        path = Path(entry["path"])
        stat = path.stat()
        file_identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, entry["sha256"])
        if path not in self.verified_files:
            verify(path, entry["sha256"])
            self.verified_files[path] = file_identity
        require(self.verified_files[path] == file_identity, f"Checkpoint identity changed: {path}")
        if self.family == "native":
            from checkpoint import load, restore_masters, validate
            from contract import RECIPE
            from model import build

            binding = self.job["worker"]["native_binding"]
            expected = ("action_contract", "state_contract", "conditioning_contract", "conditioning_transformers")
            require(all(binding["identity"][k] == RECIPE[k] for k in expected), "Native row conditioning drift")
            ck = load(path)
            require(validate(ck, binding, optimizer=False) == entry["step"], "Native restore binding drift")
            state = ck["masters"]
            if self.wrapper is None:
                self.wrapper = build(self.job["base"]["path"], "cuda", verify_hash=False).eval()
                self.selected = set(state)
            require(set(state) == self.selected, "Native restore key coverage changed")
            named = dict(self.wrapper.named_parameters())
            require(all(named[name].dtype == torch.float32 for name in state), "Native FP32 masters lost")
            restore_masters(self.wrapper, ck)
        else:
            verify(entry["contract_path"], entry["contract_sha256"])
            state = muon_checkpoint(path, entry["step"], entry["contract_path"], finite=False)
            if self.wrapper is None:
                from mibot.models.VLA.XR1 import xr1
                from mibot.utils.doosan_last_n import apply_last_n_policy

                cfg = copy.deepcopy(legacy_config(self.job["config"]["path"])["model"]["params"]["model"])
                require(cfg.pop("type") == "xr1", "Unexpected historical model architecture")
                cfg["motion_focus_loss"] = dict(first_5=2., next_5=1.25, remaining_20=.75)
                wrapper = torch.nn.Module()
                wrapper.model = xr1(**cfg)
                self.released = base_state(self.job["base"]["path"])
                wrapper.load_state_dict(self.released, strict=True)
                report = apply_last_n_policy(wrapper.model, 1)
                self.selected = {"model." + n for n in report["trainable_names"]}
                require(set(state) == self.selected, "Muon's selected master names differ")
                for name, param in wrapper.named_parameters():
                    if name in self.selected:
                        param.data = param.detach().float().contiguous()
                self.wrapper = wrapper.requires_grad_(False).eval().to("cuda:0")
            require(set(state) == self.selected, "Muon restore key coverage changed")
            result = self.wrapper.load_state_dict(state, strict=False)
            require(not result.unexpected_keys and set(result.missing_keys) == set(self.released) - self.selected,
                    "Muon partial restore coverage differs")
            exact_masters(self.wrapper, state)
        model = self.wrapper.model
        require(model.action_shape == (30, 60) and model.num_steps == 5 and not model.training,
                "Model flow steps or horizon changed")
        self.current = entry
        namespace(self.job["source"], self.family)

    def versions(self):
        model = self.wrapper
        return {(name, id(t)): t._version for name, t in [
            *model.named_parameters(), *model.named_buffers()]}

    def predict(self, batch, seed):
        import torch

        inputs = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if self.family == "native":
                generator = torch.Generator(device="cuda").manual_seed(seed)
                noise = torch.randn(inputs["action"].shape, dtype=torch.bfloat16, device="cuda", generator=generator)
                value = self.wrapper.model.generate(inputs, inference_noise=noise)
                require(not value[..., 6:].count_nonzero(), "Native inactive channels are nonzero")
            else:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                value = self.wrapper.model.generate(inputs)
        require(tuple(value.shape) == (1, 30, 60) and torch.isfinite(value).all().item(),
                "Invalid normalized solver output")
        return value[0].float().cpu().numpy()
