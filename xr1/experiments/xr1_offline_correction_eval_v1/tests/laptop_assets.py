"""Opt-in CPU test against the locally staged actual data, base and Muon48 weights."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artifacts import digest, require, verify
from corpus import episodes, index, selection, validate_indices
from geometry import historical, target_check
from historical import legacy_config, score_archive, Archive
from interventions import plan_pairs
from models import base_state, muon_checkpoint
from scoring import Baselines
from workstation import BASE_SHA, MUON_SHA, NATIVE_KIT, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "selection", "native_source", "legacy_config", "base", "checkpoint"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    require(os.getenv("CUDA_VISIBLE_DEVICES") == "", "Hide CUDA for laptop CPU asset tests")
    torch.set_num_threads(4)
    native = source(p.native_source, "native")
    print("qualified_native_source", native["raw_manifest"], native["canonical"], flush=True)
    sys.path[:0] = [str(p.native_source / NATIVE_KIT), str(p.native_source / "xr1")]
    from contract import stats
    from inference import Observation, decode
    from mibot.utils import doosan_native_tcp as nt

    values = stats()
    weights = legacy_config(p.legacy_config)
    require(weights["model"]["params"]["model"]["type"] == "xr1", "Historical config architecture differs")
    released = base_state(p.base) if verify(p.base, BASE_SHA) else None
    verify(p.checkpoint, MUON_SHA)
    masters = muon_checkpoint(p.checkpoint, 48000, p.checkpoint.parents[3] / "experiment_contract.json",
                              finite=True, released=released)
    print("base_tensors", len(released), "actual_muon48_masters", len(masters),
          "elements", sum(v.numel() for v in masters.values()), flush=True)
    del masters, released
    val_index = index(p.splits / "val")
    train_index = index(p.splits / "train")
    require(not set(train_index.values()) & set(val_index.values()), "Episode hash overlap")
    val = {ep.name: ep for ep in episodes(p.splits / "val", val_index)}
    windows = selection(p.selection)
    validate_indices(windows, val)
    print("val_digest", digest(val_index), "train_digest", digest(train_index), "VAL476 loaded", flush=True)
    counts = Counter()
    measured = np.zeros((476, 30, 60), dtype=np.float64)
    mask = np.zeros_like(measured, dtype=bool)
    for i, win in enumerate(windows):
        ep, f = val[win["episode_relative"]], win["frame_index"]
        n = nt.steps_at(ep.document, f)
        require(n == ep.support(f)["native"], "Native continuity disagreement")
        if not n:
            continue
        target = ep.truth(f, n)
        semantic = np.asarray(ep.document["actions"]["semantic"][f:f+n], np.float64)
        target_check(historical(semantic, ep.orientation[f]), target)
        raw = nt.window(ep.document, f, n)
        normalized = nt.normalize_action(raw, values["mean"], values["std"], n)
        decoded = decode(normalized, Observation.from_episode(ep.document, f), values)
        actions = np.column_stack((decoded["delta_tcp_pos"], decoded["delta_tcp_rotvec"]))
        target_check(historical(actions[:n], ep.orientation[f]), target)
        measured[i, :n, :7] = semantic
        mask[i, :n, :7] = True
        for h in (3, 5, 8, 15, 30):
            counts[f"common_H{h}"] += ep.support(f)["common"] >= h
    print("real measured roundtrips", dict(counts), flush=True)
    for tier in ("strict", "wider"):
        plan = plan_pairs(val, tier=tier)
        print("natural", tier, dict(Counter(p["kind"] for p in plan["pairs"])), "digest", digest(plan), flush=True)
    blind = Baselines(episodes(p.splits / "train", train_index), set(val),
                      val_sources={ep.source_episode for ep in val.values()})
    print("train-only fits", len(blind.fits), "episodes", len(blind.episodes), flush=True)
    # This fixture predicts measured targets to exercise the complete report path.
    fixture = Archive("measured_fixture", measured, measured, measured, mask, {"fixture": True})
    rows, summary = score_archive(fixture, windows, val, blind)
    primary = summary["all"]["horizons"]["15"]["paired_skill_vs_blind"]
    require(len(rows) == 476 and primary["estimate"] == 1., "Perfect matched observation fixture failed")
    print("perfect fixture primary (not model inference)", primary, flush=True)
    require(not torch.cuda.is_initialized(), "Unexpected CUDA initialization")
    print("ACTUAL_CPU_ASSET_TESTS=PASS", flush=True)


if __name__ == "__main__":
    main()
