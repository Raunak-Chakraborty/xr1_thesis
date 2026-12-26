#!/usr/bin/env python3
"""Independent XR-1 offline correction evaluator."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

from artifacts import HERE, atomic, bind, checked_receipt, digest, evidence, lock, read, require, sha, verify, write
from campaign import (check_job, child_args, complete, foreground, inference_worker, keys, log_commands,
                      parity_receipt, parity_worker, plan_work, prediction_count, read_shard)
from corpus import episodes, index, media_inventory, selection, validate_indices
from geometry import inverse, rotate
from historical import ARRAY_SHA, Archive, compare, import_saved, legacy_config, legacy_regression, reference, score_archive
from interventions import GAIN_KINDS, SEEDS, gains, plan_pairs, plan_within, target_difference
from scoring import PRIMARY, Baselines
from workstation import SSD, asset, environment, evaluator_identity, unchanged_files, workstation_identity


PARITY_ROWS = (0, 67, 135, 271, 339, 475)
ARCHIVED = ("muon_results", "natural_results", "adamw_results", "async_results", "expanded_results", "gen_align_results")


def val_data(splits, path):
    splits, windows = Path(splits), selection(path)
    val_index = index(splits / "val")
    val = {e.name: e for e in episodes(splits / "val", val_index)}
    validate_indices(windows, val)
    return windows, val, val_index


def prepare(args, out, emit):
    windows, val, val_index = val_data(args.splits, args.selection)
    train = index(args.splits / "train")
    strict = plan_pairs(val)
    wide = plan_pairs(val, tier="wider")
    # Keep one strict control cohort. The wider tier adds only cross-episode pairs.
    pairs = strict["pairs"] + [p for p in wide["pairs"] if p["kind"] != "short_gap" and not any(
        p["kind"] == existing["kind"] and p["a"] == existing["a"] and p["b"] == existing["b"]
        for existing in strict["pairs"])]
    within = plan_within(val)
    pairs += within["pairs"]
    selected = dict(schema="xr1-natural-plan-v1", evaluator=evaluator_identity(), selection_sha256=sha(args.selection),
                    val=val_index, train=train, strict_rules=strict["rules"], wider_rules=wide["rules"],
                    task_counts={"strict": strict["by_task"], "wider": wide["by_task"], "within": within["by_task"]},
                    within_rules=within["rules"], seeds=SEEDS, pairs=pairs)
    path = out / "natural-plan.json"
    bind(path, selected)
    sidecar = path.with_suffix(".json.sha256")
    checksum = f"{sha(path)}  {path.name}\n"
    if sidecar.exists():
        require(sidecar.read_text() == checksum, "Prepared natural plan checksum differs")
    else:
        with atomic(sidecar, exclusive=True) as stream:
            stream.write(checksum.encode())
    counts = {k: sum(p["kind"] == k for p in pairs) for k in SEEDS}
    emit("selection-summary", dict(plan_sha256=sha(path), rows=len(windows), observations=305,
                                   episodes=len(val), pairs=counts, task_counts=selected["task_counts"],
                                   rules=dict(strict=strict["rules"], wider=wide["rules"], within=within["rules"]), test_opened=False))
    print(f"Natural plan {path.resolve()} {counts}", flush=True)


def prep_identity(path, train, val, selection_path):
    plan = checked_receipt(path)
    require(plan["schema"] == "xr1-natural-plan-v1" and plan["evaluator"] == evaluator_identity()
            and plan["train"] == train and plan["val"] == val
            and plan["selection_sha256"] == sha(selection_path), "Frozen natural/corpus plan changed")
    return plan


def archive_payload(root, archive, rows):
    label = archive.label.replace("/", "__")
    path = root / f"{label}-predictions.npz"
    arrays = dict(normalized=archive.norm, physical=archive.pred, action_mask=archive.mask)
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            require(set(old.files) == set(arrays) and all(np.array_equal(old[k], v) for k, v in arrays.items()),
                    f"Existing local archive differs: {path}")
    else:
        with atomic(path, exclusive=True) as stream:
            np.savez_compressed(stream, **arrays)
    report = root / f"{label}-windows.json"
    bind(report, dict(provenance=archive.provenance, rows=rows))
    return dict(local_predictions=str(path), predictions_sha256=sha(path), local_rows=str(report), rows_sha256=sha(report))


def rescore(args, out, emit):
    windows, episodes_by_name, val_hashes = val_data(args.splits, args.selection)
    train_hashes = index(args.splits / "train")
    require(not set(train_hashes.values()) & set(val_hashes.values()), "Train/VAL episode-byte overlap")
    if args.prepared:
        prep_identity(args.prepared, train_hashes, val_hashes, args.selection)
    identity = dict(selection_sha256=sha(args.selection), corpus=digest(dict(train=train_hashes, val=val_hashes)),
                    archive_sha256=verify(args.arrays, ARRAY_SHA), config_sha256=sha(args.config),
                    evaluator=evaluator_identity(), test_opened=False)
    bind(out / "rescore-plan.json", identity)
    config = legacy_config(args.config)
    data = config["data"]["params"]["train_datasets"]
    muon, adam = reference(args.arrays, data)
    emit("legacy-regression", legacy_regression(muon, windows, episodes_by_name))
    blind = Baselines(episodes(args.splits / "train", train_hashes), set(episodes_by_name),
                      val_sources={ep.source_episode for ep in episodes_by_name.values()})
    emit("baseline-fit", dict(train_episodes=len(blind.episodes), train=digest(train_hashes),
                              val=digest(val_hashes), fits=blind.audit(), stride=5,
                              predictor="exact-task/horizon ridge on six joints plus holding", penalty=10))
    base_rows = None
    outputs = {}
    local = out / "local"
    local.mkdir(exist_ok=True)

    def finish(archive):
        nonlocal base_rows
        rows, summary = score_archive(archive, windows, episodes_by_name, blind, common_mask=muon.mask)
        if base_rows is None:
            base_rows = rows
        artifacts = archive_payload(local, archive, rows)
        label = archive.label.replace("/", "__")
        emit(label + "-summary", dict(label=archive.label, provenance=archive.provenance, groups=summary,
                                      paired_vs_muon48=compare(rows, base_rows), local=artifacts))
        outputs[archive.label] = dict(rows=len(rows), primary=summary["all"]["horizons"]["15"][PRIMARY])
        print(f"Re-scored {archive.label} on {len(rows)} frozen rows", flush=True)

    finish(muon)
    finish(adam)
    status = {}
    if not args.reference_only:
        roots = {family: asset(family) for family in ARCHIVED}
        if args.last2_archive is not None:
            roots["last2_results"] = args.last2_archive.resolve(strict=True)
        for family, root in roots.items():
            if not root.is_dir():
                status[family] = dict(path=str(root), status="missing")
                continue
            accepted = []
            for archive in import_saved(root, family, windows, muon, data):
                finish(archive)
                accepted.append(archive.label)
            status[family] = dict(path=str(root), status="imported" if accepted else "missing supported audited VAL476 arrays",
                                  accepted=accepted)
    emit("rescore-summary", dict(models=outputs, archive_status=status,
                                unsupported={"joint_action": "No verified FK adapter"},
                                last2_inventory="Explicit verified path required" if args.last2_archive is None else None,
                                test_opened=False))


def preflight(args, out, emit):
    job = workstation_identity(out, args.family, args.source_root)
    require((args.family == "native") == (args.transfer is not None), "Native preflight requires --transfer only for native")
    job["transfer"] = str(args.transfer.resolve(strict=True)) if args.transfer else None
    job["parity_rows"] = list(PARITY_ROWS)
    job["windows"] = selection(job["selection"]["path"])
    stage_path = out / f"inspect-input-{args.attempt}.json"
    stage_result = out / f"inspect-result-{args.attempt}.json"
    emit("preflight-identities", {k: v for k, v in job.items() if k != "windows"})
    bind(stage_path, job)
    log = out / f"inspect-{args.attempt}.log"
    foreground([(child_args("_inspect", stage_path, stage_result), environment(job["source"]), log, "CPU")])
    job["worker"] = read(stage_result)
    job["bound_files"] = unchanged_files(job)
    # Free space is a measurement, not an immutable job input.
    job.pop("free_disk_bytes")
    job["gpu"].pop("observed")
    bind(out / "preflight.json", job)
    emit("preflight-summary", dict(family=job["family"], worker=job["worker"], source=job["source"], media=job["media"],
                                   preflight_sha256=sha(out / "preflight.json"), gpus=job["gpu"]["uuids"],
                                   test_opened=False))
    print(f"Preflight {out / 'preflight.json'}", flush=True)


def load_job(path, out):
    out_namespace = SSD / "xr1_offline_evaluation/xr1_offline_correction_eval_v1"
    require(out.resolve().is_relative_to(out_namespace), "GPU output root must be in dedicated SSD namespace")
    job = read(path)
    require(job["evaluator"] == evaluator_identity() and job["selection"]["sha256"] == sha(job["selection"]["path"]),
            "Evaluator or frozen selection differs from preflight")
    check_job(job)
    for split in ("train", "val"):
        require(index(asset("splits") / split) == job["splits"][split], f"{split} JSON changed since preflight")
    _, val, _ = val_data(asset("splits"), job["selection"]["path"])
    require(media_inventory(val, asset("converted")) == job["media"], "Media identity changed since preflight")
    require(shutil.disk_usage(out).free > 8 * 2**30, "Insufficient SSD space for campaign")
    return job


def parity(args, out, emit):
    job = load_job(args.preflight, out)
    checksum = sha(args.preflight)
    identity = digest(dict(preflight=checksum, evaluator=job["evaluator"], gpu=job["gpu"]["uuids"]))
    packet = dict(job=job, identity=identity, out=str(out))
    request = out / "parity-plan.json"
    bind(request, packet)
    if not (out / "parity.json").is_file():
        foreground(log_commands("_parity_worker", request, out, job, args.attempt, (0, 1)))
    verified = parity_receipt(out, job, checksum)
    bind(out / "parity.json", verified)
    emit("parity-summary", verified)
    require(verified["passed"], "Cross-device same-seed difference. No reviewed non-bitwise threshold is available.")
    print(f"Exact parity {out / 'parity.json'}", flush=True)


def describe_pairs(pair_rows):
    result = {}
    for group in ("all", *sorted({r["task"] for r in pair_rows}),
                  *sorted({r["tier"] for r in pair_rows})):
        selected = [r for r in pair_rows if group == "all" or group in (r["task"], r["tier"])]
        counts = defaultdict(dict)
        for kind in sorted({r["kind"] for r in selected}):
            cohort = [r for r in selected if r["kind"] == kind]
            by_pair = defaultdict(list)
            for row in cohort:
                by_pair[row["id"]].append(row)
            descriptor = dict(pairs=len(by_pair), seeds=len(cohort), episodes=len({
                episode for r in cohort for episode in r["episodes"]}), comparisons={},
                inference="descriptive; pairs may share episodes")
            for camera in cohort[0]["camera"]:
                scores = {}
                for component in ("image", "state", "interaction", "image_at_a", "image_at_b",
                                  "image_reverse_at_a", "image_reverse_at_b", "state_at_a", "state_at_b"):
                    scores[component] = {}
                    for metric in ("gain", "cosine", "response_mm"):
                        measures = []
                        eligible_seeds = 0
                        for versions in by_pair.values():
                            values = [r["camera"][camera][component].get(metric) for r in versions]
                            values = [v for v in values if v is not None]
                            eligible_seeds += len(values)
                            if values:
                                measures.append(float(np.mean(values)))
                        scores[component][metric] = dict(pair_mean=float(np.mean(measures)) if measures else None,
                                                         pairs=len(measures), seeds=eligible_seeds)
                descriptor["comparisons"][camera] = scores
            descriptor["sensitivity_mm"] = {
                probe: float(np.mean([np.mean([r["sensitivity_mm"][probe] for r in pair])
                                      for pair in by_pair.values()]))
                for probe in (cohort[0]["sensitivity_mm"] if cohort else {})
            }
            counts[kind] = descriptor
        result[group] = dict(counts)
    return result


def finalize_campaign(job, plan, out, emit):
    windows, val, _ = val_data(asset("splits"), job["selection"]["path"])
    plan_id = digest(plan)
    report = {}
    per_model = defaultdict(dict)
    interventions = defaultdict(dict)
    for unit in plan["units"]:
        normal, increments = read_shard(out, plan_id, unit)
        label = unit["entry"]["label"]
        if unit["kind"] == "val476":
            for index, n, p in zip(unit["rows"], normal, increments, strict=True):
                per_model[label][index] = n, p
        else:
            for (pair_id, seed, condition), motion in zip(keys(unit), increments, strict=True):
                interventions[label].setdefault((pair_id, seed), {})[condition] = motion
    local = out / "local"
    local.mkdir(exist_ok=True)
    by_pair = {p["id"]: p for u in plan["units"] for p in u.get("pairs", [])}
    for label, rows in interventions.items():
        scores = []
        for (pair_id, seed), predictions in sorted(rows.items()):
            pair = by_pair[pair_id]
            a, b = val[pair["a"]["episode_relative"]], val[pair["b"]["episode_relative"]]
            fa, fb = pair["a"]["frame_index"], pair["b"]["frame_index"]
            require(a.held_length[fa] >= 15 and b.held_length[fb] >= 15, "Natural pair support drift")
            # Each cell uses the tool frame of the state it was given, like the recorded target.
            anchor = {"A": a.orientation[fa], "B": b.orientation[fb]}
            projected = {k: rotate(inverse(anchor[k[0]]), v[:15, :3].astype(float).sum(axis=0))[:2] * 1000
                         for k, v in predictions.items()}
            target_delta = target_difference(a, fa, b, fb)
            np.testing.assert_allclose(target_delta, pair["target_difference_mm"], rtol=0, atol=1e-10)
            cells = ("AA", "BB")
            camera = {}
            for name, suffix in (("both", ""), ("wrist", "_wrist"), ("external", "_external")):
                if "AB" + suffix not in projected:
                    continue
                camera[name] = gains(projected[cells[0]], projected["AB" + suffix], projected["BA" + suffix],
                                     projected[cells[1]], target_delta,
                                     allow_gain=pair["kind"] in GAIN_KINDS and name != "external")
            sensitivity = {k: float(np.linalg.norm(v - projected[k[0] * 2])) for k, v in projected.items()
                           if any(k.endswith(s) for s in ("_black", "_state_mask", "_shift", "_identical"))}
            scores.append(dict(id=pair_id, seed=seed, camera=camera, sensitivity_mm=sensitivity,
                               tier=pair.get("tier", "strict"), kind=pair["kind"], task=pair["task"],
                               phase=pair["phase"], episodes=[a.name, b.name], distances=pair["distances"],
                               recorded_target_difference_mm=target_delta.tolist()))
        path = local / f"{label}-natural-rows.json"
        bind(path, dict(rows=scores))
        pair_report = describe_pairs(scores)
        emit(label + "-natural-summary", dict(groups=pair_report, local_rows=str(path), local_rows_sha256=sha(path),
                                               target="recorded B-A lateral motion, each in its own tool frame",
                                               shared_episode_dependence="descriptive", test_opened=False))
        report[label] = dict(natural_pairs=len({r["id"] for r in scores}))
    if per_model:
        train = job["splits"]["train"]
        blind = Baselines(episodes(asset("splits") / "train", train), set(val),
                          val_sources={ep.source_episode for ep in val.values()})
        data = legacy_config(job["config"]["path"])["data"]["params"]["train_datasets"]
        muon = next(reference(Path(job["arrays"]["path"]), data))
        legacy = legacy_regression(muon, windows, val)
        muon_rows, muon_summary = score_archive(muon, windows, val, blind)
        emit("muon48-reference-summary", dict(groups=muon_summary, legacy=legacy, train_fits=blind.audit()))
        for label, preds in sorted(per_model.items()):
            require(set(preds) == set(range(476)), f"Incomplete validation predictions for {label}")
            norm, motion = map(np.stack, zip(*(preds[i] for i in range(476)), strict=True))
            require(not np.count_nonzero(norm[..., 6:]), "Native prediction masked channels differ")
            # Increments were decoded in the isolated native process via inference.decode.
            padded = np.pad(motion, ((0, 0), (0, 0), (0, 54)))
            arc = Archive(label, norm, padded, muon.truth, muon.mask,
                          dict(family="native", decoder="qualified inference.decode", plan_sha256=plan_id,
                               checkpoint=next(e for e in job["worker"]["entries"] if e["label"] == label)))
            rows, summary = score_archive(arc, windows, val, blind, native=True)
            receipts = archive_payload(local, arc, rows)
            emit(label + "-summary", dict(groups=summary, paired_vs_muon48=compare(rows, muon_rows), local=receipts,
                                           provenance=arc.provenance))
            report.setdefault(label, {}).update(primary=summary["all"]["horizons"]["15"][PRIMARY])
    ranking = [(row["primary"]["estimate"], label) for label, row in report.items()
               if row.get("primary", {}).get("estimate") is not None]
    if ranking:
        support = {(row["primary"]["rows"], row["primary"]["episodes"]) for row in report.values() if "primary" in row}
        require(len(support) == 1, "Selection requires identical primary support")
    chosen = sorted(ranking, key=lambda it: (-it[0], it[1]))[0][1] if ranking else None
    emit("campaign-summary", dict(models=report, native_validation_choice=chosen, plan_sha256=plan_id,
                                 predictions=sum(map(prediction_count, plan["units"])), test_opened=False))


def run(args, out, emit):
    job = load_job(args.preflight, out)
    archived_parity = read(args.parity)
    parity_now = parity_receipt(args.parity.parent, job, sha(args.preflight))
    require(archived_parity == parity_now and parity_now["passed"], "Campaign requires passing bound parity")
    frozen = prep_identity(args.prepared, job["splits"]["train"], job["splits"]["val"], job["selection"]["path"])
    pairs = frozen["pairs"]
    units = plan_work(job["worker"]["entries"], pairs, args.pairs, len(job["windows"]), job["family"], args.suite)
    plan = dict(schema="xr1-offline-campaign-v1", preflight=sha(args.preflight), parity=sha(args.parity),
                natural_plan=sha(args.prepared), pairs=args.pairs, suite=args.suite, units=units)
    plan_path = out / "campaign-plan.json"
    bind(plan_path, plan)
    path = out / "worker-request.json"
    bind(path, dict(job=job, plan=plan, out=str(out)))
    plan_id = digest(plan)
    pending = [u for u in units if not complete(out, plan_id, u)]
    emit("run-plan", dict(campaign_sha256=sha(plan_path), plan_id=plan_id, preflight=sha(args.preflight),
        parity_sha256=sha(args.parity), natural_plan_sha256=sha(args.prepared), gpus=job["gpu"],
        source=job["source"], processor=job["worker"]["processor"], candidates=job["worker"]["entries"],
        selection=job["selection"], corpus=dict(train=digest(frozen["train"]), val=digest(frozen["val"])),
        media=job["media"], family=job["family"], test_opened=False,
        counts=dict(total_shards=len(units), pending_shards=len(pending),
                    pending_predictions=sum(map(prediction_count, pending))),
        shards=[dict(id=u["id"], gpu=u["gpu"], checkpoint=u["entry"]["sha256"],
                     expected_predictions=prediction_count(u)) for u in units]))
    foreground(log_commands("_inference_worker", path, out, job, args.attempt, sorted({u["gpu"] for u in pending})))
    finalize_campaign(job, plan, out, emit)


def feature(args, out, emit):
    from feature_probe import readout
    emit("feature-readout", readout(args.receipt, args.splits))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, fn in dict(prepare=prepare, preflight=preflight, rescore=rescore, parity=parity, run=run,
                         **{"feature-readout": feature}).items():
        sub = commands.add_parser(name)
        sub.add_argument("--out", type=Path, required=True)
        sub.set_defaults(fn=fn)
        if name in {"prepare", "rescore", "feature-readout"}:
            sub.add_argument("--splits", type=Path, default=asset("splits"))
        if name in {"prepare", "rescore"}:
            sub.add_argument("--selection", type=Path, default=asset("selection476"))
        if name in {"rescore", "run"}:
            sub.add_argument("--prepared", type=Path, required=name == "run")
        if name == "rescore":
            sub.add_argument("--arrays", type=Path, default=asset("reference476"))
            sub.add_argument("--config", type=Path, default=asset("historical_config"))
            sub.add_argument("--reference-only", action="store_true")
            sub.add_argument("--last2-archive", type=Path)
        if name == "preflight":
            sub.add_argument("--family", choices=("muon48", "native"), required=True)
            sub.add_argument("--source-root", type=Path, required=True)
            sub.add_argument("--transfer", type=Path)
        if name in {"parity", "run"}:
            sub.add_argument("--preflight", type=Path, required=True)
        if name == "run":
            sub.add_argument("--parity", type=Path, required=True)
            sub.add_argument("--pairs", choices=("off", "final", "all"), default="final")
            sub.add_argument("--suite", choices=("val476", "natural", "both"), default="both")
        if name == "feature-readout":
            sub.add_argument("--receipt", type=Path, required=True)
    for name in ("_inspect", "_parity_worker", "_inference_worker"):
        sub = commands.add_parser(name)
        sub.add_argument("request", type=Path)
        if name == "_inspect":
            sub.add_argument("result", type=Path)
        else:
            sub.add_argument("gpu", type=int, choices=(0, 1))
    return p.parse_args()


def main():
    args = cli()
    if args.command == "_inspect":
        from models import inspect
        write(args.result, inspect(read(args.request)), exclusive=True)
        return
    if args.command == "_parity_worker":
        parity_worker(args.request, args.gpu)
        return
    if args.command == "_inference_worker":
        inference_worker(args.request, args.gpu)
        return
    out = args.out.resolve()
    # Restrict known workstation inputs before making any output files.
    disallowed = [asset(k).resolve() for k in ("splits", "converted", "hf_home", "historical_isolated_source",
                                              "processor", *ARCHIVED)]
    disallowed += [asset("released_base").parent.resolve(), asset("muon48_checkpoint").parent.resolve(),
                   asset("reference476").parent.resolve()]
    disallowed += [getattr(args, name).resolve() for name in ("splits", "source_root", "transfer", "last2_archive")
                   if getattr(args, name, None) is not None]
    require(not any(out.is_relative_to(path) for path in disallowed), "Output overlaps immutable input roots")
    args.attempt = str(time.time_ns())
    with lock(out):
        attempt = out / f"{args.command}-{args.attempt}"
        attempt.mkdir()
        files = []
        def emit(name, value):
            path = attempt / (name + ".json")
            write(path, value, exclusive=True)
            files.append(path)

        try:
            emit("invocation", dict(argv=sys.argv[1:], python=sys.executable, stage=args.command))
            emit("evaluator-source", evaluator_identity())
            if args.command in {"parity", "run"}:
                namespace = SSD / "xr1_offline_evaluation/xr1_offline_correction_eval_v1"
                require(out.is_relative_to(namespace), "GPU output root must be in dedicated SSD namespace")
                with lock(namespace / "dual-gpu-lock"):
                    args.fn(args, out, emit)
            else:
                args.fn(args, out, emit)
            emit("status", dict(passed=True, stage=args.command))
        except BaseException as exc:
            emit("status", dict(passed=False, stage=args.command, error=str(exc), traceback=traceback.format_exc()))
            raise
        finally:
            files.extend(out.glob(f"*-{args.attempt}.log"))
            if args.command == "parity":
                files.extend(out.glob("parity-gpu*.json"))
            evidence(out, args.command, args.attempt, files)


if __name__ == "__main__":
    main()
