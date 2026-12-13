#!/usr/bin/env python3
"""Stage small metadata and checksum-pinned candidate selection after training."""
import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import joint_expanded_contract as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("checkpoints", nargs="+", help="Exact basename from this run's checkpoints directory")
    args = parser.parse_args()
    run = args.run_root.resolve(strict=True)
    output = args.output.resolve()
    c.require(run.parent == c.TRAIN_RUNS.resolve(), "Use a completed isolated expanded training root")
    c.require(output.parent == (c.HPC / "exports" / c.EXPERIMENT).resolve(),
              "Use a new child of the dedicated evaluation export root")
    final_path = c.verify_sidecar(run / "final_receipt.json")
    final = c.read(final_path)
    c.require(final["schema"] == "xr1-joint-expanded-final-receipt-v2"
              and final["policy"] == c.PRIMARY and final["async_train"] is c.ASYNC_TRAIN,
              "Run did not produce a verified graceful final receipt")
    final_ck = Path(final["checkpoint"]).resolve(strict=True)
    c.require(final_ck.parent == run / "checkpoints" and c.sha(final_ck) == final["sha256"],
              "Final receipt no longer matches checkpoint")
    c.require(len(args.checkpoints) >= 2 and len(set(args.checkpoints)) == len(args.checkpoints),
              "Select at least two unique expanded checkpoints")
    output.mkdir(parents=True, exist_ok=False)
    files = ("cpu_receipt.json", "cpu_receipt.json.sha256", "policy_inventories.json",
             "recipe.json", "optimizer_contract.json", "effective_config.json", "qualification.json", "final_receipt.json",
             "final_receipt.json.sha256")
    for name in files:
        shutil.copyfile(run / name, output / name)
    receipt = c.verify_prepared(output, workstation=True)
    c.require(c.sha(output / "cpu_receipt.json") == final["cpu_receipt_sha256"]
              and receipt["status"] == "FINALIZED"
              and final["recipe_sha256"] == receipt["recipe_sha256"]
              and final["effective_config_sha256"] == receipt["effective_config_sha256"],
              "Run is not bound to a finalized CPU receipt")
    c.verify_files(output, {name: receipt["prepared_files"][name] for name in
                             ("recipe.json", "optimizer_contract.json", "effective_config.json", "policy_inventories.json")})
    import torch
    from mibot.utils.joint_expanded_checkpoint import binding, validate_checkpoint

    recipe = c.read(output / "recipe.json")
    policy = c.read(output / "policy_inventories.json")[c.PRIMARY]
    optimizer = c.read(output / "optimizer_contract.json")
    expected = binding(recipe, policy, c.sha(output / "effective_config.json"))
    records = []
    for name in args.checkpoints:
        match = re.fullmatch(r"joint-([0-9]{6})(-graceful)?\.ckpt", name)
        c.require(match is not None, f"Unexpected checkpoint basename: {name}")
        step = int(match[1])
        c.require(0 < step <= final["global_step"]
                  and (step % 2000 == 0 or bool(match[2]) and step == final["global_step"]),
                  f"Checkpoint step differs from audited save cadence: {name}")
        rel = Path("checkpoints") / name
        path = (run / rel).resolve(strict=True)
        c.require(path.parent == run / "checkpoints" and path.is_file(), f"Checkpoint outside run: {path}")
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        c.require(validate_checkpoint(state, expected, policy, inspect_optimizer=False,
                                       optimizer_spec=optimizer) == step, "Joint candidate checkpoint step differs")
        del state
        records.append(dict(step=step, label=path.stem, file=rel.as_posix(), graceful=bool(match[2]), sha256=c.sha(path)))
    c.require(len({r["sha256"] for r in records}) == len(records), "Candidate files contain identical checkpoint bytes")
    c.exclusive_json(output / "candidates.json", dict(schema="xr1-joint-expanded-eval-candidates-v2",
                     cpu_receipt_sha256=c.sha(output / "cpu_receipt.json"), checkpoints=records))
    c.write_sidecar(output / "candidates.json")
    with (output / "CHECKPOINTS.sha256").open("x") as stream:
        for record in records:
            stream.write(f"{record['sha256']}  {record['file']}\n")
    with (output / "checkpoint_files.txt").open("x") as stream:
        for record in records:
            stream.write(record["file"] + "\n")
    print(f"EVAL_METADATA={output}\nCHECKPOINT_SOURCE={run}", flush=True)


if __name__ == "__main__":
    main()
