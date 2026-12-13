#!/usr/bin/env python3
"""Run the NumPy or real framework CPU fixture suite, without fetching assets."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

XR1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XR1))


FRAMEWORK_MODULES = (
    "test_joint_expanded_framework", "test_doosan_joint_framework", "test_doosan_contract", "test_doosan_dataset",
    "test_doosan_datamodule", "test_doosan_motion_focus", "test_doosan_motion_loss",
    "test_claix_collate", "test_claix_replay", "test_claix_checkpoint", "test_doosan_io_cache",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["numpy", "torch", "framework"], required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.receipt and args.suite != "framework":
        parser.error("Only executed framework qualification can write a framework receipt")
    sys.path.insert(0, str(XR1 / "tests"))
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled", MAX_LENGTH="12288")
    if args.suite in ("numpy", "torch"):
        module = "test_joint_expanded_" + args.suite
        if args.suite == "torch":
            import torch
            torch.set_num_threads(1)
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(module))
        if not result.wasSuccessful():
            return 1
        if args.suite == "torch":
            return 0
        if importlib.util.find_spec("pytest") is None:
            print("LEGACY_NUMPY_PYTEST_SUITE=UNAVAILABLE pytest_missing", file=sys.stderr)
            return 0
        import pytest
        with tempfile.TemporaryDirectory(prefix=".joint-tests-", dir=XR1 / "tests") as scratch:
            return pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp", str(Path(scratch) / "pytest"),
                                str(XR1 / "tests/test_doosan_joint_numpy.py")])
    required = ("torch", "torchvision", "transformers", "lightning", "mmengine", "liger_kernel", "pytorch_optimizer")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        print("FRAMEWORK_SUITE=BLOCKED missing=" + ",".join(missing), file=sys.stderr)
        print("PENDING_MODULES=" + ",".join(FRAMEWORK_MODULES), file=sys.stderr)
        return 2
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled", MAX_LENGTH="12288")
    import torch

    torch.set_num_threads(1)
    modules = tuple(name for name in FRAMEWORK_MODULES if not args.receipt or name != "test_joint_expanded_framework")
    tests = unittest.defaultTestLoader.loadTestsFromNames(modules)
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if not result.wasSuccessful() or result.skipped:
        return 2
    from mibot.utils.doosan_action_contract import canonical_json, sha256, write_json
    from mibot.utils.doosan_joint_artifacts import source_manifest
    from tools.run_joint_relative_longrun import FRAMEWORK_SCHEMA, framework_versions, optimizer_qualification

    optimizer = optimizer_qualification()
    if args.receipt:
        write_json(args.receipt, {"schema": FRAMEWORK_SCHEMA, "status": "PASS", "tests": result.testsRun,
                                  "modules": list(modules), "versions": framework_versions(),
                                  "optimizer": optimizer,
                                  "source_manifest_sha256": sha256(canonical_json(source_manifest()))})
    print(f"FRAMEWORK_SUITE=PASS tests={result.testsRun} fixture_processor_and_backbone_only=true")
    return 0


if __name__ == "__main__":
    sys.exit(main())
