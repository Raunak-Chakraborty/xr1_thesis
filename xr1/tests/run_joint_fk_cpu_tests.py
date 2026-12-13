#!/usr/bin/env python3
"""Offline matched-continuation tests. Framework fixtures need the real imports."""
import argparse
import importlib.util
import os
import sys
import unittest
from pathlib import Path

XR1 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(XR1), str(XR1 / "tests")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["numpy", "torch", "framework"], required=True)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled", MAX_LENGTH="12288")
    if args.suite == "framework":
        required = ("torch", "torchvision", "transformers", "lightning", "mmengine", "liger_kernel", "pytorch_optimizer")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            print("FRAMEWORK_SUITE=BLOCKED missing=" + ",".join(missing), file=sys.stderr)
            return 2
    if args.suite != "numpy":
        import torch
        torch.set_num_threads(1)
    names = ["test_joint_fk_" + args.suite]
    if args.suite == "numpy":
        names.append("test_joint_fk_evaluation")
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    return int(not result.wasSuccessful() or bool(result.skipped))


if __name__ == "__main__":
    sys.exit(main())
