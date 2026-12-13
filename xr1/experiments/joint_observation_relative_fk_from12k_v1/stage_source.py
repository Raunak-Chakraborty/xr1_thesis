#!/usr/bin/env python3
"""Checksum the child source inventory and pack an isolated staging copy."""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mibot.utils import joint_fk_contract as c

p = c.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["manifest", "pack", "verify"])
    parser.add_argument("--source-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "manifest":
        p.require(args.output is not None, "Specify a fresh manifest output")
        with args.output.open("x") as stream:
            for name in c.source_inventory(c.ROOT):
                stream.write(f"{p.sha(c.ROOT / name)}  {name}\n")
        print(p.sha(args.output))
        return
    files = c.verify_source(c.ROOT, args.source_sha256)
    if args.command == "verify":
        print(f"CHILD_SOURCE=PASS {len(files)}")
        return
    output = args.output.resolve()
    p.require(not output.is_relative_to(c.ROOT), "Use a fresh external staging directory")
    output.mkdir(exist_ok=False)
    for name in sorted(set(files) | {"SOURCE.sha256", "SOURCE.child.sha256"}):
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(c.ROOT / name, dest)
    c.verify_source(output, args.source_sha256)


if __name__ == "__main__":
    main()
