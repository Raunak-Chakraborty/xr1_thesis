#!/usr/bin/env python3
"""Build a clean source stage and verify its exact raw-file inventory."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mibot.utils import tcp_continuation_contract as c

p = c.parent
STAGE = "STAGE.sha256"


def write_inventory(path, files):
    with path.open("x") as stream:
        for name, checksum in sorted(files.items()):
            stream.write(f"{checksum}  {name}\n")


def verify_stage(root):
    root = root.resolve(strict=True)
    manifest = p.manifest(root / STAGE)
    files = {path.relative_to(root).as_posix() for path in root.rglob("*")
             if path.is_file() and "__pycache__" not in path.parts}
    p.require(set(manifest) | {STAGE} == files and not any(
        path.is_symlink() for path in root.rglob("*")), "Unexpected staged file or symlink")
    p.verify_files(root, manifest)
    return c.verify_source(root)


def pack(output, archive):
    root = p.SOURCE_ROOT
    source = c.source_inventory(root)
    c.verify_source(root)
    outputs = {"SOURCE.child.sha256", "REVIEW.md", "RUNBOOK.md"}
    files = source | {name: p.sha(root / name) for name in sorted(outputs)}
    for path in sorted((root / "implementation_evidence").glob("*")):
        if path.is_file() and path.suffix in {".json", ".log"}:
            files[path.relative_to(root).as_posix()] = p.sha(path)
    output.mkdir(parents=True, exist_ok=False)
    for name in files:
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, dest)
    write_inventory(output / STAGE, files)
    checksum = verify_stage(output)
    print(f"CHILD_SOURCE_SHA256={checksum} files={len(source)} stage={output}", flush=True)
    if archive:
        with archive.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for name in sorted(files.keys() | {STAGE}):
                tar.add(output / name, arcname=name, recursive=False)
            stream.flush()
            os.fsync(stream.fileno())
        p.write_sidecar(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inventory")
    for action in ("pack", "verify"):
        command = commands.add_parser(action)
        command.add_argument("directory", type=Path)
        if action == "pack":
            command.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.command == "inventory":
        write_inventory(p.SOURCE_ROOT / "SOURCE.child.sha256", c.source_inventory())
    elif args.command == "pack":
        pack(args.directory.resolve(), args.archive.resolve() if args.archive else None)
    else:
        print(f"CHILD_SOURCE_SHA256={verify_stage(args.directory)}", flush=True)


if __name__ == "__main__":
    main()
