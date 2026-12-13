"""Publish one evidence ZIP with an independent checksum."""
import hashlib
import os
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from mibot.utils import joint_fk_contract as c


def _verify_zip(path, inventory, manifest):
    with zipfile.ZipFile(path) as archive:
        c.parent.require(sorted(archive.namelist()) == sorted(["SHA256SUMS", *inventory])
                         and archive.read("SHA256SUMS") == manifest, "Evidence ZIP inventory differs")
        for name, expected in inventory.items():
            with archive.open(name) as stream:
                c.parent.require(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                                 f"Evidence ZIP member differs: {name}")


def evidence_zip(output, files, *, recover=False):
    output = Path(output)
    checksum = output.with_name(output.name + ".sha256")
    c.parent.require(files and "SHA256SUMS" not in files, "Missing or invalid evidence inventory")
    inventory = {name: c.parent.sha(file) for name, file in sorted(files.items())}
    manifest = "".join(f"{h}  {name}\n" for name, h in inventory.items()).encode()
    if output.exists():
        c.parent.require(recover, "Evidence destination already claimed")
        _verify_zip(output, inventory, manifest)
        if checksum.exists():
            c.parent.verify_sidecar(output)
            return
    else:
        c.parent.require(not checksum.exists(), "Evidence checksum already claimed")
        with NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".pending") as pending:
            with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3,
                                 allowZip64=True) as archive:
                for name, file in sorted(files.items()):
                    archive.write(file, name)
                archive.writestr("SHA256SUMS", manifest)
            pending.flush()
            os.fsync(pending.fileno())
            _verify_zip(pending.name, inventory, manifest)
            os.link(pending.name, output)
    publish_sidecar(output)


def publish_sidecar(output):
    checksum = output.with_name(output.name + ".sha256")
    with NamedTemporaryFile(mode="w", dir=output.parent, prefix=checksum.name + ".", suffix=".pending") as pending:
        pending.write(f"{c.parent.sha(output)}  {output.name}\n")
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, checksum)


def export_training(root, prepared, run_id):
    c.EXPORTS.mkdir(parents=True, exist_ok=True)
    files = {f"run/{p.relative_to(root)}": p for p in root.rglob("*")
             if p.is_file() and p.suffix not in (".ckpt", ".pending")}
    common = c.parent.read(prepared / "common.json")
    files.update({f"preparation/{name}": prepared / name for name in common["files"]})
    for name in ("common.json", "common.json.sha256", f"{run_id}/cpu_receipt.json",
                 f"{run_id}/cpu_receipt.json.sha256", f"{run_id}/recipe.json"):
        files[f"preparation/{name}"] = prepared / name
    files["source/SOURCE.child.sha256"] = c.ROOT / "SOURCE.child.sha256"
    files["source/SOURCE.sha256"] = c.ROOT / "SOURCE.sha256"
    evidence_zip(c.EXPORTS / f"{run_id}-training-evidence.zip", files)
