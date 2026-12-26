"""Pack or install the verified evaluator and optional qualified native-source delta."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import zipfile

from artifacts import HERE, atomic, contained, manifest, read, require, sha, verify, verify_manifest
from workstation import NATIVE_KIT, source


def package(path, native):
    entries = manifest(HERE / "SOURCE.sha256")
    verify_manifest(HERE, entries)
    files = {"evaluator/" + name: contained(HERE, name) for name in entries}
    files["evaluator/SOURCE.sha256"] = HERE / "SOURCE.sha256"
    inherited = {}
    if native is not None:
        source(native, "native")
        manifest_path = native / NATIVE_KIT / "SOURCE.sha256"
        old = read(HERE / "reference/legacy_identity.json")["source_sha256"]
        for name, checksum in manifest(manifest_path).items():
            legacy_name = name.removeprefix("xr1/")
            if old.get(legacy_name) == checksum:
                inherited[name] = legacy_name
            else:
                files["native-delta/" + name] = contained(native, name)
        files["native-delta/" + NATIVE_KIT + "/SOURCE.sha256"] = manifest_path
    listing = "".join(f"{sha(src)}  {name}\n" for name, src in sorted(files.items()))
    inheritance = "".join(f"{key}  {value}\n" for key, value in sorted(inherited.items()))
    listing += hashlib.sha256(inheritance.encode()).hexdigest() + "  NATIVE_INHERITED\n"
    with atomic(path, exclusive=True) as stream:
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
            for name, src in sorted(files.items()):
                z.write(src, name)
            z.writestr("NATIVE_INHERITED", inheritance)
            z.writestr("SHA256SUMS", listing)
    checksum = path.with_suffix(path.suffix + ".sha256")
    with atomic(checksum, exclusive=True) as stream:
        stream.write(f"{sha(path)}  {path.name}\n".encode())
    print(f"Source bundle {path.resolve()}\nSHA256 {checksum.resolve()}\nNative inherited files {len(inherited)}")


def provision(bundle, out, old):
    """Called after the runbook has safely extracted and verified the source bundle."""
    delta = bundle / "native-delta"
    expected = manifest(delta / NATIVE_KIT / "SOURCE.sha256")
    rows = (bundle / "NATIVE_INHERITED").read_text().splitlines()
    inherited = dict(row.split("  ", 1) for row in rows)
    require(len(inherited) == len(rows) and set(inherited) <= set(expected), "Invalid native inheritance list")
    source(old, "muon48")
    out = out.resolve()
    require(not out.exists() and not out.is_relative_to(old.resolve()) and not out.is_relative_to(bundle.resolve()),
            "Use a fresh destination outside historical and transfer source")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".native-source-") as tmp:
        staged = Path(tmp) / "native"
        staged.mkdir()
        for name, checksum in expected.items():
            src = contained(old, inherited[name]) if name in inherited else contained(delta, name)
            verify(src, checksum)
            dest = staged / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.read_bytes())
        dest = staged / NATIVE_KIT / "SOURCE.sha256"
        dest.write_bytes((delta / NATIVE_KIT / "SOURCE.sha256").read_bytes())
        source(staged, "native")
        require(not out.exists(), "Native source output already exists")
        staged.rename(out)
    print(f"Verified Native Motion6 source {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("package")
    pack.add_argument("zip", type=Path)
    pack.add_argument("--native-source", type=Path)
    install = sub.add_parser("provision-native")
    install.add_argument("bundle", type=Path)
    install.add_argument("output", type=Path)
    install.add_argument("historical_source", type=Path)
    args = parser.parse_args()
    if args.command == "package":
        package(args.zip, args.native_source)
    else:
        provision(args.bundle, args.output, args.historical_source)


if __name__ == "__main__":
    main()
