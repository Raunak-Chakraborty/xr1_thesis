"""Checksum-bound, local-only artifacts and evidence."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
HEX = re.compile(r"[a-f0-9]{64}")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def verify(path, expected):
    require(bool(HEX.fullmatch(expected)) and sha(path) == expected, f"SHA256 mismatch: {path}")
    return expected


def contained(root, name):
    root = Path(root).resolve(strict=True)
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts, f"Unsafe path: {name}")
    path = (root / relative).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), f"File escaped source root: {name}")
    return path


def manifest(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        checksum, name = line.split("  ", 1)
        require(HEX.fullmatch(checksum) and name not in result, f"Invalid manifest at {path}")
        result[name] = checksum
    require(result, f"Empty manifest: {path}")
    return result


def verify_manifest(root, entries):
    for name, checksum in entries.items():
        verify(contained(root, name), checksum)


@contextlib.contextmanager
def atomic(path, *, exclusive=False):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=".partial-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(name, path)
        else:
            os.replace(name, path)
        parent = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        Path(name).unlink(missing_ok=True)


def write(path, value, *, exclusive=False):
    with atomic(path, exclusive=exclusive) as stream:
        stream.write(canonical(value) + b"\n")


def bind(path, identity):
    if path.exists():
        require(read(path) == identity, f"Existing output belongs to a different plan: {path}")
    else:
        write(path, identity, exclusive=True)


@contextlib.contextmanager
def lock(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def checked_receipt(path):
    checksum, name = path.with_suffix(path.suffix + ".sha256").read_text().split()
    require(name == path.name, f"Wrong receipt filename: {path}")
    verify(path, checksum)
    return read(path)


def evidence(root, stage, attempt, files):
    allowed = {".json", ".log", ".sha256"}
    target = root / f"{stage}-{attempt}-evidence.zip"
    payload = {}
    for file in files:
        file = Path(file)
        if file.is_file():
            require(file.suffix in allowed and not file.is_symlink() and file.stat().st_size <= 16 * 1024**2,
                    f"Evidence file outside allowlist or size limit: {file}")
            payload[file.relative_to(root).as_posix()] = file.read_bytes()
    checks = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                     for name, data in sorted(payload.items()))
    with atomic(target, exclusive=True) as stream:
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in sorted(payload.items()):
                archive.writestr(name, data)
            archive.writestr("SHA256SUMS", checks)
    sidecar = target.with_suffix(".zip.sha256")
    with atomic(sidecar, exclusive=True) as stream:
        stream.write(f"{sha(target)}  {target.name}\n".encode())
    print(f"Evidence {target.resolve()}\nSHA256 {sidecar.resolve()}", flush=True)
    return target
