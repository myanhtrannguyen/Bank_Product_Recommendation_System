"""Shared experiment configuration, source fingerprints, and atomic artifact publication."""

import hashlib
import importlib.metadata
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .baselines.data import write_json


ROOT = Path(__file__).resolve().parents[1]


def read_config(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def fingerprint(paths):
    files = {str(Path(path)): sha256_file(path) for path in sorted(set(paths))}
    value = json.dumps(files, sort_keys=True).encode()
    return {"sha256": hashlib.sha256(value).hexdigest(), "files": files}


def package_versions(*names):
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def atomic_file(path, save):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        save(staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def atomic_json(path, values):
    atomic_file(path, lambda staging: write_json(staging, values))


@contextmanager
def staged_directory(destination):
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose a new output directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".santander-experiment-") as temp:
        output = Path(temp) / "result"
        output.mkdir()
        yield output
        output.rename(destination)
