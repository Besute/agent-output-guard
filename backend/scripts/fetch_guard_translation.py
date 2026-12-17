"""Provision the pinned offline translation weights; never process chat text here."""

import argparse
import hashlib
import time
from pathlib import Path
from urllib.request import Request, urlopen

MODEL_REPO = "gaudi/opus-mt-mul-en-ctranslate2"
MODEL_REVISION = "fb574c2082b1a49f89e55064aca6c1fba1125474"
MODEL_FILES = {
    "config.json": "ce02c0c0d02f285d2ff34c80b0867ccb5c4a3b250a275e6d1d2884f5499a6e46",
    "shared_vocabulary.json": "cfdce5094465eece9a53361286ed393e43ac7abf23ee731f60bb2bf6c376eacd",
    "source.spm": "c4a99ea3602b29fbf901ade8b93a45efa3d7c64eab8fc5fa812383efa327a87d",
    "target.spm": "c6dce5fa58fcd7dde9e81e279b8c075bf42ee558278f73d6fb48e342029d7f19",
    "model.bin": "c60e7b8ec6025796779f17029798e3de6f862f0da5bb6cc95ed6fffde7108e1d",
}
CONNECTIONS = 12  # dropped-connection resumes tolerated for one file
ROUNDS = 2        # full passes over a file before giving up


def _total_size(url: str) -> int | None:
    try:
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            size = response.headers.get("Content-Length")
            return int(size) if size is not None else None
    except OSError:
        return None


def _download(url: str, temporary: Path, name: str) -> bool:
    """Append missing bytes with Range requests until the file is whole and hashed."""
    total = _total_size(url)
    for attempt in range(1, CONNECTIONS + 1):
        have = temporary.stat().st_size if temporary.exists() else 0
        if total is not None and have >= total:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                if have and response.status != 206:
                    # Server ignored Range: restart rather than mix halves of two files.
                    temporary.unlink(missing_ok=True)
                    continue
                expected = total if total is not None else have + int(
                    response.headers.get("Content-Length", 0) or 0)
                with temporary.open("ab") as file:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        file.write(chunk)
                if expected and temporary.stat().st_size >= expected:
                    break
        except OSError as exc:
            print(f"{name}: connection {attempt}/{CONNECTIONS} interrupted "
                  f"({exc.__class__.__name__}), resuming", flush=True)
        time.sleep(1)
    if total is not None and (not temporary.exists() or temporary.stat().st_size != total):
        return False
    with temporary.open("rb") as file:
        good = hashlib.file_digest(file, "sha256").hexdigest() == MODEL_FILES[name]
    if not good:
        # A complete but corrupt file must not be extended; force a fresh round.
        temporary.unlink(missing_ok=True)
    return good


def provision(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected_hash in MODEL_FILES.items():
        target = directory / name
        if target.is_file():
            with target.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() == expected_hash:
                    print(f"Verified {name}", flush=True)
                    continue
        temporary = target.with_suffix(target.suffix + ".part")
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}"
        print(f"Downloading {name}", flush=True)
        for _round in range(ROUNDS):
            if _download(url, temporary, name):
                temporary.replace(target)
                print(f"Verified {name}", flush=True)
                break
        else:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Could not provision {name} with a matching SHA-256")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    provision(parser.parse_args().destination)

