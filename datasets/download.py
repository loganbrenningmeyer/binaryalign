"""Download the pinned corpus files into the ignored raw data directory."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--only", choices=["supervised"], help="Fetch only the inputs for word-alignment training"
    )
    selection.add_argument(
        "--refresh-tatoeba",
        action="store_true",
        help="Fetch a new weekly Tatoeba snapshot and update its local SHA-256 pins",
    )
    args = parser.parse_args()
    urls = json.loads((HERE / "source_urls.json").read_text())
    pins = json.loads((HERE / "source_sha256.json").read_text())
    if set(urls) != set(pins):
        raise ValueError("Source URL and digest lists differ")

    if args.only == "supervised":
        urls = {name: url for name, url in urls.items() if not name.startswith(("tatoeba/", "dgt/"))}

    def fetch(name, root, refresh=False):
        path = root / name
        if not refresh and path.exists() and digest(path) == pins[name]:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            candidate = Path(tmp.name)
        try:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "3",
                    urls[name],
                    "-o",
                    str(candidate),
                ],
                check=True,
            )
            checksum = digest(candidate)
            if not refresh and checksum != pins[name]:
                raise ValueError(
                    f"{name} differs from the pinned snapshot. Keep the existing raw copy; review upstream changes before updating the pins."
                )
            os.replace(candidate, path)
            return checksum
        finally:
            candidate.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        raw = HERE / "raw"
        raw.mkdir(exist_ok=True)
        if args.refresh_tatoeba:
            names = [n for n in urls if n.startswith("tatoeba/")]
            with tempfile.TemporaryDirectory(dir=raw) as stage:
                stage = Path(stage)
                checksums = list(pool.map(lambda n: fetch(n, stage, True), names))
                (raw / "tatoeba").mkdir(exist_ok=True)
                for name, checksum in zip(names, checksums):
                    os.replace(stage / name, raw / name)
                    pins[name] = checksum
                lock = HERE / "source_sha256.json"
                pending = stage / "pins.json"
                pending.write_text(json.dumps(pins, indent=2) + "\n")
                os.replace(pending, lock)
        list(pool.map(lambda n: fetch(n, raw), urls))


if __name__ == "__main__":
    main()
