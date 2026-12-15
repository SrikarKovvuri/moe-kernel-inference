"""Check recovered files against recorded hashes; no torch, GPU or Git required."""

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "source-manifest.json").read_text(encoding="utf-8"))
    failures = []
    for entry in manifest["files"]:
        path = root / entry["path"]
        if not path.is_file():
            failures.append(f"missing: {entry['path']}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            failures.append(f"changed: {entry['path']}")
    if failures:
        raise SystemExit("Snapshot verification failed:\n" + "\n".join(failures))
    print(f"Verified {len(manifest['files'])} historical files against SHA-256 manifest")


if __name__ == "__main__":
    main()
