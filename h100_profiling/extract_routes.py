"""Copy real Qwen3.5 decode routes from Srikar's Phase 3 capture into a compact file.

python -m h100_profiling.extract_routes

Each case is one eight-row synchronized decode batch at one layer and step, with the
expert IDs the trained router chose. Only the IDs are kept; activations and scores
stay with the capture. Timing does not depend on their values.
"""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "qwen35_validation/results/capture/cases.jsonl"
DEST = Path(__file__).resolve().parent / "routes/qwen35_decode.json.gz"


def main():
    raw = SOURCE.read_bytes()
    cases = []
    for line in raw.decode().splitlines():
        c = json.loads(line)
        cases.append({k: c[k] for k in ("split", "group", "step", "layer", "ids", "active")})
    DEST.parent.mkdir(exist_ok=True)
    payload = dict(
        source=str(SOURCE.relative_to(ROOT)),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        experts=256,
        top_k=8,
        cases=cases,
    )
    with gzip.open(DEST, "wt") as f:
        json.dump(payload, f)
    print(f"{len(cases)} cases -> {DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
