"""Stages both checkpoints and GSM8K's test split in the weights volume. CPU only.

OLMoE uses Srikar's pinned revision and shard hashes
(cross_hardware_validation/environment/prepare.py). Qwen3-30B-A3B and GSM8K are pinned
to the commits current at download, checked against the hub's LFS hashes, and recorded.
Qwen3.5-35B-A3B, staged separately (`--qwen35`), uses the revision and file digests of
Srikar's Phase 3 (qwen35_validation/environment/checkpoint.json).
"""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cross_hardware_validation.environment.prepare import JSON_FILES, REV, SHARDS

ROOT = Path("/weights")
OLMOE = "allenai/OLMoE-1B-7B-0924"
QWEN3 = "Qwen/Qwen3-30B-A3B"
GSM8K = "openai/gsm8k"
GSM8K_FILE = "main/test-00000-of-00001.parquet"
QWEN35_SPEC = Path(os.environ.get("QWEN35_CHECKPOINT",
                                  "/root/qwen35_validation/environment/checkpoint.json"))
# num_hidden_layers, hidden_size, num_experts, num_experts_per_tok, moe_intermediate_size,
# shared_expert_intermediate_size, as Srikar's staging asserts.
QWEN35_SHAPE = [40, 2048, 256, 8, 512, 512]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, expected):
    names = [n for n, h in expected.items() if h]
    with ThreadPoolExecutor(4) as pool:
        for name, got in zip(names, pool.map(lambda n: sha256(root / n), names)):
            if got != expected[name]:
                raise ValueError(f"{name}: sha256 {got} != {expected[name]}")
            print("verified", root.name, name, flush=True)


def olmoe():
    from huggingface_hub import snapshot_download

    dest = ROOT / "olmoe"
    snapshot_download(OLMOE, revision=REV, local_dir=dest, allow_patterns=[*JSON_FILES, *SHARDS])
    verify(dest, SHARDS)
    return dict(repo=OLMOE, revision=REV, files=SHARDS)


def qwen3():
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(QWEN3, files_metadata=True)
    files = {s.rfilename: s.lfs.sha256 if s.lfs else None for s in info.siblings
             if s.rfilename.endswith((".json", ".safetensors", ".txt"))
             and s.rfilename != "LICENSE"}
    dest = ROOT / "qwen3"
    snapshot_download(QWEN3, revision=info.sha, local_dir=dest, allow_patterns=list(files))
    verify(dest, files)
    cfg = json.loads((dest / "config.json").read_text())
    shape = [cfg[k] for k in ("num_hidden_layers", "num_experts", "num_experts_per_tok",
                              "hidden_size", "moe_intermediate_size")]
    if shape != [48, 128, 8, 2048, 768]:
        raise ValueError(f"Unexpected Qwen3 shape {shape}")
    return dict(repo=QWEN3, revision=info.sha, files=files)


def gsm8k():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    sha = HfApi().dataset_info(GSM8K).sha
    path = hf_hub_download(GSM8K, GSM8K_FILE, repo_type="dataset", revision=sha)
    rows = pq.read_table(path).to_pylist()
    with (ROOT / "gsm8k_test.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(dict(question=row["question"], answer=row["answer"])) + "\n")
    return dict(repo=GSM8K, revision=sha, file=GSM8K_FILE, problems=len(rows))


def file_digest(path, record):
    """Problem with one staged file against its record (size, and LFS sha256 or git blob
    sha1), or None."""
    size = path.stat().st_size
    if size != record["size"]:
        return f"{path.name}: size {size} != {record['size']}"
    with path.open("rb") as f:
        if "sha256" in record:
            got, want = hashlib.file_digest(f, "sha256").hexdigest(), record["sha256"]
        else:
            h = hashlib.sha1(f"blob {size}\0".encode())
            h.update(f.read())
            got, want = h.hexdigest(), record["blob"]
    return None if got == want else f"{path.name}: digest {got} != {want}"


def qwen35_shape(cfg):
    text = cfg["text_config"]
    return [text[k] for k in ("num_hidden_layers", "hidden_size", "num_experts",
                              "num_experts_per_tok", "moe_intermediate_size",
                              "shared_expert_intermediate_size")]


def qwen35():
    from huggingface_hub import snapshot_download

    spec = json.loads(QWEN35_SPEC.read_text())
    dest = ROOT / "qwen35"
    snapshot_download(spec["repo"], revision=spec["revision"], local_dir=dest,
                      allow_patterns=list(spec["files"]), max_workers=4)
    names = list(spec["files"])
    with ThreadPoolExecutor(4) as pool:
        problems = [p for p in pool.map(lambda n: file_digest(dest / n, spec["files"][n]), names)
                    if p]
    if problems:
        raise ValueError(f"Qwen3.5 staging failed: {problems}")
    shape = qwen35_shape(json.loads((dest / "config.json").read_text()))
    if shape != QWEN35_SHAPE:
        raise ValueError(f"Unexpected Qwen3.5 shape {shape}")
    print("verified qwen35", len(names), "files", flush=True)
    return dict(repo=spec["repo"], revision=spec["revision"], files=len(names),
                bytes=sum(r["size"] for r in spec["files"].values()))


def main_qwen35(manifest_path):
    ready = ROOT / "qwen35.json"
    if ready.exists():
        manifest = json.loads(ready.read_text())
    else:
        manifest = dict(qwen35=qwen35())
        ready.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest_path).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("ready", manifest, flush=True)


def main(manifest_path):
    ready = ROOT / "ready.json"
    if ready.exists():
        manifest = json.loads(ready.read_text())
    else:
        manifest = dict(olmoe=olmoe(), qwen3=qwen3(), gsm8k=gsm8k())
        ready.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest_path).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("ready", {k: v["revision"] for k, v in manifest.items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--qwen35":
        main_qwen35(sys.argv[2])
    else:
        main(sys.argv[1])
