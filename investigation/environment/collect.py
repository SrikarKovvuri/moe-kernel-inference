"""Read-only environment and repository inventory; no timing experiments."""

import argparse
import ast
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30, cwd=ROOT)
        return {"argv": args, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"argv": args, "error": str(exc)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Refusing to overwrite an environment record")
    paths = command(["git", "ls-files"])["stdout"].splitlines()
    inventory = []
    for name in paths:
        path = ROOT / name
        data = path.read_bytes()
        row = {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if path.suffix == ".py":
            row["definitions"] = [
                {"name": n.name, "line": n.lineno, "end_line": n.end_lineno}
                for n in ast.walk(ast.parse(data))
                if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
            ]
        inventory.append(row)
    props = {}
    if torch.cuda.is_available():
        device = torch.cuda.get_device_properties(0)
        for name in dir(device):
            if not name.startswith("_"):
                value = getattr(device, name)
                if isinstance(value, (str, int, float, bool)):
                    props[name] = value
        props["representation"] = str(device)
    packages = {}
    for name in ("torch", "triton", "numpy", "matplotlib", "pytest", "transformers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    record = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": packages, "cuda_runtime": torch.version.cuda,
        "device_properties": props, "tools": {k: shutil.which(k) for k in ("ncu", "nsys", "nvidia-smi")},
        "git_head": command(["git", "rev-parse", "HEAD"]),
        "git_status": command(["git", "status", "--porcelain"]),
        "nvidia_smi": command(["nvidia-smi", "-q"]),
        "compute_processes": command(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"]),
        "cpu": command(["lscpu"]), "inventory": inventory,
        "scope": "Read-only local device discovery; no A100 claim; no privileged changes",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Inventoried {len(inventory)} files; GPU: {props.get('name')}; tools: {record['tools']}")


if __name__ == "__main__":
    main()
