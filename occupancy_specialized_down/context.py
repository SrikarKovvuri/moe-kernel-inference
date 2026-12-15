"""Isolate this experiment while reusing immutable investigation utilities."""

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "investigation"))

import bootstrap  # noqa: E402,F401
from common import Record, setup  # noqa: E402


class ExperimentRecord(Record):
    def __init__(self, path, kind, args):
        super().__init__(path, kind, args)
        self.data["source_sha256_lf"].update({str(p.relative_to(ROOT)): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted(BASE.rglob("*.py"))})
        self.data["environment_file"] = os.environ.get(
            "PHASEMOE_INVESTIGATION_ENVIRONMENT", "occupancy_specialized_down/environment/local.json")
        self.save()


def configure():
    import torch
    setup()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

