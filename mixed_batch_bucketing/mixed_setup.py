"""Shared environment, immutable source fingerprints and recording helpers."""

import hashlib
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
PREVIOUS = ROOT / "occupancy_specialized_down"
sys.path.insert(0, str(PREVIOUS))

import context  # noqa: E402
from common import Record  # noqa: E402

TRAIN_SEEDS = (101, 202)
EVAL_SEEDS = (0, 11, 22)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths = [BASE / name for name in ("mixed_setup.py", "batches.py", "launches.py", "tune.py", "evaluate.py")]
    paths += [PREVIOUS / name for name in ("kernels.py", "context.py", "problem.py")]
    paths += [ROOT / "investigation" / name for name in ("common.py", "bootstrap.py", "workloads.py")]
    paths += [ROOT / "approach_1_individual_kernel_fusion/src/phasemoe/routing.py"]
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for path in paths}


def setup():
    import torch

    context.configure()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to collect measurements")
    return torch.cuda.current_stream()


def record(path, kind, args):
    import torch
    import triton

    run = Record(path, kind, {key: str(value) for key, value in vars(args).items()})
    props = torch.cuda.get_device_properties(0)
    run.data.update(measured_sources=source_hashes(), environment_file=None, environment={
        "device": props.name, "sm_count": props.multi_processor_count,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "memory_bytes": props.total_memory, "torch": str(torch.__version__),
        "triton": triton.__version__, "cuda": torch.version.cuda, "python": sys.version,
        "float32_precision": torch.get_float32_matmul_precision(),
        "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "stream_count": 1, "graph_replay": False,
    })
    run.save()
    return run


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
