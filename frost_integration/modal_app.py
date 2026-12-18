"""Modal launcher for the FlashInfer Frost vLLM backend (vllm-flashinfer-frost.patch).

The backend runs small batches on Frost and the rest on vLLM's SM90 CuTeDSL experts,
sharing their weights, so its image also carries flashinfer-frost-gated-weight-group.patch.
The vLLM patch is applied over the pinned vLLM wheel (it is Python-only) and over a
sparse checkout of vLLM's tests at the same commit. From the repository root:

modal run -m frost_integration.modal_app --plan cpu   # oracle and cutoff tests, no GPU
modal run -m frost_integration.modal_app --plan gpu   # kernel tests on one H100

Shared-weight feasibility (flashinfer-frost-gated-weight-group.patch over the image's
FlashInfer 0.7.6.post1): FlashInfer's tests, then stock Frost, Frost on the CuTeDSL
layer's interleaved weights, and CuTeDSL timed on one card:

modal deploy -m frost_integration.modal_app
FROST_RUN=feas1 python -m frost_integration.modal_app feas1          # Modal's Python

The backend's GPU job: vLLM's tests for it and for the CuTeDSL experts, then the same
timing with Frost's tactic also pinned, so layout cost is separated from tuner choices:

FROST_RUN=hybrid1 python -m frost_integration.modal_app hybrid1

The backend's dispatch cutoffs, timed through vLLM against CuTeDSL:

FROST_RUN=cutoffs1 python -m frost_integration.modal_app cutoffs1

End to end (frost_integration/e2e): stage the checkpoints and GSM8K without a GPU, check
imports and engine arguments without a GPU, then a short smoke run and the full run of
OLMoE and Qwen3-30B-A3B, each on one H100:

FROST_RUN=e2e python -m frost_integration.modal_app e2e_prepare
FROST_RUN=e2e python -m frost_integration.modal_app e2e_check
FROST_RUN=e2e0 python -m frost_integration.modal_app e2e_smoke
FROST_RUN=e2e1 python -m frost_integration.modal_app e2e
"""

import os
import shutil
import subprocess
import sys
import time

import modal

from h100_profiling.modal_app import PIN, ROUTES, base

PATCH = "/patch/vllm-flashinfer-frost.patch"
KERNEL_TESTS = "tests/kernels/moe/test_flashinfer_frost_moe.py"
SELECTION_TESTS = "tests/kernels/moe/test_unquantized_backend_selection.py"
CUTEDSL_TESTS = "tests/kernels/moe/test_flashinfer_cutedsl_sm90_moe.py"
SITE = (
    "python -c \"import importlib.util, pathlib; "
    "print(pathlib.Path(importlib.util.find_spec('vllm').origin).parents[1])\""
)
FI_TAG = "f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd"  # v0.7.6.post1, the wheel in base
FI_PATCH = "/patch/flashinfer-frost-gated-weight-group.patch"
FI_SITE = SITE.replace("'vllm'", "'flashinfer'")

image = (
    base.uv_pip_install("pytest", "tblib", "pytest-asyncio")
    .run_commands(
        "git init -q /src && cd /src"
        " && git remote add origin https://github.com/vllm-project/vllm.git"
        " && git sparse-checkout set --no-cone /tests/ /pyproject.toml"
        f" && git fetch -q --depth 1 --filter=blob:none origin {PIN}"
        " && git checkout -q FETCH_HEAD"
    )
    .add_local_file("frost_integration/vllm-flashinfer-frost.patch", PATCH, copy=True)
    .add_local_file(f"frost_integration/{FI_PATCH.rpartition('/')[2]}", FI_PATCH, copy=True)
    .run_commands(
        # The wheels were built from PIN and FI_TAG, so their sources take the patches as is.
        f"cd $({SITE}) && git apply --include='vllm/*' {PATCH}",
        f"cd /src && git apply --include='tests/*' {PATCH}",
        f"cd $({FI_SITE}) && git apply --include='flashinfer/*' {FI_PATCH}",
    )
    .add_local_python_source("frost_integration", "h100_profiling")
)

FI_TESTS = "tests/moe/test_frost_low_latency_gated_weight_group.py"
BF16_TESTS = "tests/moe/test_frost_low_latency_bf16.py"
FI_REGRESSION = [
    f"{BF16_TESTS}::test_bf16_output_contract_and_independent_call_buffers",
    f"{BF16_TESTS}::test_bf16_public_layer_and_metadata_rejections",
    *(f"{BF16_TESTS}::test_bf16_activation_tactics_and_changing_graph_inputs[{i}-activation{i}]"
      for i in (0, 3, 10)),
]
FI_SPARSE = ("/tests/__init__.py", "/tests/moe/__init__.py", "/tests/moe/utils.py",
             "/tests/moe/test_frost_low_latency.py", f"/{BF16_TESTS}")

fi_image = (
    base.uv_pip_install("pytest")
    .run_commands(
        "git init -q /fisrc && cd /fisrc"
        " && git remote add origin https://github.com/flashinfer-ai/flashinfer.git"
        f" && git sparse-checkout set --no-cone {' '.join(FI_SPARSE)}"
        f" && git fetch -q --depth 1 --filter=blob:none origin {FI_TAG}"
        " && git checkout -q FETCH_HEAD"
    )
    .add_local_file(f"frost_integration/{FI_PATCH.rpartition('/')[2]}", FI_PATCH, copy=True)
    .run_commands(
        f"cd $({FI_SITE}) && git apply --include='flashinfer/*' {FI_PATCH}",
        f"cd /fisrc && git apply --include='tests/*' {FI_PATCH}",
    )
    .add_local_python_source("frost_integration", "h100_profiling")
)

app = modal.App("frost-vllm-integration")
out = modal.Volume.from_name("h100-moe-profiling-out", create_if_missing=True)
cache_vol = modal.Volume.from_name("h100-moe-profiling-cache", create_if_missing=True)
VOLUMES = {"/out": out, "/cache": cache_vol}
RUN = os.environ.get("FROST_RUN", "frost1")


def _restore(env, cache_keys):
    cache = "/tmp/cache"
    # A warm container still holds the last restore, and copytree cannot overwrite symlinks.
    shutil.rmtree(cache, ignore_errors=True)
    for key in cache_keys:
        if os.path.isdir(f"/cache/{key}"):
            t0 = time.time()
            shutil.copytree(f"/cache/{key}", cache, dirs_exist_ok=True, symlinks=True)
            print("restored compile cache", key, round(time.time() - t0), "s", flush=True)
            env.update(TRITON_CACHE_DIR=cache + "/triton", FLASHINFER_WORKSPACE_BASE=cache + "/fi",
                       XDG_CACHE_HOME=cache, VLLM_CACHE_ROOT=cache + "/vllm")
            break
    return env


def _pytest(args, outdir, budget_s, cache_keys=(), cwd="/src", env=None):
    """Runs pytest from a tests checkout, so imports resolve to the patched wheels."""
    env = env if env is not None else _restore(dict(os.environ), cache_keys)
    dest = f"/out/{outdir}"
    os.makedirs(dest, exist_ok=True)
    cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
           f"--junitxml={dest}/junit.xml", *args]
    return _stream(cmd, cwd, env, dest, budget_s, outdir)


def _stream(cmd, cwd, env, dest, budget_s, outdir):
    os.makedirs(dest, exist_ok=True)
    print("RUN", " ".join(cmd), flush=True)
    start = time.time()
    with open(f"{dest}/log.txt", "w") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        last = time.time()
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            if time.time() - last > 60:
                log.flush()
                out.commit()
                last = time.time()
            if time.time() - start > budget_s:
                proc.kill()
                log.write("KILLED: budget\n")
                break
        proc.wait()
    out.commit()
    return dict(outdir=outdir, exit=proc.returncode, seconds=time.time() - start)


@app.function(image=image, cpu=4.0, memory=8192, timeout=900, volumes=VOLUMES)
def cpu_tests(outdir):
    # The kernel tests skip without SM90; collecting them still checks imports.
    _pytest(["--collect-only", KERNEL_TESTS], outdir + "/collect", 300)
    return _pytest([SELECTION_TESTS], outdir, 600)


@app.function(image=image, gpu="H100!", cpu=8.0, memory=32768, timeout=2400, volumes=VOLUMES)
def gpu_tests(outdir, budget_s=1500):
    return _pytest([KERNEL_TESTS, SELECTION_TESTS], outdir, budget_s, ("vllm3", "vllm"))


FEAS_TOKENS = ["1", "2", "3", "4", "5", "6", "8"]


@app.function(image=fi_image, gpu="H100!", cpu=8.0, memory=32768, timeout=1800, volumes=VOLUMES)
def feasibility(outdir, tests_s=420, sweep_s=1080):
    """FlashInfer's tests for the patch, then the same-card timing sweep, in one container."""
    env = _restore(dict(os.environ), ("vllm3", "vllm"))
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    tests = _pytest([FI_TESTS, *FI_REGRESSION], outdir + "/flashinfer-tests", tests_s,
                    cwd="/fisrc", env=env)
    sweep_dir = f"/out/{outdir}/sweep"
    cmd = [sys.executable, "-u", "-m", "h100_profiling.run", "--image", "vllm",
           "--shapes", "olmoe", "qwen3", "qwen35",
           "--arms", "cutedsl", "frost", "frost_il", "frost_il_out", "--tokens", *FEAS_TOKENS,
           "--scenarios", "uniform", "determinism", "tactics", "bitwise", "--repeats", "50",
           "--no-ceiling", "--out", sweep_dir]
    sweep = _stream(cmd, "/root", env, sweep_dir, sweep_s, outdir + "/sweep")
    return dict(tests=tests, sweep=sweep)


@app.function(image=image, gpu="H100!", cpu=8.0, memory=32768, timeout=2400, volumes=VOLUMES)
def hybrid(outdir, tests_s=900, sweep_s=900):
    """vLLM's tests for the backend and for the CuTeDSL experts it falls back to, then
    stock Frost against Frost on the CuTeDSL layer's weights, autotuned and with both
    forced to the same tactic, in one container."""
    env = _restore(dict(os.environ), ("vllm3", "vllm"))
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    tests = _pytest([KERNEL_TESTS, SELECTION_TESTS, CUTEDSL_TESTS], outdir + "/vllm-tests", tests_s,
                    env=env)
    sweep_dir = f"/out/{outdir}/sweep"
    cmd = [sys.executable, "-u", "-m", "h100_profiling.run", "--image", "vllm",
           "--shapes", "olmoe", "qwen3", "qwen35",
           "--arms", "cutedsl", "frost", "frost_il", "--tokens", *FEAS_TOKENS,
           "--scenarios", "uniform", "determinism", "tactics", "pinned", "--repeats", "50",
           "--no-ceiling", "--out", sweep_dir]
    sweep = _stream(cmd, "/root", env, sweep_dir, sweep_s, outdir + "/sweep")
    return dict(tests=tests, sweep=sweep)


CUTOFF_SWEEPS = {
    # Every Frost-sized batch, with the raw Frost kernel on the same weights as the
    # integration-overhead baseline, and real decode routing for Qwen3.5.
    "decode": (["cutedsl", "flashinfer_frost", "frost_il"], ["1", "2", "3", "4", "5", "6", "7", "8"],
               ["uniform", "determinism", "tactics", "real"]),
    # Batches past every cutoff, where the backend should be exactly CuTeDSL.
    "large": (["cutedsl", "flashinfer_frost"], ["16", "128", "1024", "8192"], ["uniform", "determinism"]),
}


@app.function(image=image.add_local_dir("h100_profiling/routes", ROUTES.rpartition("/")[0]),
              gpu="H100!", cpu=8.0, memory=32768, timeout=2400, volumes=VOLUMES)
def cutoffs(outdir, decode_s=1080, large_s=720):
    """The flashinfer_frost backend timed through vLLM against CuTeDSL, so the cutoffs
    include its integration overhead. Frost runs every batch of up to 8 tokens here."""
    env = _restore(dict(os.environ), ("vllm3", "vllm"))
    env.update(VLLM_FLASHINFER_FROST_MAX_TOKENS="8", H100_ROUTES=ROUTES)
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    runs = {}
    for name, budget in (("decode", decode_s), ("large", large_s)):
        arms, tokens, scenarios = CUTOFF_SWEEPS[name]
        sweep_dir = f"/out/{outdir}/{name}"
        cmd = [sys.executable, "-u", "-m", "h100_profiling.run", "--image", "vllm",
               "--shapes", "olmoe", "qwen3", "qwen35", "--arms", *arms, "--tokens", *tokens,
               "--scenarios", *scenarios, "--repeats", "50", "--no-ceiling", "--out", sweep_dir]
        runs[name] = _stream(cmd, "/root", env, sweep_dir, budget, f"{outdir}/{name}")
    return runs


weights = modal.Volume.from_name("frost-e2e-weights", create_if_missing=True, version=2)
# Srikar's request bank, streaming metrics and pinned OLMoE revision, used unchanged.
# Its package has no __init__.py, so the files are copied rather than found by import.
SERVING = ("cross_hardware_validation/workloads/serving.py",
           "cross_hardware_validation/benchmarks/serving/common.py",
           "cross_hardware_validation/environment/prepare.py")


def _with_serving(img):
    for path in SERVING:
        img = img.add_local_file(path, f"/root/{path}")
    return img


prep_image = _with_serving(
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub", "pyarrow")
    .add_local_python_source("frost_integration", "h100_profiling")
)
e2e_image = _with_serving(image)
E2E_VOLUMES = {**VOLUMES, "/weights": weights.read_only()}
E2E_PLANS = {
    "smoke": dict(reps=1, seconds={"olmoe": 900, "qwen3": 1200}),
    "full": dict(reps=5, seconds={"olmoe": 1500, "qwen3": 2700}),
}


@app.function(image=prep_image, cpu=4.0, memory=8192, timeout=3600,
              volumes={"/out": out, "/weights": weights})
def e2e_prepare(outdir):
    from frost_integration.e2e.prepare import main

    main(f"/out/{outdir}/manifest.json")
    weights.commit()
    out.commit()


@app.function(image=e2e_image, cpu=4.0, memory=16384, timeout=900, volumes=E2E_VOLUMES)
def e2e_check(outdir):
    """Imports, engine arguments and request plans, without a GPU."""
    env = dict(os.environ, PYTHONPATH="/root")
    cmd = [sys.executable, "-u", "-m", "frost_integration.e2e.check"]
    return _stream(cmd, "/root", env, f"/out/{outdir}", 600, outdir)


@app.function(image=e2e_image, gpu="H100!", cpu=8.0, memory=49152, timeout=4800,
              volumes=E2E_VOLUMES, scaledown_window=2)
def e2e(outdir, plan="full"):
    """OLMoE, then Qwen3-30B-A3B if OLMoE completed, each in alternating deployments of
    the default backend and flashinfer_frost."""
    cfg = E2E_PLANS[plan]
    env = _restore(dict(os.environ), ("vllm3", "vllm"))
    env.pop("VLLM_FLASHINFER_FROST_MAX_TOKENS", None)
    env["PYTHONPATH"] = "/root"
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    runs = {}
    for model, seconds in cfg["seconds"].items():
        dest = f"{outdir}/{model}"
        cmd = [sys.executable, "-u", "-m", "frost_integration.e2e.run", "--model", model,
               "--out", f"/out/{dest}", "--seconds", str(seconds), "--reps", str(cfg["reps"])]
        cmd += ["--smoke"] if plan == "smoke" else []
        runs[model] = _stream(cmd, "/root", env, f"/out/{dest}", seconds + 120, dest)
        if runs[model]["exit"]:
            break
    return runs


@app.local_entrypoint()
def main(plan: str = "cpu"):
    fn = {"cpu": cpu_tests, "gpu": gpu_tests}[plan]
    print("finished", fn.remote(f"{RUN}/{plan}-tests"), flush=True)


DEPLOYED = {
    "feas1": ("feasibility", {}),
    "hybrid1": ("hybrid", {}),
    "cutoffs1": ("cutoffs", {}),
    "e2e_prepare": ("e2e_prepare", {}),
    "e2e_check": ("e2e_check", {}),
    "e2e_smoke": ("e2e", dict(plan="smoke")),
    "e2e": ("e2e", dict(plan="full")),
}


# Follow-up end-to-end studies, each on one H100:
#   OLMoE autotuned in 12 alternating deployments with the chosen tactics recorded, then
#   in 6 deployments that serve the tactics most of them chose (e2e_tactics, after the
#   cheaper e2e_tactics_smoke); Qwen3.5-35B-A3B, staged on CPU first (e2e_prepare_qwen35),
#   with a fit check (e2e_qwen35_fit) before its comparison (e2e_qwen35):
#
#   FROST_RUN=e2e2 python -m frost_integration.modal_app e2e_tactics
qwen35_prep_image = prep_image.add_local_file(
    "qwen35_validation/environment/checkpoint.json",
    "/root/qwen35_validation/environment/checkpoint.json")
# Steps run in order and stop at the first failure: ("run", model, name, options) runs
# frost_integration.e2e.run into <outdir>/<name>; ("pin", source, name) builds a pinned
# autotune store from the stores a run recorded.
MORE_PLANS = {
    "tactics_smoke": [
        ("run", "olmoe", "tuned", dict(reps=1, seconds=900, smoke=True)),
        ("pin", "tuned", "pinned_store"),
        ("run", "olmoe", "pinned", dict(reps=1, seconds=600, smoke=True, pinned="pinned_store")),
    ],
    "tactics": [
        ("run", "olmoe", "tuned", dict(reps=11, seconds=2400)),
        ("pin", "tuned", "pinned_store"),
        ("run", "olmoe", "pinned", dict(reps=5, seconds=1200, pinned="pinned_store")),
    ],
    "qwen35_fit": [("run", "qwen35", "qwen35", dict(reps=1, seconds=1200, smoke=True))],
    "qwen35": [("run", "qwen35", "qwen35", dict(reps=5, seconds=2400))],
}


@app.function(image=qwen35_prep_image, cpu=4.0, memory=8192, timeout=3600,
              volumes={"/out": out, "/weights": weights}, scaledown_window=2)
def e2e_prepare_qwen35(outdir):
    from frost_integration.e2e.prepare import main_qwen35

    main_qwen35(f"/out/{outdir}/manifest.json")
    weights.commit()
    out.commit()


@app.function(image=e2e_image, gpu="H100!", cpu=8.0, memory=49152, timeout=4800,
              volumes=E2E_VOLUMES, scaledown_window=2)
def e2e_more(outdir, plan, wall_s=None):
    """wall_s caps the container's whole lifetime, cache restore included, by shortening
    each run step's deadline; run.py then launches only deployments that fit."""
    import json

    start = time.time()
    env = _restore(dict(os.environ), ("vllm3", "vllm"))
    env.pop("VLLM_FLASHINFER_FROST_MAX_TOKENS", None)
    env["PYTHONPATH"] = "/root"
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    runs = {}
    for step in MORE_PLANS[plan]:
        # A preempted input restarts here on another GPU. Steps it finished are kept,
        # since pairs never span steps; a partial step moves aside and reruns in full.
        dest = f"/out/{outdir}/{step[2]}"
        done = f"{dest}/pinned.json" if step[0] == "pin" else f"{dest}/session.json"
        if os.path.exists(done) and (step[0] == "pin" or json.load(open(done)).get(
                "status") == "complete"):
            print("kept finished step", step[2], flush=True)
            continue
        if os.path.exists(dest):
            n = 1
            while os.path.exists(f"{dest}.attempt{n}"):
                n += 1
            os.rename(dest, f"{dest}.attempt{n}")
            print("moved partial step to", f"{dest}.attempt{n}", flush=True)
        if step[0] == "pin":
            _, source, name = step
            cmd = [sys.executable, "-u", "-m", "frost_integration.e2e.tactics", "--sources",
                   f"/out/{outdir}/{source}/autotune", "--dest", f"/out/{outdir}/{name}"]
            budget = 300
        else:
            _, model, name, cfg = step
            seconds = cfg["seconds"]
            if wall_s:
                seconds = min(seconds, int(wall_s - (time.time() - start)) - 180)
                if seconds < 600:
                    print("wall budget leaves", seconds, "s for", name, "- stopping", flush=True)
                    break
                print("wall budget gives", name, seconds, "s", flush=True)
            cmd = [sys.executable, "-u", "-m", "frost_integration.e2e.run", "--model", model,
                   "--out", f"/out/{outdir}/{name}", "--seconds", str(seconds),
                   "--reps", str(cfg["reps"])]
            cmd += ["--smoke"] if cfg.get("smoke") else []
            cmd += ["--pinned", f"/out/{outdir}/{cfg['pinned']}"] if cfg.get("pinned") else []
            budget = seconds + 120
        runs[name] = _stream(cmd, "/root", env, f"/out/{outdir}/{name}", budget,
                             f"{outdir}/{name}")
        if runs[name]["exit"]:
            break
    return runs


DEPLOYED.update({
    "e2e_tactics_smoke": ("e2e_more", dict(plan="tactics_smoke")),
    "e2e_tactics": ("e2e_more", dict(plan="tactics")),
    "e2e_prepare_qwen35": ("e2e_prepare_qwen35", {}),
    "e2e_qwen35_fit": ("e2e_more", dict(plan="qwen35_fit")),
    "e2e_qwen35": ("e2e_more", dict(plan="qwen35")),
    # At most 40 minutes of H100 including the cache restore, about $2.90.
    "e2e_qwen35_capped": ("e2e_more", dict(plan="qwen35", wall_s=2400)),
})


def spawn_deployed(plan):
    """Spawns a job on the deployed app, so it outlives the local client."""
    fn, kwargs = DEPLOYED[plan]
    call = modal.Function.from_name(app.name, fn).spawn(f"{RUN}/{fn}", **kwargs)
    print("spawned", call.object_id, flush=True)


if __name__ == "__main__":
    spawn_deployed(*sys.argv[1:])
