"""Modal launcher. From the repository root:

modal run -m h100_profiling.modal_app --plan smoke     # L4, Triton arms only
modal run -m h100_profiling.modal_app --plan full      # parallel H100 sweep
modal run -m h100_profiling.modal_app --plan trace     # Nsight Systems / Compute

Run 2 (FlashInfer 0.7.8rc3: Frost, Colonels variants, real routing, overlap sweeps):

H100_RUN=run2 modal run -m h100_profiling.modal_app --plan smoke2   # every arm and scenario once
H100_RUN=run2 modal run -m h100_profiling.modal_app --plan run2     # independent H100 replicas
H100_RUN=run2 modal run -m h100_profiling.modal_app --plan trace2   # Nsight for the new arms

Run 3 (pinned vLLM image, FlashInfer 0.7.6.post1: Frost against vLLM's backends from decode
through prefill, for the Frost cutoff and the CUTLASS fallback at large batches):

modal deploy -m h100_profiling.modal_app
H100_RUN=run3 python -m h100_profiling.modal_app run3                 # one H100 (Modal's Python)
"""

import os
import subprocess
import sys
import time

import modal

PIN = "349acd674cd14ca3e41774ebf9e6b134bb35bd07"
WHEEL = "vllm-0.35.0rc1.dev914%2Bg349acd674-cp311-abi3-manylinux_2_28_x86_64.whl"
SHA = "bd2e6ab7883510a555e07feaaae86c6d2fb2d7587ed47b84208e655f11776610"
FI_NEW = "0.7.8rc3"

# Same container as cross_hardware_validation/modal/launch.py.
base = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "libnuma1", "libgl1", "libglib2.0-0t64", "build-essential", "ninja-build", "curl")
    .uv_pip_install(
        "torch==2.14.0+cu132",
        "torchaudio==2.11.1+cu132",
        "torchvision==0.29.2+cu132",
        "triton==3.8.0",
        "transformers==5.22.0",
        f"vllm @ https://wheels.vllm.ai/{PIN}/{WHEEL}#sha256={SHA}",
        extra_index_url="https://download.pytorch.org/whl/cu132",
        extra_options="--index-strategy unsafe-best-match",
    )
    .env(
        {
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "OMP_NUM_THREADS": "4",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_HOME": "/usr/local/cuda",
            "LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs",
        }
    )
)
NSYS = (
    "apt-get update && (apt-get install -y --no-install-recommends cuda-nsight-systems-13-2 "
    "|| apt-get install -y --no-install-recommends nsight-systems-cli) && rm -rf /var/lib/apt/lists/*"
)
ROUTES = "/routes/qwen35_decode.json.gz"


def _local(image):
    return (image.env({"H100_ROUTES": ROUTES}).add_local_dir("h100_profiling/routes", "/routes")
            .add_local_python_source("h100_profiling"))


vllm_image = base.add_local_python_source("h100_profiling")
fi_base = base.uv_pip_install(f"flashinfer-python=={FI_NEW}")
fi_image = fi_base.add_local_python_source("h100_profiling")
trace_image = base.run_commands(NSYS).add_local_python_source("h100_profiling")
fi2_image = _local(fi_base)
trace_fi_image = _local(fi_base.run_commands(NSYS))

app = modal.App("h100-moe-profiling")
out = modal.Volume.from_name("h100-moe-profiling-out", create_if_missing=True)
cache_vol = modal.Volume.from_name("h100-moe-profiling-cache", create_if_missing=True)
RUN = os.environ.get("H100_RUN", "run1")


def _work(argv, outdir, budget_s, key, save):
    import shutil

    env = dict(os.environ)
    # "fi2|fi" restores the first cache that exists and saves to the first name.
    keys = key.split("|")
    cache, saved = "/tmp/cache", f"/cache/{keys[0]}"
    for k in keys:
        if os.path.isdir(f"/cache/{k}"):
            t0 = time.time()
            shutil.copytree(f"/cache/{k}", cache, dirs_exist_ok=True, symlinks=True)
            print("restored compile cache", k, round(time.time() - t0), "s", flush=True)
            break
    env.update(TRITON_CACHE_DIR=cache + "/triton", FLASHINFER_WORKSPACE_BASE=cache + "/fi",
               XDG_CACHE_HOME=cache, VLLM_CACHE_ROOT=cache + "/vllm")
    dest = f"/out/{outdir}"
    os.makedirs(dest, exist_ok=True)
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    cmd = [sys.executable, "-u", "-m", *argv, "--out", dest]
    print("RUN", " ".join(cmd), flush=True)
    start = time.time()
    with open(f"{dest}/log.txt", "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
    if save:
        shutil.copytree(cache, saved, dirs_exist_ok=True, symlinks=True)
        cache_vol.commit()
        print("saved compile cache", key, flush=True)
    return dict(outdir=outdir, exit=proc.returncode, seconds=time.time() - start)


GPU_KW = dict(volumes={"/out": out, "/cache": cache_vol}, cpu=16.0, memory=49152, retries=0, max_containers=12)


@app.function(image=vllm_image, gpu="L4", timeout=1800, **GPU_KW)
def smoke_l4(argv, outdir, key="vllm", save=False):
    return _work(argv, outdir, 1700, key, save)


@app.function(image=vllm_image, gpu="H100!", timeout=3600, **GPU_KW)
def sweep_vllm(argv, outdir, key="vllm", save=False):
    return _work(argv, outdir, 3500, key, save)


@app.function(image=fi_image, gpu="H100!", timeout=3600, **GPU_KW)
def sweep_fi(argv, outdir, key="vllm", save=False):
    return _work(argv, outdir, 3500, key, save)


@app.function(image=trace_image, gpu="H100!", timeout=3600, **GPU_KW)
def trace(argv, outdir, key="vllm", save=False):
    return _work(argv, outdir, 3500, key, save)


# Run 2 (FlashInfer 0.7.8rc3: Frost, Colonels variants, real routing). Smaller hosts:
# the work is GPU-bound once compile caches are warm. Budgets cap each job's cost.
KW2 = dict(volumes={"/out": out, "/cache": cache_vol}, cpu=8.0, retries=0, max_containers=8)


@app.function(image=fi2_image, gpu="H100!", timeout=2400, memory=32768, **KW2)
def sweep_fi2(argv, outdir, key="fi2|fi", save=False, budget_s=1800):
    return _work(argv, outdir, budget_s, key, save)


@app.function(image=fi2_image, gpu="H100!", timeout=2400, memory=49152, **KW2)
def sweep_fi2_large(argv, outdir, key="fi2|fi", save=False, budget_s=1800):
    return _work(argv, outdir, budget_s, key, save)


@app.function(image=trace_fi_image, gpu="H100!", timeout=2400, memory=32768, **KW2)
def trace_fi(argv, outdir, key="fi2|fi", save=False, budget_s=1800):
    return _work(argv, outdir, budget_s, key, save)


@app.function(image=vllm_image, gpu="H100!", timeout=2400, memory=32768, **KW2)
def sweep_vllm3(argv, outdir, key="vllm3|vllm", save=False, budget_s=1800):
    return _work(argv, outdir, budget_s, key, save)


RUN2 = ["--scenarios", "uniform", "determinism", "tactics", "real", "overlap"]
RUN2_TOKENS = ["--tokens", "1", "2", "4", "8", "16", "32"]
RUN3_TOKENS = ["--tokens", *map(str, (1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 128, 256, 1024, 4096, 8192))]


PROBE = r"""
import importlib.metadata as md, inspect, shutil, subprocess
print("versions", {p: md.version(p) for p in ("vllm", "flashinfer-python", "nvidia-cutlass-dsl", "triton")})
print("nsys", shutil.which("nsys"), "ncu", shutil.which("ncu") or shutil.which("/usr/local/cuda/bin/ncu"))
import flashinfer
sig = inspect.signature(flashinfer.cute_dsl_fused_moe_bf16)
print("cute_dsl_fused_moe_bf16 has use_fused_finalize:", "use_fused_finalize" in sig.parameters)
try:
    from flashinfer.fused_moe import ColonelsBf16Config, MoELayer, MoEActivationPack, MoEWeightPack
    print("colonels api ok", inspect.signature(ColonelsBf16Config.prepare_weights))
except Exception as e:
    print("colonels api missing", repr(e))
from vllm.model_executor.layers.fused_moe import fused_moe
src = inspect.getsource(fused_moe.invoke_fused_moe_triton_kernel)
print("swapab gate found:", src.count("    if use_fp8_w8a8:\n        SWAP_AB = enable_swap_ab(") == 1)
"""


def jobs_for(name):
    run = ["h100_profiling.run"]
    if name == "smoke":
        return [(smoke_l4, [*run, "--image", "vllm", "--shapes", "olmoe", "mixtral", "--tokens", "1", "2",
                            "--groups", "2", "--rounds", "5", "--reps", "5"], "smoke-l4")]
    if name == "h100smoke":
        return [
            (sweep_vllm, [*run, "--image", "vllm", "--shapes", "olmoe", "--tokens", "2", "--groups", "2",
                          "--rounds", "5", "--reps", "5"], "smoke-h100-vllm"),
            (sweep_fi, [*run, "--image", "fi", "--shapes", "olmoe", "--tokens", "2", "--groups", "2",
                        "--rounds", "5", "--reps", "5", "--no-ceiling"], "smoke-h100-fi"),
        ]
    if name == "full":
        jobs = [(sweep_vllm, [*run, "--image", "vllm", "--shapes", s], f"vllm-{s}")
                for s in ("olmoe", "qwen3", "qwen35", "mixtral", "dsv3")]
        jobs.append((sweep_fi, [*run, "--image", "fi", "--shapes", "olmoe", "qwen3", "qwen35"], "fi-small"))
        jobs.append((sweep_fi, [*run, "--image", "fi", "--shapes", "mixtral", "dsv3"], "fi-large"))
        return jobs
    if name == "tracesmoke":
        return [(trace, ["h100_profiling.trace", "--shapes", "olmoe"], "trace-smoke")]
    if name == "trace":
        return [(trace, ["h100_profiling.trace", "--shapes", *grp], f"trace-{grp[0]}")
                for grp in (("olmoe", "qwen3"), ("qwen35", "mixtral"), ("dsv3",))]
    # Run 2, launched with H100_RUN=run2.
    fi = [*run, "--image", "fi"]
    if name == "smoke2":
        return [(sweep_fi2_large, [*fi, "--shapes", "olmoe", "qwen35", "dsv3", "--tokens", "1", "8", "16",
                                   "--groups", "2", "--rounds", "5", "--reps", "5", "--no-ceiling", *RUN2,
                                   "--real-rounds", "5", "--overlap-tokens", "8", "--overlap-rounds", "5",
                                   "--overlap-variants", "2", "--repeats", "10"], "smoke2", 1500)]
    if name == "run2":
        small = [(sweep_fi2, [*fi, "--shapes", "olmoe", "qwen3", "qwen35", *RUN2_TOKENS, *RUN2],
                  f"fi-small-{r}", 1200) for r in range(1, 5)]
        large = [(sweep_fi2_large, [*fi, "--shapes", "mixtral", "dsv3", *RUN2_TOKENS, *RUN2],
                  f"fi-large-{r}", 1500) for r in range(1, 3)]
        return small + large
    if name == "trace2":
        return [(trace_fi, ["h100_profiling.trace", "--set", "fi", "--shapes", "olmoe", "qwen35", "mixtral"],
                 "trace-fi", 1500)]
    # Run 3, launched with H100_RUN=run3. Frost declines T > 8 and is recorded as a warm error.
    if name == "run3":
        return [(sweep_vllm3, [*run, "--image", "vllm", "--shapes", "qwen3", "olmoe", "qwen35",
                               "--arms", "cutedsl", "cutlass", "triton_shipped", "frost", *RUN3_TOKENS,
                               "--scenarios", "uniform", "determinism", "tactics", "--repeats", "50"],
                 "vllm-prefill", 1900)]
    raise ValueError(name)


@app.local_entrypoint()
def main(plan: str = "smoke", only: str = ""):
    jobs = jobs_for(plan)
    if only:
        jobs = [j for j in jobs if j[2] in only.split(",")]
    save = plan in ("smoke", "h100smoke", "tracesmoke", "smoke2", "run3")
    calls = []
    for fn, argv, outdir, *budget in jobs:
        if budget:
            call = fn.spawn(argv, f"{RUN}/{outdir}", save=save, budget_s=budget[0])
        else:
            call = fn.spawn(argv, f"{RUN}/{outdir}", {sweep_fi: "fi", trace: "vllm"}.get(fn, "vllm"), save)
        calls.append((call, outdir))
    print("spawned", [o for _, o in calls], flush=True)
    _wait(calls)


def _wait(calls):
    for call, outdir in calls:
        try:
            print("finished", call.get(), flush=True)
        except Exception as exc:
            print("FAILED", outdir, repr(exc), flush=True)


def spawn_deployed(plan, only=""):
    """Spawns a run-2 or run-3 plan on the deployed app, so jobs outlive the local client:
    modal deploy -m h100_profiling.modal_app
    H100_RUN=run2 python -m h100_profiling.modal_app run2   (Modal's Python)"""
    names = {sweep_fi2: "sweep_fi2", sweep_fi2_large: "sweep_fi2_large", trace_fi: "trace_fi",
             sweep_vllm3: "sweep_vllm3"}
    jobs = [j for j in jobs_for(plan) if not only or j[2] in only.split(",")]
    for fn, argv, outdir, budget in jobs:
        f = modal.Function.from_name(app.name, names[fn])
        call = f.spawn(argv, f"{RUN}/{outdir}", save=plan in ("smoke2", "run3"), budget_s=budget)
        print("spawned", outdir, call.object_id, flush=True)


if __name__ == "__main__":
    spawn_deployed(*sys.argv[1:])
