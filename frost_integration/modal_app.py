"""Modal launcher for the FlashInfer Frost vLLM backend (vllm-flashinfer-frost.patch).

The patch is applied over the pinned vLLM wheel (it is Python-only) and over a
sparse checkout of vLLM's tests at the same commit. From the repository root:

modal run -m frost_integration.modal_app --plan cpu   # oracle and cutoff tests, no GPU
modal run -m frost_integration.modal_app --plan gpu   # kernel tests on one H100
"""

import os
import shutil
import subprocess
import sys
import time

import modal

from h100_profiling.modal_app import PIN, base

PATCH = "/patch/vllm-flashinfer-frost.patch"
KERNEL_TESTS = "tests/kernels/moe/test_flashinfer_frost_moe.py"
SELECTION_TESTS = "tests/kernels/moe/test_unquantized_backend_selection.py"
SITE = (
    "python -c \"import importlib.util, pathlib; "
    "print(pathlib.Path(importlib.util.find_spec('vllm').origin).parents[1])\""
)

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
    .run_commands(
        # The wheel was built from PIN, so its sources take the patch as is.
        f"cd $({SITE}) && git apply --include='vllm/*' {PATCH}",
        f"cd /src && git apply --include='tests/*' {PATCH}",
    )
    .add_local_python_source("frost_integration", "h100_profiling")
)

app = modal.App("frost-vllm-integration")
out = modal.Volume.from_name("h100-moe-profiling-out", create_if_missing=True)
cache_vol = modal.Volume.from_name("h100-moe-profiling-cache", create_if_missing=True)
VOLUMES = {"/out": out, "/cache": cache_vol}
RUN = os.environ.get("FROST_RUN", "frost1")


def _pytest(args, outdir, budget_s, cache_keys=()):
    """Runs pytest from the tests checkout, so `vllm` imports the patched wheel."""
    env = dict(os.environ)
    cache = "/tmp/cache"
    for key in cache_keys:
        if os.path.isdir(f"/cache/{key}"):
            t0 = time.time()
            shutil.copytree(f"/cache/{key}", cache, dirs_exist_ok=True, symlinks=True)
            print("restored compile cache", key, round(time.time() - t0), "s", flush=True)
            env.update(TRITON_CACHE_DIR=cache + "/triton", FLASHINFER_WORKSPACE_BASE=cache + "/fi",
                       XDG_CACHE_HOME=cache, VLLM_CACHE_ROOT=cache + "/vllm")
            break
    dest = f"/out/{outdir}"
    os.makedirs(dest, exist_ok=True)
    cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
           f"--junitxml={dest}/junit.xml", *args]
    print("RUN", " ".join(cmd), flush=True)
    start = time.time()
    with open(f"{dest}/log.txt", "w") as log:
        proc = subprocess.Popen(cmd, cwd="/src", env=env, stdout=subprocess.PIPE,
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


@app.local_entrypoint()
def main(plan: str = "cpu"):
    fn = {"cpu": cpu_tests, "gpu": gpu_tests}[plan]
    print("finished", fn.remote(f"{RUN}/{plan}-tests"), flush=True)
