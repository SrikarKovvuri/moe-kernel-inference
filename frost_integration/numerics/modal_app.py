"""Modal launcher for the Qwen3 numerics study (frost_integration/numerics).

It uses the end-to-end image, staged weights and volumes defined in
frost_integration.modal_app, and reads e2e1's outputs from the out volume. From the
repository root:

modal deploy -m frost_integration.numerics.modal_app
FROST_RUN=num0 python -m frost_integration.numerics.modal_app check   # CPU: tests, pre-flight
FROST_RUN=num1 python -m frost_integration.numerics.modal_app run     # one H100
"""

import os
import subprocess
import sys

import modal

from frost_integration.modal_app import E2E_VOLUMES, _restore, _stream, e2e_image

app = modal.App("frost-numerics")
RUN = os.environ.get("FROST_RUN", "num1")
BUDGET_S = 3000


@app.function(image=e2e_image, cpu=4.0, memory=16384, timeout=1200, volumes=E2E_VOLUMES)
def check(outdir):
    """The CPU tests against the real vLLM, then the pre-flight, without a GPU."""
    env = dict(os.environ, PYTHONPATH="/root")
    tests = _stream([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                     "frost_integration/numerics/test_numerics.py"],
                    "/root", env, f"/out/{outdir}/tests", 600, f"{outdir}/tests")
    preflight = _stream([sys.executable, "-u", "-m", "frost_integration.numerics.check"],
                        "/root", env, f"/out/{outdir}", 600, outdir)
    return dict(tests=tests, preflight=preflight)


@app.function(image=e2e_image, gpu="H100!", cpu=8.0, memory=49152, timeout=BUDGET_S + 600,
              volumes=E2E_VOLUMES, scaledown_window=2)
def run(outdir, seconds=BUDGET_S):
    """Replay, per-layer comparison and sweeps, then the three production-mode arms."""
    env = _restore(dict(os.environ), ("vllm3", "vllm"))
    env.pop("VLLM_FLASHINFER_FROST_MAX_TOKENS", None)
    env["PYTHONPATH"] = "/root"
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    cmd = [sys.executable, "-u", "-m", "frost_integration.numerics.run", "--phase", "all",
           "--out", f"/out/{outdir}", "--seconds", str(seconds)]
    return _stream(cmd, "/root", env, f"/out/{outdir}", seconds + 300, outdir)


DEPLOYED = {"check": "check", "run": "run"}


def spawn_deployed(plan):
    """Spawns a job on the deployed app, so it outlives the local client."""
    call = modal.Function.from_name(app.name, DEPLOYED[plan]).spawn(f"{RUN}/{plan}")
    print("spawned", call.object_id, flush=True)


if __name__ == "__main__":
    spawn_deployed(*sys.argv[1:])
