"""CPU-only image checks: modal run -m h100_profiling.modal_probe"""

import subprocess
import sys

import modal

from .modal_app import PROBE, fi_image, trace_image

app = modal.App("h100-moe-profiling-probe")


@app.function(image=fi_image, timeout=600)
def probe_fi():
    subprocess.run([sys.executable, "-c", PROBE])


@app.function(image=trace_image, timeout=600)
def probe_trace():
    subprocess.run([sys.executable, "-c", PROBE])
    subprocess.run(["bash", "-c", "nsys --version; ls /usr/local/cuda/bin | grep -i -E 'nsys|ncu'"])


out = modal.Volume.from_name("h100-moe-profiling-out")
KEEP = ("Kernel Name", "gpu__time_duration.sum", "dram__bytes_read.sum", "throughput", "long_scoreboard",
        "pipe_tensor", "warps_active", "registers", "shared_mem", "grid_size", "achieved_occupancy")


@app.function(image=trace_image, timeout=900, volumes={"/out": out})
def export_ncu(run):
    import csv
    import glob
    import io

    for rep in sorted(glob.glob(f"/out/{run}/trace-*/ncu_*.ncu-rep")):
        raw = subprocess.run(["/usr/local/cuda/bin/ncu", "--import", rep, "--csv", "--page", "raw"],
                             capture_output=True, text=True).stdout
        lines = [ln for ln in raw.splitlines() if ln.startswith('"')]
        rows = list(csv.reader(io.StringIO("\n".join(lines))))
        if not rows:
            continue
        cols = [i for i, c in enumerate(rows[0]) if any(k in c for k in KEEP)]
        with open(rep.replace(".ncu-rep", "_raw.csv"), "w", newline="") as f:
            csv.writer(f).writerows([[r[i] for i in cols] for r in rows])
        print("exported", rep, len(rows) - 2, "kernels", len(cols), "columns")
    out.commit()


@app.local_entrypoint()
def main(export: str = ""):
    if export:
        export_ncu.remote(export)
        return
    probe_fi.remote()
    probe_trace.remote()
