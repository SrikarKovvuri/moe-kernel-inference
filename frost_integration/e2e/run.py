"""Alternating deployments for one model under a wall deadline. Called by the Modal job.

Arms alternate as in Srikar's `schedule` (stock, frost, frost, stock, ...), so stopping
at the deadline leaves complete pairs of repetitions. A failed deployment stops the model.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from cross_hardware_validation.benchmarks.serving.common import read, schedule, write

from .reduce import reduce
from .workload import ARMS, MODELS


def launch(cmd, seconds):
    # The engine core is a grandchild; kill the whole group so it releases the GPU.
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        return proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        return None
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    session = dict(model=a.model, reps=a.reps, smoke=a.smoke, deadline_s=a.seconds,
                   pinned=str(a.pinned) if a.pinned else None, launches=[], status="running")
    end = time.monotonic() + a.seconds
    first, startups, per_rep, recheck = set(), [], [], []
    try:
        for i, (arm, reps) in enumerate(schedule(list(ARMS), a.reps)):
            name, left = f"{i}_{arm}", end - time.monotonic()
            if per_rep and arm in first:
                need = 1.15 * (median(startups) + median(per_rep) * len(reps)
                               + median(recheck or [0])) + 30
                if need > left:
                    session.update(status="deadline",
                                   reason=f"{name} needs {need:.0f} s, {left:.0f} left")
                    break
            cmd = [sys.executable, "-u", "-m", "frost_integration.e2e.deploy", "--model", a.model,
                   "--arm", arm, "--name", name, "--out", str(a.out), "--reps", *map(str, reps)]
            cmd += ["--first"] if arm not in first else []
            cmd += ["--smoke"] if a.smoke else []
            cmd += ["--pinned", str(a.pinned)] if a.pinned else []
            entry = dict(arm=arm, name=name, reps=reps, start=time.time())
            session["launches"].append(entry)
            write(a.out / "session.json", session)
            print("launch", name, reps, "seconds left", round(left), flush=True)
            t = time.monotonic()
            rc = launch(cmd, left)
            entry.update(exit=rc, seconds=time.monotonic() - t)
            if rc is None:
                session.update(status="deadline", reason=f"{name} hit the deadline")
                break
            if rc:
                session.update(status="failed", reason=f"{name} exited {rc}")
                break
            rec = read(a.out / "deployments" / f"{name}.json")
            startups.append(rec["startup_s"])
            if reps:
                per_rep.append(rec["timed_s"] / len(reps))
            if arm in first:
                recheck.append(rec["accuracy_s"])
            first.add(arm)
        else:
            session["status"] = "complete"
    finally:
        write(a.out / "session.json", session)
        reduce(a.out)
    return session["status"] == "failed"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pinned", type=Path, help="pinned autotune store every deployment serves")
    sys.exit(main(p.parse_args()))
