"""GPU clocks, temperature, power and clock-limit reasons sampled by nvidia-smi during
timed trials. Modal does not allow locking clocks, so they are recorded instead."""

import subprocess
import threading
import time
from datetime import datetime, timezone
from statistics import median

FIELDS = ("timestamp", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw",
          "utilization.gpu")
# Renamed in newer drivers; the first one nvidia-smi accepts is used.
REASONS = ("clocks_event_reasons.active", "clocks_throttle_reasons.active")
PERIOD_MS = 500


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


def _stamp(text):
    return datetime.strptime(text, "%Y/%m/%d %H:%M:%S.%f").replace(
        tzinfo=timezone.utc).timestamp()


def parse(line, offset=0.0):
    """One CSV sample, with nvidia-smi's local timestamp moved onto `time.time()`."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(FIELDS) + 1:
        return None
    try:
        t = _stamp(parts[0]) + offset
    except ValueError:
        return None
    sm, mem, temp, power, util = map(_number, parts[1:6])
    reasons = parts[6] if parts[6].startswith("0x") else None
    return dict(t=t, sm_mhz=sm, mem_mhz=mem, temp_c=temp, power_w=power, util=util,
                reasons=reasons)


def summary(samples, t0, t1):
    """Clock, temperature and power statistics for samples between t0 and t1."""
    rows = [s for s in samples if t0 <= s["t"] <= t1]
    out = dict(samples=len(rows))
    if not rows:
        return out

    def values(k):
        return [s[k] for s in rows if s[k] is not None]

    sm, temp, power, util = values("sm_mhz"), values("temp_c"), values("power_w"), values("util")
    if sm:
        out.update(sm_mhz_min=min(sm), sm_mhz_median=median(sm), sm_mhz_max=max(sm))
    if values("mem_mhz"):
        out["mem_mhz_median"] = median(values("mem_mhz"))
    if temp:
        out.update(temp_c_max=max(temp))
    if power:
        out.update(power_w_mean=sum(power) / len(power), power_w_max=max(power))
    if util:
        out["util_mean"] = sum(util) / len(util)
    active = {s["reasons"] for s in rows if s["reasons"] and int(s["reasons"], 16)}
    out["reasons"] = sorted(active)
    return out


class Monitor:
    """Background nvidia-smi sampler; a no-op where nvidia-smi is missing."""

    def __init__(self, gpu=0):
        self.gpu = str(gpu)
        self.samples = []
        self.error = None
        self._proc = None
        self._thread = None

    def _query(self, fields, *extra):
        return subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits",
             "-i", self.gpu, *extra], capture_output=True, text=True, timeout=10)

    def start(self):
        try:
            reasons = next(r for r in REASONS if self._query([r]).returncode == 0)
            fields = (*FIELDS, reasons)
            # nvidia-smi prints local time; align it with time.time() once.
            before = time.time()
            stamp = self._query(["timestamp"]).stdout.strip()
            offset = (before + time.time()) / 2 - _stamp(stamp)
            self._proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={','.join(fields)}",
                 "--format=csv,noheader,nounits", "-i", self.gpu, "-lms", str(PERIOD_MS)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except (OSError, StopIteration, ValueError, subprocess.SubprocessError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return self

        def read():
            for line in self._proc.stdout:
                row = parse(line, offset)
                if row is not None:
                    self.samples.append(row)

        self._thread = threading.Thread(target=read, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._thread.join(timeout=5)
            self._proc = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
