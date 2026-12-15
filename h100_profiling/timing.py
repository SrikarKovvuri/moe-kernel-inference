"""Cold-L2 CUDA-graph timing and a read-only HBM ceiling, all on one stream."""

import random
import statistics
import time

import torch
import triton
import triton.language as tl

FLUSH_BYTES = 256 << 20


@triton.jit
def _read(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * BLOCK, n, step):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + offs, mask=offs < n, other=0.0, cache_modifier=".cg").to(tl.float32)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


class Reader:
    """Streams a BF16 buffer once. Reading, not writing, leaves L2 clean."""

    def __init__(self, nbytes, programs, block):
        self.buf = torch.ones(nbytes // 2, device="cuda", dtype=torch.bfloat16)
        self.out = torch.empty(programs, device="cuda", dtype=torch.float32)
        self.programs, self.block = programs, block

    def __call__(self):
        _read[(self.programs,)](self.buf, self.out, self.buf.numel(), BLOCK=self.block)


_flusher = None


def flush():
    global _flusher
    if _flusher is None:
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        _flusher = Reader(FLUSH_BYTES, 4 * sms, 4096)
    _flusher()


def graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    torch.cuda.synchronize()
    return g, out


def cold(g, reps):
    """Median event time of one replay after an L2 flush."""
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        flush()
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000)
    return statistics.median(times)


def paired(graphs, seed, rounds, before=None):
    """Srikar's protocol: every round shuffles all arms; GPU events and wall time per replay,
    with a synchronized L2 flush before each sample. ``before(r)`` may refill the
    captured inputs at the start of round r, so all arms in a round see one batch."""
    rng = random.Random(seed)
    names = list(graphs)
    samples = {n: {"event": [], "wall": []} for n in names}
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    if before is not None:
        before(0)
    for n in names:
        for _ in range(3):
            graphs[n].replay()
    torch.cuda.synchronize()
    for r in range(rounds):
        if before is not None:
            before(r)
        order = names[:]
        rng.shuffle(order)
        for n in order:
            flush()
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            a.record()
            graphs[n].replay()
            b.record()
            b.synchronize()
            samples[n]["wall"].append((time.perf_counter_ns() - t0) / 1000)
            samples[n]["event"].append(a.elapsed_time(b) * 1000)
    return samples


def ceiling(sizes_mb, reps=30):
    """Best read bandwidth per buffer size over a small launch-geometry sweep."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    for mb in sizes_mb:
        best = None
        for mult in (2, 4, 8, 16):
            for block in (2048, 4096, 8192):
                r = Reader(int(mb * 1e6) // 2 * 2, mult * sms, block)
                g, _ = graph(r)
                us = cold(g, reps)
                gbs = r.buf.numel() * 2 / us / 1e3
                if best is None or gbs > best["gbs"]:
                    best = dict(mb=mb, us=us, gbs=gbs, programs=mult * sms, block=block)
                del g, r
        x = torch.ones(int(mb * 1e6) // 2, device="cuda", dtype=torch.bfloat16)
        g, _ = graph(lambda x=x: x.sum(dtype=torch.float32))
        us = cold(g, reps)
        best["torch_sum_gbs"] = x.numel() * 2 / us / 1e3
        del g, x
        rows.append(best)
        print("ceiling", best, flush=True)
    return rows
