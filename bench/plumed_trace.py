"""NVTX spans for the diagnostic pass and overlap measurements from Nsight Systems."""

import json
import sqlite3
import time
from unittest.mock import patch


def timeline(run):
    import torch
    from turbomace._plumed import CudaTransfer

    timings = {"PLUMED calculate": 0, "PLUMED wait": 0}
    calculate, wait = CudaTransfer._calculate, CudaTransfer.wait

    def measure(name, fn, *args):
        with torch.cuda.nvtx.range(name):
            start = time.perf_counter_ns()
            out = fn(*args)
            timings[name] += time.perf_counter_ns() - start
            return out

    def worker(transfer, batch, step, checkpoint):
        class ObservedBatch:
            def calculate(self, *args):
                return measure("PLUMED calculate", batch.calculate, *args)

        return calculate(transfer, ObservedBatch(), step, checkpoint)

    def join(transfer, step):
        return measure("PLUMED wait", wait, transfer, step)

    with patch.object(CudaTransfer, "_calculate", worker), patch.object(CudaTransfer, "wait", join):
        with torch.cuda.profiler.profile():
            run()
            torch.cuda.synchronize()
    return dict(profiled_plumed_us=timings["PLUMED calculate"]/1000, profiled_wait_us=timings["PLUMED wait"]/1000)


def analyse(path):
    """Union of device kernel intervals intersecting PLUMED calculations on the host."""
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        intervals = []
        for a, b in db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"):
            if intervals and a <= intervals[-1][1]:
                intervals[-1][1] = max(b, intervals[-1][1])
            else:
                intervals.append([a, b])
        rows = db.execute("SELECT text, start, end FROM NVTX_EVENTS WHERE text LIKE 'PLUMED %' ORDER BY start")
        host = overlap = wait = count = 0
        i = 0
        for name, a, b in rows:
            if name == "PLUMED calculate":
                count += 1
                host += b-a
                while i < len(intervals) and intervals[i][1] <= a:
                    i += 1
                j = i
                while j < len(intervals) and intervals[j][0] < b:
                    x, y = intervals[j]
                    overlap += max(0, min(b, y)-max(a, x))
                    j += 1
            elif name == "PLUMED wait":
                wait += b-a
        if not host or not intervals:
            raise ValueError("trace needs both PLUMED NVTX ranges and CUDA kernel activity")
        copies = dict(db.execute("SELECT copyKind, sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind"))
    return dict(steps=count, kernel_intersection_us=overlap/1000, calculate_us=host/1000,
                wait_us=wait/1000, fraction_overlapped=overlap/host, h2d_bytes=copies.get(1, 0), d2h_bytes=copies.get(2, 0))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    print(json.dumps(analyse(Path(sys.argv[1]).resolve()), indent=2))
