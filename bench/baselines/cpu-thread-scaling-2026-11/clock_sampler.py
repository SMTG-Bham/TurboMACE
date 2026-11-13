#!/usr/bin/env python
"""Sample per-CPU clock (/proc/cpuinfo "cpu MHz") and busy share (/proc/stat) every INTERVAL s until SIGTERM.

On SIGTERM prints one JSON line to the file given as argv[1]: per CPU the mean MHz and the busy share over the
window, plus package energy from intel-rapl when it is readable. One process, no forks, so it barely perturbs.
"""
import json
import signal
import sys
import time

INTERVAL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
RAPL = ["/sys/class/powercap/intel-rapl:0/energy_uj", "/sys/class/powercap/intel-rapl:1/energy_uj"]


def mhz():
    out = {}
    cpu = None
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("processor"):
                cpu = int(line.split(":")[1])
            elif line.startswith("cpu MHz"):
                out[cpu] = float(line.split(":")[1])
    return out


def stat():
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                p = line.split()
                v = [int(x) for x in p[1:]]
                idle = v[3] + v[4]
                out[int(p[0][3:])] = (sum(v) - idle, sum(v))
    return out


def rapl():
    vals = []
    for p in RAPL:
        try:
            with open(p) as f:
                vals.append(int(f.read()))
        except OSError:
            vals.append(None)
    return vals


stop = False


def handler(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, handler)
s0, e0, t0 = stat(), rapl(), time.time()
sums, n = {}, 0
while not stop:
    for c, v in mhz().items():
        sums[c] = sums.get(c, 0.0) + v
    n += 1
    for _ in range(int(INTERVAL / 0.05)):
        if stop:
            break
        time.sleep(0.05)
s1, e1, t1 = stat(), rapl(), time.time()
busy = {c: (s1[c][0] - s0[c][0]) / max(1, s1[c][1] - s0[c][1]) for c in s1 if c in s0}
watts = [((b - a) / 1e6 / (t1 - t0)) if (a is not None and b is not None and b >= a) else None for a, b in zip(e0, e1)]
rec = {"samples": n, "seconds": t1 - t0, "mhz": {c: v / max(1, n) for c, v in sums.items()}, "busy": busy,
       "pkg_watts": watts}
with open(sys.argv[1], "w") as f:
    json.dump(rec, f)
