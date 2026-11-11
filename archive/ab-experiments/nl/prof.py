"""TM_PROFILE per-op medians. usage: prof.py MODEL DEVICE(cpu|cuda) PREC n calls
SrTiO3 perovskite(n) (5 n^3 atoms), fixed graph, energy+forces+stress."""
import os, sys, re, tempfile, numpy as np, collections
os.environ["TM_PROFILE"] = "1"
sys.path.insert(0, os.path.join(os.getcwd(), "bench"))
from memory_breakdown import perovskite
from turbomace import load
from turbomace.neighbors import build_graph
path, dev, prec, n, calls = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
at = perovskite(n)
tm = load(path, device="cuda:0" if dev == "cuda" else "cpu", precision=prec)
g, cells, pbcs = build_graph([at], tm.r_max, tm.species_of)
g.version = 12345
import time
tf = tempfile.TemporaryFile(mode="w+")
saved = os.dup(2); os.dup2(tf.fileno(), 2)
wall = []
for i in range(calls + 3):
    t0 = time.perf_counter(); tm.compute_graph(g, forces=True, virial=True); wall.append(time.perf_counter() - t0)
os.dup2(saved, 2)
tf.seek(0); lines = tf.read().splitlines()
print(f"{os.path.basename(path)} {dev} {prec} N={len(at)} E={len(g.sender)} wall median {np.median(wall[3:])*1e3:.2f} ms")
calls_l, cur = [], []
if dev == "cpu":
    prev = None
    for L in lines:
        m = re.match(r"(fwd|bwd) (\S+)\s+([\d.]+) ms", L)
        if not m: continue
        if m.group(1) == "fwd" and prev == "bwd": calls_l.append(cur); cur = []
        prev = m.group(1); cur.append((m.group(1) + " " + m.group(2), float(m.group(3))))
    calls_l.append(cur)
else:
    for L in lines:
        m = re.match(r"cuda (.+?)\s+([\d.]+) ms", L)
        if not m: continue
        if m.group(1).startswith("TOTAL"): calls_l.append(cur); cur = []; continue
        cur.append((m.group(1).strip(), float(m.group(2))))
calls_l = calls_l[3:]
K = len(calls_l[0])
tot = 0; agg = collections.defaultdict(float)
for k in range(K):
    med = np.median([c[k][1] for c in calls_l if len(c) == K]); tot += med
    name = calls_l[0][k][0]
    print(f"  {k:3d} {name:34s} {med:9.3f}")
    agg[re.sub(r"\d+$", "", name.split("[")[0])] += med
print(f"  sum {tot:.3f} ms")
for k, v in sorted(agg.items(), key=lambda x: -x[1]): print(f"  AGG {k:30s} {v:9.3f} {100*v/tot:5.1f}%")
