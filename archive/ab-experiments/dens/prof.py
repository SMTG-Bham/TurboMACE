"""prof.py WT MODEL DEVICE PREC N [CALLS]: TM_PROFILE per-op means (ms/call) of run_calls in worktree WT"""
import sys, os, subprocess, re, collections
wt, model, dev, prec, n = sys.argv[1:6]
calls = int(sys.argv[6]) if len(sys.argv) > 6 else 10
here = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, TM_PROFILE="1")
cmd = ["bash", "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/wt_run.sh", wt, "python",
       f"{here}/run_calls.py", model, dev, prec, n, str(calls), "3"]
p = subprocess.run(cmd, env=env, capture_output=True, text=True)
lines = p.stderr.splitlines()
acc = collections.OrderedDict(); cnt = collections.Counter()
# keep only the last `calls` blocks: count TOTAL markers for cuda; for CPU sum and divide by (warm+calls)
lines = lines[lines.index('MARK') + 1:] if 'MARK' in lines else lines
for ln in lines:
    m = re.match(r"^(cuda )?((?:fwd|bwd)\s+\S.*?|[\w ]+?)\s+([\d.]+) ms", ln)
    if m:
        k = m.group(2).strip()
        acc[k] = acc.get(k, 0) + float(m.group(3)); cnt[k] += 1
ts = [float(l.split()[1]) for l in p.stdout.splitlines() if l.startswith("T ")]
import statistics
print(f"{os.path.basename(model)} {dev} {prec} n={n}: median call {statistics.median(ts) if ts else -1:.3f} ms (profiled)")
nc = calls
for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
    print(f"  {k:32s} {v / nc:9.3f} ms")
if p.returncode: print(p.stderr[-3000:])
