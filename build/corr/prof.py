"""Per-op profile: python prof.py WT CALLS MODEL:DEV:PREC:CELLS [...] (env passed through; EXTRA env as K=V args)"""
import os, re, subprocess, sys, json, collections
H = os.path.dirname(os.path.abspath(__file__))
WT, calls = sys.argv[1], sys.argv[2]
env = dict(os.environ, TM_PROFILE="1")
cases = []
for a in sys.argv[3:]:
    if "=" in a:
        k, v = a.split("=", 1); env[k] = v
    else:
        cases.append(a)
for c in cases:
    model, dev, prec, cells = c.split(":")
    cmd = ["bash", "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/wt_run.sh", WT, "python",
           os.path.join(H, "bench.py"), model, dev, prec, cells, calls]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    err = p.stderr.split("@@START", 1)[-1]
    res = json.loads([l for l in p.stdout.splitlines() if l.startswith("{")][-1]) if p.returncode == 0 else None
    agg = collections.OrderedDict()
    n = int(calls)
    for line in err.splitlines():
        m = re.match(r"(?:cuda )?((?:fwd|bwd|tile fwd|tile bwd) .*?|[a-z_ ]+?)\s+([0-9.]+) ms", line.strip())
        if not m or "TOTAL" in line:
            if "TOTAL" in line:
                agg["TOTAL"] = agg.get("TOTAL", 0) + float(line.split()[2]) / n
            continue
        key = re.sub(r"\s+", " ", m.group(1)).strip()
        key = re.sub(r"#\d+", "", key)
        agg[key] = agg.get(key, 0) + float(m.group(2)) / n
    tot = sum(v for k, v in agg.items() if k != "TOTAL")
    print(f"=== {c} WT={os.path.basename(WT)} rc={p.returncode} N={res and res['N']} E={res and res['E']} "
          f"median={res and sorted(res['ms'])[len(res['ms'])//2]:.2f} ms  opsum={tot:.2f}")
    if p.returncode:
        print(p.stderr[-2000:])
    for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:16]:
        print(f"   {k:30s} {v:8.3f} ms {100*v/max(tot,1e-9):5.1f}%")
    sys.stdout.flush()
