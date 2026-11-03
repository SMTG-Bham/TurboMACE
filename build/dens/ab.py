"""ab.py ROUNDS CALLS 'model:dev:prec:n,...' 'name=WT|ENV=V;ENV2=V2,...'  -- alternating A/B of whole-call medians.
variants: name=path-to-worktree[|K=V;K=V]"""
import sys, os, subprocess, statistics, collections, random
here = os.path.dirname(os.path.abspath(__file__))
rounds, calls = int(sys.argv[1]), sys.argv[2]
cfgs = [c.split(":") for c in sys.argv[3].split(",")]
variants = []
for v in sys.argv[4].split(","):
    name, rest = v.split("=", 1)
    wt, _, envs = rest.partition("|")
    env = dict(kv.split("=") for kv in envs.split(";") if kv)
    variants.append((name, wt, env))
res = collections.defaultdict(list)
for r in range(rounds):
    for m, d, p, n in cfgs:
        order = variants if r % 2 == 0 else variants[::-1]
        for name, wt, env in order:
            e = dict(os.environ, **env)
            mp = m if os.path.isabs(m) else f"{here}/{m}.tmace"
            out = subprocess.run(["bash", "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/wt_run.sh", wt, "python",
                                  f"{here}/run_calls.py", mp, d, p, n, calls, "5"], env=e, capture_output=True, text=True)
            aff = [l for l in out.stderr.splitlines() if l.startswith("AFF")]
            ts = [float(l.split()[1]) for l in out.stdout.splitlines() if l.startswith("T ")]
            if not ts:
                print("FAIL", m, d, p, name, out.stderr[-1500:], flush=True); continue
            res[(m, d, p, n, name)].append(statistics.median(ts))
            print(f"r{r} {os.path.basename(m)} {d} {p} n={n} {name}: {statistics.median(ts):.3f} ms (min {min(ts):.3f}) {aff[:1]}", flush=True)
print("== summary: median of per-round medians (all rounds)")
for m, d, p, n in cfgs:
    row = []
    for name, _, _ in variants:
        v = res[(m, d, p, n, name)]
        row.append(f"{name} {statistics.median(v):.3f} [{', '.join(f'{x:.2f}' for x in v)}]" if v else f"{name} -")
    print(f"{os.path.basename(m)} {d} {p} n={n}: " + " | ".join(row), flush=True)
