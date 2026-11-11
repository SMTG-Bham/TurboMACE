"""prof_ab.py ROUNDS 'model:dev:prec:n,...' 'name=WT|K=V,...' OPS(comma) -- per-op TM_PROFILE ms/call, alternating"""
import sys, os, subprocess, re, collections, statistics
here = os.path.dirname(os.path.abspath(__file__))
rounds = int(sys.argv[1]); cfgs = [c.split(":") for c in sys.argv[2].split(",")]
variants = []
for v in sys.argv[3].split(","):
    name, rest = v.split("=", 1); wt, _, envs = rest.partition("|")
    variants.append((name, wt, dict(kv.split("=") for kv in envs.split(";") if kv)))
ops = sys.argv[4].split(",")
res = collections.defaultdict(list)
for r in range(rounds):
    for m, d, p, n in cfgs:
        for name, wt, env in (variants if r % 2 == 0 else variants[::-1]):
            out = subprocess.run([sys.executable, f"{here}/prof.py", wt, f"{here}/{m}.tmace", d, p, n, "15"],
                                 env=dict(os.environ, **env), capture_output=True, text=True).stdout
            for ln in out.splitlines():
                mm = re.match(r"\s+(.+?)\s+([\d.]+) ms$", ln)
                if mm and any(o == mm.group(1) for o in ops):
                    res[(m, d, p, mm.group(1), name)].append(float(mm.group(2)))
for m, d, p, n in cfgs:
    for o in ops:
        print(f"{m} {d} {p} {o}: " + " | ".join(f"{name} {statistics.median(res[(m, d, p, o, name)]):.4f}" for name, _, _ in variants if res[(m, d, p, o, name)]))
