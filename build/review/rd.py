"""review driver: rd.py <rounds> <dev> <prec> <ncell> <reps> <variant names...>"""
import os, sys, json, subprocess, statistics
R="/rds/projects/s/scanlodo-sse-workflows/TurboMACE"; A=R+"/opt-att/build/att"
WT={"base":R+"/opt-base","new":R+"/opt-att"}
V={ # name: (wt, model, env)
 "base_old": ("base", A+"/att128.tmace", {}),
 "base_p":   ("base", A+"/att128p.tmace", {}),
 "new_old":  ("new", A+"/att128.tmace", {}),
 "new_p":    ("new", A+"/att128p.tmace", {}),
 "new_p_mlp0": ("new", A+"/att128p.tmace", {"TM_ATT_MLP":"0"}),
 "new_p_ovw0": ("new", A+"/att128p.tmace", {"TM_ATT_OVW":"0"}),
 "new_m": ("new", A+"/att128_mixedp.tmace", {}),
 "new_m_ovw0": ("new", A+"/att128_mixedp.tmace", {"TM_ATT_OVW":"0"}),
 "omat_base": ("base", R+"/omat.tmace", {}),
 "omat_new":  ("new", R+"/omat.tmace", {}),
}
rounds, dev, prec, ncell, reps = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
names = sys.argv[6:]
AFF = os.sched_getaffinity(0)
res = {}
for r in range(rounds):
    order = names if r % 2 == 0 else names[::-1]
    for n in order:
        wt, model, env = V[n]
        e = dict(os.environ); e.update(env)
        cmd = ["bash", R+"/tiling/build/wt_run.sh", WT[wt], sys.executable, R+"/opt-att/build/review/rw.py", model, dev, prec, ncell, reps]
        p = subprocess.run(cmd, env=e, capture_output=True, text=True, preexec_fn=lambda: os.sched_setaffinity(0, AFF))
        out = None
        for l in p.stdout.splitlines():
            if l.startswith("@@R "): out = json.loads(l[4:])
        if out is None: print("FAIL", n, p.stderr[-2000:], flush=True); continue
        res.setdefault(n, []).append(out)
        print(f"r{r} {n:12s} {out['ms']:8.2f} ms min {out['mn']:8.2f} E={out['E']:.10f} fh={out['fh']} {out['path'][-30:]}", flush=True)
print("SUMMARY", dev, prec, ncell)
for n, o in res.items():
    ms = [x["ms"] for x in o]
    print(f"{n:12s} median-of-medians {statistics.median(ms):8.2f}  runs {' '.join(f'{x:.2f}' for x in ms)}", flush=True)
