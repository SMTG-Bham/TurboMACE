import glob, json, os
import numpy as np
D = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b/build/fid"
ref = np.load(f"{D}/mt-fp64.npz")
out = {}
for f in sorted(glob.glob(f"{D}/*.npz")):
    k = os.path.basename(f)[:-4]
    r = np.load(f)
    n = len(ref["F"])
    e = dict(E=abs(float(r["E"]) - float(ref["E"])) / n, F=float(np.abs(r["F"] - ref["F"]).max()),
             S=float(np.abs(r["S"] - ref["S"]).max()))
    e["ok"] = e["F"] < 5e-3 and e["E"] < 1e-3
    out[k] = e
    print(k, e)
json.dump(out, open("/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b/bench/baselines/plan-2026-11/C1-fidelity.json", "w"), indent=1)
