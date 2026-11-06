import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__)); wt = os.path.abspath(f"{here}/../..")
cfgs = [(m, d, p, n) for m in ["mpa0", "dens", "res"] for d, n in [("cuda", "6"), ("cpu", "5")] for p in ["fp64", "fp32"]]
for m, d, p, n in cfgs:
    out = subprocess.run([sys.executable, f"{here}/prof.py", wt, f"{here}/{m}.tmace", d, p, n, "10"], capture_output=True, text=True)
    print(out.stdout, out.stderr[-2000:], flush=True)
