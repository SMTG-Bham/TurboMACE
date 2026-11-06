import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import perov
from turbomace import load
for m in sys.argv[1:]:
    p = m if m.endswith(".tmace") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", m + ".tmace")
    for prec in ("fp64", "fp32"):
        tm = load(p, device="cuda", precision=prec)
        zs = tm.atomic_numbers
        at = perov(2, None if {8,22,38} <= set(zs) else [zs[-1], zs[len(zs)//2], zs[0]])
        t0 = time.time(); tm.compute(at); t1 = time.time()
        print(m, prec, f"first call {t1-t0:.1f} s", tm.notices, flush=True)
