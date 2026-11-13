"""#121 on main: bare compute() at 40,000 atoms (SrTiO3 20^3, OMAT-0 medium fp32), forces and stress, 3 warm-up and
20 timed calls, as the plugin's comparison."""
import time, numpy as np
from ase.spacegroup import crystal
from turbomace import load
a = crystal(["Sr", "Ti", "O"], basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221, cellpar=[3.905] * 3 + [90] * 3)
at = a.repeat((20, 20, 20)); at.rattle(0.01, seed=1)
tm = load("/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace", device="cuda", precision="fp32")
for _ in range(3):
    tm.compute(at, forces=True, stress=True)
ts = []
for _ in range(20):
    t = time.perf_counter(); tm.compute(at, forces=True, stress=True); ts.append(time.perf_counter() - t)
m = float(np.median(ts))
print("BARE median ms %.2f  atom-steps/s %.3e" % (1e3 * m, len(at) / m))
