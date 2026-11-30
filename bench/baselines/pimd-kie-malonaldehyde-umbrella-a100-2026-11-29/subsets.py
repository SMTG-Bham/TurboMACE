"""#536: the umbrella KIE from subsets of 2 replicas per centre (as the earlier ~3 estimate used) of the 8-replica run,
with the example's basin (x_reactant = lowest centre, 24 bins) and no bootstrap."""
import sys
import numpy as np
from turbomace import units
from turbomace.pimd.umbrella_isotopes import _profiles, harmonic_bias
path = sys.argv[1]
with np.load(path, allow_pickle=False) as s:
    frames_all, times, centres, kappa, T = s["frames"], s["times"], s["centres"], s["kappa"], float(s["temperature"])
kt = units.kB * T
xr, nb = centres.min(), 24
width = -xr / (nb + .5)
edges = width * (np.arange(-nb, 2) - .5)
reps = int(round(len(centres) / len(np.unique(centres))))
print(f"{len(centres)} walkers, {reps} replicas per centre, frames {frames_all.shape}")
for until in (1200., 1600., 4000.):
    keep = (times >= 500.) & (times <= until)
    row = []
    for sub in [list(range(reps))] + [[2 * k, 2 * k + 1] for k in range(reps // 2)]:
        idx = np.array([n * reps + r for n in range(len(centres) // reps) for r in sub])
        fit = _profiles(frames_all[idx][:, keep], harmonic_bias(centres[idx], kappa[idx]), kt, edges, 0., True)
        row.append("nan" if fit is None else f"{fit[1]:.2f}")
    print(f"until {until:6.0f} fs: all {reps} replicas {row[0]}; 2-replica subsets {', '.join(row[1:])}")
