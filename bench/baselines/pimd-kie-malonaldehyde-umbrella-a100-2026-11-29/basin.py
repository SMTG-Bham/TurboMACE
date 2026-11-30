"""#536: sensitivity of the 4 ps umbrella KIE to the basin's outer edge and bin count (no bootstrap)."""
import sys
import numpy as np
from turbomace import units
from turbomace.pimd.umbrella_isotopes import _profiles, harmonic_bias
with np.load(sys.argv[1], allow_pickle=False) as s:
    frames, times, centres, kappa, T = s["frames"], s["times"], s["centres"], s["kappa"], float(s["temperature"])
kt = units.kB * T
keep = (times >= 500.)
bias = harmonic_bias(centres, kappa)
for xr in (-1.2, -1.1, -1.0, -0.9):
    out = []
    for nb in (12, 24, 48):
        width = -xr / (nb + .5)
        edges = width * (np.arange(-nb, 2) - .5)
        fit = _profiles(frames[:, keep], bias, kt, edges, 0., True)
        out.append("nan" if fit is None else f"{fit[1]:.2f}")
    print(f"x_reactant {xr:5.2f}: basin bins 12/24/48 -> {', '.join(out)}")
