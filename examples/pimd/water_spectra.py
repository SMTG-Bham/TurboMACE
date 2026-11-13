"""TRPMD against classical power spectra of liquid water: the quantum red shift of the O-H stretch (#141).

The velocity autocorrelation of the H centroids gives the power spectrum (``turbomace.pimd.spectrum``); TRPMD at
P = 32 and classical MD (one bead) run on the same equilibrated box. Rossi, Liu, Paesani, Bowman and Ceriotti
(J. Chem. Phys. 141, 181101 (2014)) find, for q-TIP4P/F water at 300 K, classical MD blue-shifted by about 50 cm^-1
relative to TRPMD and the other quantum methods, and the TRPMD band broadened by the thermostat on the internal
modes; q-TIP4P/F was fitted with nuclear quantum effects included, and a more anharmonic O-H potential gives a
larger shift. Errors are the spread over independent trajectories.

    python examples/pimd/water_spectra.py                       # about 10 min on an A100 (fp64)
    python examples/pimd/water_spectra.py --synthetic --steps 400 --trajectories 2 --molecules 8
"""

import time

import numpy as np

from _common import load_model, parser, water_box
from turbomace.pimd import rpmd, spectrum
from turbomace.pimd.rpmd import autocorrelation

p = parser(__doc__.splitlines()[0], steps=8000)
p.add_argument("--beads", type=int, default=32)
p.add_argument("--trajectories", type=int, default=8)
p.add_argument("--molecules", type=int, default=32, help="water molecules in the box (1 g/cm^3)")
args = p.parse_args()
model = load_model(args)
T, dt, every = 298.15, 0.25, 4  # K, fs, steps per frame (1 fs)
lag = min(1000, args.steps // every // 2)  # frames: 1 ps of correlation, about 33 cm^-1 resolution
box = water_box(model, args.molecules, T)
h = np.flatnonzero(box.numbers == 1)
band = (2800.0, 4200.0)  # cm^-1, the O-H stretch


def stretch(nu, s):
    """Band maximum and intensity-weighted mean (cm^-1) of the stretch."""
    m = (nu >= band[0]) & (nu <= band[1])
    return float(nu[m][np.argmax(s[m])]), float((nu[m] * s[m]).sum() / s[m].sum())


peaks = {}
for name, beads, method in (("classical", 1, "rpmd"), ("TRPMD", args.beads, "trpmd")):
    t0 = time.time()
    c = rpmd(box, model, beads=beads, temperature=T, trajectories=args.trajectories, steps=args.steps, timestep=dt,
             method=method, sample_interval=every, max_lag=lag, equilibration=4000, select=h, init="classical",
             seed=5)
    nu, s = spectrum(c.times, c.velocity, temperature=T)
    per_traj = []
    for r in c.runs:  # each trajectory's own spectrum, for the spread
        v = r.centroid_momenta[:, h] / box.get_masses()[h][None, :, None]
        per_traj.append(stretch(*spectrum(c.times, autocorrelation(v, lag), temperature=T)))
    per_traj = np.array(per_traj)
    err = per_traj.std(0, ddof=1) / np.sqrt(len(per_traj)) if len(per_traj) > 1 else np.full(2, np.nan)
    peaks[name] = (np.array(stretch(nu, s)), err)
    print(f"{name}: O-H stretch maximum {peaks[name][0][0]:.0f} +- {err[0]:.0f} cm^-1, band mean "
          f"{peaks[name][0][1]:.0f} +- {err[1]:.0f} cm^-1 ({time.time() - t0:.0f} s)")

shift = peaks["classical"][0] - peaks["TRPMD"][0]
err = np.hypot(peaks["classical"][1], peaks["TRPMD"][1])
print(f"classical - TRPMD: maximum {shift[0]:.0f} +- {err[0]:.0f} cm^-1, band mean {shift[1]:.0f} +- {err[1]:.0f} "
      f"cm^-1 (q-TIP4P/F, Rossi et al. 2014: about 50 cm^-1)")
