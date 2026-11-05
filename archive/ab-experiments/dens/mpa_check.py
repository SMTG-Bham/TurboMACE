import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../bench"))
from memory_breakdown import perovskite
from mace.calculators import mace_mp
from turbomace import load
a = perovskite(3)
calc = mace_mp(model='medium-mpa-0', device='cpu', default_dtype='float64')
a.calc = calc
e0, f0, s0 = a.get_potential_energy(), a.get_forces(), a.get_stress(voigt=False) * a.get_volume()
here = os.path.dirname(os.path.abspath(__file__))
for dev, prec in [("cpu", "fp64"), ("cpu", "fp32"), ("cuda", "fp64"), ("cuda", "fp32")]:
    tm = load(f"{here}/mpa0.tmace", device=dev, precision=prec)
    r = tm.compute(a)
    e = float(np.sum(r["energy"])); f = np.asarray(r["forces"])
    print(f"{dev} {prec}: dE/atom {abs(e - e0) / len(a):.2e} eV, max dF {np.abs(f - f0).max():.2e} eV/A")
