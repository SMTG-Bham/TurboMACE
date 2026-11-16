"""#118: ASE Langevin MD through TurboMACECalculator with the tree's default skin (SKIN=default) or a given one.
usage: asemd.py PREC CASE STEPS"""
import json, os, sys, time
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
from ase import units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
import turbomace
from turbomace.ase import TurboMACECalculator
prec, case, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
tm = turbomace.load("<project>/omat.tmace", device="cuda", precision=prec)
if case.startswith("sto"):
    from ase.spacegroup import crystal
    rep = {"40": 2, "135": 3, "320": 4, "1080": 6}[case[3:]]
    at = crystal(["Sr", "Ti", "O", "O", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 spacegroup=221, cellpar=[3.905] * 3 + [90] * 3).repeat((rep,) * 3)
else:
    from ase.build import bulk
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat({"64": 2, "216": 3, "512": 4}[case[2:]])
at.rattle(0.02, seed=1)
SKIN, TEMP = os.environ.get("SKIN", "default"), float(os.environ.get("TEMP", "600"))
calc = TurboMACECalculator(tm, **({} if SKIN == "default" else {"skin": SKIN if SKIN == "auto" else float(SKIN)}))
at.calc = calc
MaxwellBoltzmannDistribution(at, temperature_K=TEMP, rng=np.random.RandomState(1))
dyn = Langevin(at, 2.0 * units.fs, temperature_K=TEMP, friction=0.01 / units.fs, rng=np.random.RandomState(2))
dyn.run(100)
for rep in range(2):
    b0 = calc.neighbors.n_builds
    torch.cuda.synchronize(); t0 = time.perf_counter()
    dyn.run(steps)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    print("RESULT " + json.dumps(dict(kind="asemd", prec=prec, case=case, atoms=len(at), steps=steps, ms_per_step=round(1e3 * wall / steps, 4),
          rebuilds=calc.neighbors.n_builds - b0, skin=SKIN, skin_used=float(calc.neighbors.skin), temp=TEMP,
          energy=repr(float(at.get_potential_energy())))), flush=True)
os._exit(0)
