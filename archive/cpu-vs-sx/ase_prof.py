import cProfile, pstats, sys, numpy as np, time
sys.argv=['x']
sys.path.insert(0,'/rds/projects/s/scanlodo-sse-workflows/TurboMACE/cpu-vs-sx/bench/plan')
import cpu_case as cc, turbomace
at=cc.structure('srtio3',1000)
m=turbomace.load('/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace',device='cpu',precision='fp64')
from turbomace.ase import TurboMACECalculator
calc=TurboMACECalculator(m); at.calc=calc
rng=np.random.default_rng(0)
def call():
    at.positions+=0.002*rng.normal(size=at.positions.shape); at.get_potential_energy(); at.get_forces(); at.get_stress()
for _ in range(3): call()
t=time.perf_counter()
for _ in range(10): call()
print('ase ms',(time.perf_counter()-t)*100)
pr=cProfile.Profile(); pr.enable()
for _ in range(10): call()
pr.disable(); pstats.Stats(pr).sort_stats('tottime').print_stats(12)
