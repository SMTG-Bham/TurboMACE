import sys, numpy as np
sys.path.insert(0,'/rds/projects/s/scanlodo-sse-workflows/TurboMACE/cpu-vs-sx/bench/plan')
import cpu_case as cc, turbomace, os
from turbomace.ase import TurboMACECalculator
at=cc.structure('srtio3',135)
out={}
for pr in ('fp64','fp32'):
    m=turbomace.load('/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace',device='cpu',precision=pr)
    at.calc=TurboMACECalculator(m)
    out[pr]=(at.get_potential_energy(),at.get_forces().copy(),at.get_stress().copy())
np.save(sys.argv[1],np.array(out,dtype=object),allow_pickle=True)
