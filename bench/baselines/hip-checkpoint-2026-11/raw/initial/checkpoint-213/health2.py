import json,os
from pathlib import Path
import torch
print('TORCH_FIRST_COUNT',torch.cuda.device_count(),'AVAILABLE',torch.cuda.is_available(),flush=True)
x=torch.ones(1024,device='cuda'); print('TORCH_SUM',x.sum().item(),flush=True); del x; torch.cuda.empty_cache()
import numpy as np
from ase import Atoms
from turbomace import load,_hip
R=Path('/work/e05/e05/ogs353/turbomace-hip-20261111'); A=R/'host-tables-210/assets-r3'; atoms=[Atoms(**a) for a in json.loads((A/'residual-atoms.json').read_text())]; model=load(str(A/'residual.tmace'),device='hip:0',precision='fp64',radial='exact'); out=model.compute(atoms)
assert all(np.isfinite(v).all() for v in out.values()); print('NATIVE_COMPUTE_OK',{k:list(v.shape) for k,v in out.items()},'FREE',_hip.mem_get_info(0),flush=True)
