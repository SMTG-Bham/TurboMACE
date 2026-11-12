import json,os,sys
from pathlib import Path
sys.path.insert(0,'/work/e05/e05/ogs353/turbomace-hip-20261111')
import cold_ab
import torch,turbomace,turbomace._hip
result=cold_ab.audit_runtime(Path(turbomace.__file__).resolve().parent.parent,1)
result['environment']={k:os.environ.get(k) for k in ('LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES')}
Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
print('WARM_RUNTIME_AUDIT_PASS',result['openmp'],flush=True)
