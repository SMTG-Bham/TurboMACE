import argparse,hashlib,json,os,sys
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--precision',required=True); p.add_argument('--radial',required=True); p.add_argument('--checkpoint',type=int,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); assert os.environ.get('TM_PROFILE')=='1'; assert 'hip_alloc_trace' not in os.environ.get('LD_PRELOAD','')
import torch,numpy as np
from turbomace import load,_hip
from turbomace._testing import bulk_structures
from turbomace.neighbors import build_graph
R=Path('/work/e05/e05/ogs353/turbomace-hip-20261111'); O=R/'checkpoint-213'; sys.path.insert(0,str(R)); import cold_ab
case=f'{a.precision}-{a.radial}'; report=json.loads((O/'final-pressure'/case/'checkpoint.json').read_text()); assert report['status']=='passed'; n=report['geometry']['n_atoms']; program=O/'final-pressure'/case/'checkpoint.tmace'; assert cold_ab.sha(program)==report['program_sha256']; torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
model=load(str(program),device='hip:0',precision=a.precision,radial=a.radial,spline_tol=1e-10); model.engine.checkpointing=bool(a.checkpoint); model.engine.auto_checkpoint=0; atoms=bulk_structures(n,1,[1,6,8],seed=71); graph,_,_=build_graph(atoms,model.r_max,model.species_of); assert len(graph.positions)==n; graph.version=71; baseline=None
for i in range(33):
 print('PROFILE_ITERATION','warmup' if i<3 else 'measured',i,flush=True); out=model.compute_graph(graph,node_energy=True)
 if baseline is None: baseline={k:v.copy() for k,v in out.items()}
 else:
  for k in baseline: np.testing.assert_array_equal(baseline[k],out[k])
assert bool(model.engine.checkpoint_active)==bool(a.checkpoint); result={'precision':a.precision,'radial':a.radial,'checkpoint':bool(a.checkpoint),'atoms':n,'warmup':3,'measured_calls':30,'repeat_bitwise_equal':True,'output_sha256':cold_ab.arrays_hash(out),'program_sha256':cold_ab.sha(program),'source_sha256':cold_ab.source_record(R/'candidate-checkpoint-213')['sha256'],'script_sha256':cold_ab.sha(__file__),'runtime':cold_ab.audit_runtime((R/'candidate-checkpoint-213/python').resolve(),1),'memory':model.engine.memory_report(),'native_owned':_hip.memory_stats(0),'environment':{k:os.environ.get(k) for k in ('LD_PRELOAD','ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','TM_PROFILE')}}; a.output.write_text(json.dumps(result,indent=2)+'\n'); print('CHECKPOINT_PROFILE_PASS',case,bool(a.checkpoint),flush=True)
