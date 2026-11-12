import argparse,json,os,time
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--atoms',type=int,default=16384); p.add_argument('--precision',required=True,choices=['fp64','fp32']); p.add_argument('--radial',required=True,choices=['exact','spline']); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
import torch
from turbomace import load,_hip
from turbomace._testing import bulk_structures
from turbomace.neighbors import build_graph
R=Path('/work/e05/e05/ogs353/turbomace-hip-20261111'); trace=Path(os.environ['TM_HIP_ALLOC_TRACE']); torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
def mark(name,**extra):
 row={'event':'phase','name':name,'monotonic_ns':time.monotonic_ns(),'free_bytes':_hip.mem_get_info(0)[0],**extra}
 with trace.open('a') as f: f.write(json.dumps(row)+'\n')
import gc,numpy as np
atoms=bulk_structures(a.atoms,1,[1,6,8],seed=71); result={'precision':a.precision,'radial':a.radial,'diagnostic_only':True,'timing_claim':False,'passes':[]}; baseline=None
for label,checkpoint in [('off',False),('on',True)]:
 mark(label+'/before-load'); model=load(str(R/'checkpoint-213/pressure/checkpoint.tmace'),device='hip:0',precision=a.precision,radial=a.radial,spline_tol=1e-10); graph,_,_=build_graph(atoms,model.r_max,model.species_of); graph.version=71; result['atoms']=len(graph.positions)
 for phase in ('fresh','cached'):
  model.engine.release_workspace(); model.engine.checkpointing=checkpoint; model.engine.auto_checkpoint=0; _hip.reset_peak_memory_stats(0); mark(label+'/'+phase+'/before-compute'); out=model.compute_graph(graph,node_energy=True); assert all(np.isfinite(v).all() for v in out.values())
  if baseline is None: baseline={k:v.copy() for k,v in out.items()}
  else:
   for k in baseline: np.testing.assert_array_equal(baseline[k],out[k])
  mem=model.engine.memory_report(); mark(label+'/'+phase+'/after-compute',arena_bytes=mem['node_arena_used']); result['passes'].append({'label':label,'phase':phase,'arena_bytes':mem['node_arena_used'],'memory':mem,'native_owned':_hip.memory_stats(0),'free_bytes':_hip.mem_get_info(0)[0],'output_shapes':{k:list(v.shape) for k,v in out.items()}}); model.engine.release_workspace(); mark(label+'/'+phase+'/after-release')
 del out,model,graph; gc.collect(); mark(label+'/after-destroy')
import sys; sys.path.insert(0,str(R)); import cold_ab; result['runtime']=cold_ab.audit_runtime((R/'candidate-checkpoint-213/python').resolve(),1); result['hip_runtime_mappings']=sorted({str(Path(x.split()[-1]).resolve()) for x in Path('/proc/self/maps').read_text().splitlines() if 'libamdhip64' in x}); assert len(result['hip_runtime_mappings'])==1,result['hip_runtime_mappings']; result['script_sha256']=cold_ab.sha(__file__); result['program_sha256']=cold_ab.sha(R/'checkpoint-213/pressure/checkpoint.tmace')
(a.output/'roomy.json').write_text(json.dumps(result,indent=2)+'\n'); print('ROOMY_TRACE_COMPLETE',a.precision,a.radial,len(result['passes']),flush=True)
