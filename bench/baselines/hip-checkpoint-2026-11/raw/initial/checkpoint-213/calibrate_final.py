import argparse,importlib.util,json,os,sys,time
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--precision',required=True); p.add_argument('--radial',required=True); p.add_argument('--atoms',type=int,default=16384); p.add_argument('--reserve-mib',type=int,default=512); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
import torch,numpy as np
from turbomace import load,_hip
from turbomace._testing import bulk_structures
from turbomace.neighbors import build_graph
R=Path('/work/e05/e05/ogs353/turbomace-hip-20261111'); hp=R/'checkout/build/checkpoint/journal-r2/qualify_checkpoint.py'; sp=importlib.util.spec_from_file_location('journal_helper',hp); h=importlib.util.module_from_spec(sp); sp.loader.exec_module(h); helpers=h.load_helpers(R/'checkout/scripts/hip'); q=helpers.qualification; hip,index=q.preflight('hip:0'); runtime=helpers.HipRuntime(index); trace=Path(os.environ['TM_HIP_ALLOC_TRACE']); report={'status':'running','purpose':'safe off-only OOM then same-engine roomy checkpoint recovery calibration; no timing claim','modes':[]}; mode={'precision':a.precision,'radial':a.radial,'status':'running'}; report['modes'].append(mode); journal=h.Journal(a.output/'calibration.json',report,hip,index,helpers); pressure=None
assert len({str(Path(x.split()[-1]).resolve()) for x in Path('/proc/self/maps').read_text().splitlines() if 'libamdhip64' in x})==1

def mark(name):
 journal.record(mode,name,pressure)
 with trace.open('a') as f: f.write(json.dumps({'event':'phase','name':name,'free_bytes':hip.mem_get_info(index)[0],'monotonic_ns':time.monotonic_ns()})+'\n')

def analyze(begin,end,arena):
 events=[json.loads(x) for x in trace.read_text().splitlines() if x]; ids={x['name']:i for i,x in enumerate(events) if x['event']=='phase'}; start=ids[begin]; stop=ids[end]; base=events[start]['free_bytes']; rows=events[start+1:stop]; matches=[i for i,x in enumerate(rows) if x['event']=='malloc' and x['rc']==0 and x['requested_bytes']==arena]; assert matches,'arena allocation not observed'; j=matches[0]; allfree=[base,events[stop]['free_bytes']]; prefix=[base,rows[j]['free_before']]
 for i,x in enumerate(rows):
  if x['event'] in ('malloc','free'):
   assert x['info_before_rc']==x['info_after_rc']==0; allfree += [x['free_before'],x['free_after']]
   if i<j: prefix += [x['free_before'],x['free_after']]
 peak=max(0,base-min(allfree)); pre=max(0,base-min(prefix)); return {'arena_bytes':arena,'pre_arena_peak_bytes':pre,'full_peak_bytes':peak,'conservative_prefix_bytes':max(pre,peak-arena,0),'initial_free_bytes':base}
try:
 torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
 atoms=bulk_structures(a.atoms,1,[1,6,8],seed=71); actual_atoms=sum(len(x) for x in atoms); reference=json.loads((R/f'checkpoint-213/roomy-traces-r3/{a.precision}-{a.radial}/result/roomy.json').read_text()); original_peak=max(x['native_owned']['peak_bytes'] for x in reference['passes']); estimated=int(original_peak*actual_atoms/reference['atoms']*1.4)+2*(1<<30); available,total=runtime.memory(); mode['capacity_preflight']={'actual_atoms':actual_atoms,'reference_atoms':reference['atoms'],'reference_native_owned_peak':original_peak,'conservative_estimate_bytes':estimated,'available_bytes':available,'total_bytes':total}; assert estimated+a.reserve_mib*helpers.MIB<available,'conservative roomy-capacity estimate does not fit'; mark('capacity-preflight-passed')
 model=load(str(R/'checkpoint-213/pressure/checkpoint.tmace'),device='hip:0',precision=a.precision,radial=a.radial,spline_tol=1e-10); graph,_,_=build_graph(atoms,model.r_max,model.species_of); graph.version=71; mode['atoms']=len(graph.positions)
 model.engine.checkpointing=False; model.engine.auto_checkpoint=0; mark('off/initial-roomy'); baseline={k:v.copy() for k,v in model.compute_graph(graph,node_energy=True).items()}; model.engine.release_workspace(); mark('off/cached-before'); out=model.compute_graph(graph,node_energy=True); A=model.engine.memory_report()['node_arena_used']; mark('off/cached-after'); mode['off_trace']=analyze('off/cached-before','off/cached-after',A); model.engine.release_workspace()
 P=mode['off_trace']['conservative_prefix_bytes']; reserve=a.reserve_mib*helpers.MIB; target=P+reserve+32*helpers.MIB; tolerance=max(4*helpers.MIB,target//20); mode['safe_off_window']={'prefix_bytes':P,'reserve_bytes':reserve,'target_bytes':target,'tolerance_bytes':tolerance,'arena_bytes':A}; assert target+tolerance<A,'no safe off-only interval; no external allocation attempted'
 pressure=helpers.Pressure(runtime,minimum_free=reserve,maximum_fraction=.9999); mode['pressure_events']=pressure.events
 try:
  mark('off-only/hold-free'); pressure.hold_free(target); free,_=runtime.memory(); assert P+reserve<=free<A,'actual off-only interval unsafe'; mark('off-only/compute')
  try: model.compute_graph(graph,node_energy=True)
  except hip.OutOfMemoryError as error: mode['typed_off_oom']={'type':type(error).__name__,'message':str(error)}
  else: raise AssertionError('off-only compute did not produce typed native OOM')
 finally:
  pressure.close(); mode['external_owned_after_cleanup']=pressure.owned; pressure=None
 model.engine.release_workspace(); model.engine.checkpointing=True; model.engine.auto_checkpoint=0; mark('checkpoint/same-aborted-engine-before'); actual=model.compute_graph(graph,node_energy=True)
 for k in baseline: np.testing.assert_array_equal(baseline[k],actual[k])
 A=model.engine.memory_report()['node_arena_used']; mark('checkpoint/same-aborted-engine-after'); mode['checkpoint_recovery_trace']=analyze('checkpoint/same-aborted-engine-before','checkpoint/same-aborted-engine-after',A); mode['checkpoint_memory']=model.engine.memory_report(); mode['status']='passed'; report['status']='passed'; mark('complete')
finally:
 if pressure is not None: pressure.close()
 runtime.restore(); q.write_report(a.output/'calibration.json',report)
print('POST_OOM_CALIBRATION',report['status'],mode.get('off_trace'),mode.get('checkpoint_recovery_trace'),flush=True)
