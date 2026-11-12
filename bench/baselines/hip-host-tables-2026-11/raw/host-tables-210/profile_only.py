import argparse,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,'/work/e05/e05/ogs353/turbomace-hip-20261111')
import cold_ab as helper
p=argparse.ArgumentParser(); p.add_argument('--cold',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--models',nargs='+',choices=helper.MODELS,default=list(helper.MODELS)); p.add_argument('--deadline-utc'); a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
def utc(): return datetime.now(timezone.utc).isoformat()
record={'started_utc':utc(),'node':os.uname().nodename,'helper_sha256':helper.sha(helper.__file__),'profile_script_sha256':helper.sha(__file__),'environment':{k:os.environ.get(k) for k in ('LD_PRELOAD','PYTHONPATH','LD_LIBRARY_PATH','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES')},'order':'old then new per model, precision and threads; fresh profile workers after timing','profiles':[]}
with (a.output/'rocm-before.json').open('w') as f: subprocess.run(['rocm-smi','--showuniqueid','--showmeminfo','vram','--showuse','--showpids','--json'],stdout=f,check=True)
for name in a.models:
 for precision in ('fp64','fp32'):
  for threads in (1,4,16):
   if a.deadline_utc and (datetime.fromisoformat(a.deadline_utc)-datetime.now(timezone.utc)).total_seconds() < 60:
    record.update(status='stopped_before_pair',completed_utc=utc()); helper.write(a.output/'profile-summary.json',record); print('STOPPED_BEFORE_PAIR',name,precision,threads,flush=True); sys.exit(0)
   for label in ('old','new'):
    stem=f'{name}-{precision}-t{threads}'; job=json.loads((a.cold/f'{stem}-r0-{label}.job.json').read_text()); dest=a.output/f'{stem}-{label}-profile.json'; job.update(profile=True,result=str(dest)); result=helper.launch('/work/e05/e05/ogs353/turbomace-hip-20261111/hip-env/bin/python','_worker',job,dest); assert result.get('profile_only') is True,result
    record['profiles'].append({'file':str(dest),'sha256':helper.sha(dest),'model':name,'precision':precision,'threads':threads,'label':label,'source_sha256':job['stage']['source']['sha256'],'runtime':result['runtime']}); helper.write(a.output/'progress.json',record)
record.update(completed_utc=utc(),status='complete'); helper.write(a.output/'profile-summary.json',record)
with (a.output/'rocm-after.json').open('w') as f: subprocess.run(['rocm-smi','--showuniqueid','--showmeminfo','vram','--showuse','--showpids','--json'],stdout=f,check=True)
