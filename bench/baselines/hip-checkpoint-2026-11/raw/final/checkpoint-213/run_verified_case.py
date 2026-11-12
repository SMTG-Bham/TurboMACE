import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--precision',required=True); p.add_argument('--radial',required=True); a=p.parse_args(); R=Path('/work/e05/e05/ogs353/turbomace-hip-20261111'); O=R/'checkpoint-213'; case=f'{a.precision}-{a.radial}'; calibration=O/'final-calibration'/case/'result/calibration.json'; d=json.loads(calibration.read_text()); m=d['modes'][0]; assert d['status']==m['status']=='passed'; assert m['external_owned_after_cleanup']==0
M=1<<20
pad=lambda n:((int(n)+M-1)//M)*M+4*M
off=pad(m['off_trace']['conservative_prefix_bytes']); cp=pad(max(m['checkpoint_recovery_trace']['conservative_prefix_bytes'],m['off_trace']['conservative_prefix_bytes'])); peak=pad(m['checkpoint_recovery_trace']['full_peak_bytes']); reserve=512*M; slack=32*M; A=m['off_trace']['arena_bytes']; B=m['checkpoint_recovery_trace']['arena_bytes']; target=max(off,peak)+reserve+slack; forced=cp+reserve+slack
bounds={'off_prefix':off,'checkpoint_prefix':cp,'checkpoint_recovery_peak':peak,'reserve':reserve,'off_target':target,'off_arena':A,'checkpoint_target':forced,'checkpoint_arena':B,'actual_atoms':m['atoms'],'calibration_sha256':hashlib.sha256(calibration.read_bytes()).hexdigest(),'rounding':'ceilMiB plus4MiB conservative trace padding'}; (O/f'verified-bounds-{case}.json').write_text(json.dumps(bounds,indent=2)+'\n'); print('VERIFIED_FINAL_BOUNDS',case,bounds,flush=True)
assert target+max(4*M,target//20)<A,'off/automatic interval infeasible; no helper pressure started'
assert forced+max(4*M,forced//20)<B,'forced checkpoint interval infeasible; no helper pressure started'
hp=R/'checkout/build/checkpoint/journal-r2/qualify_checkpoint.py'; assert hashlib.sha256(hp.read_bytes()).hexdigest()=='aef777dd5a4534d5f1c777c6585987f6db3caa8e97f7d2efb6e6c3f31d6809b2'; spec=importlib.util.spec_from_file_location('verified_checkpoint_helper',hp); h=importlib.util.module_from_spec(spec); spec.loader.exec_module(h); original=h.qualify_mode; expected=hashlib.sha256((O/'pressure/checkpoint.tmace').read_bytes()).hexdigest()
def guarded(args,program,atoms,*rest,**kw):
 assert hashlib.sha256((args.output/'checkpoint.tmace').read_bytes()).hexdigest()==expected,'program changed from traced fixture'
 assert sum(len(x) for x in atoms)==m['atoms'],'geometry atom count differs from traced case'
 return original(args,program,atoms,*rest,**kw)
h.qualify_mode=guarded
out=O/'final-pressure'/case
sys.argv=[str(hp),'--device','hip:0','--precision',a.precision,'--radial',a.radial,'--atoms',str(m['atoms']),'--channels','64','--minimum-free-mib','512','--verified-prefix-bytes',str(cp),'--verified-off-prefix-bytes',str(off),'--verified-recovery-peak-bytes',str(peak),'--output',str(out)]
raise SystemExit(h.main())
