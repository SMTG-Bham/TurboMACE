import json,os,shutil,subprocess,sys
from pathlib import Path
R=Path(os.environ['R']); C=R/'checkout'; D=R/'candidate-checkpoint-213'; O=R/'checkpoint-213'; sys.path.insert(0,str(R)); import cold_ab
record=cold_ab.source_record(C); assert record['sha256']=='7b634c504c533d30a8a9c2d486c4899ad0f55136e1d22fcd0b86359942655f1c'; assert not D.exists()
subprocess.run(['git','worktree','add','--detach',str(D),'2cf975bc18d08abb5593fbf14f6d00afba090704'],cwd=C,check=True)
v3=json.loads((R/'baseline-feature-v3/build/snapshot-manifest.json').read_text()); delta=json.loads((C/'build/checkpoint/hardware-delta-manifest.json').read_text()); table=json.loads((C/'build/host-tables/integrated-production-manifest.json').read_text()); files=set(record['files'])|set(v3['source_manifest']['files'])|{r['path'] for r in delta['files']}|{r['path'] for r in table}
for n in files:
 p=D/n; p.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(C/n,p)
ext={}
for p in (R/'hip-env/lib/python3.11/site-packages/turbomace').glob('*.so'):
 h=cold_ab.sha(p); shutil.copy2(p,D/'python/turbomace'/p.name); ext[p.name]=h; (D/'build/provenance').mkdir(parents=True,exist_ok=True); shutil.copy2(C/'build/provenance'/f'{h}.json',D/'build/provenance'/f'{h}.json')
build=C/'build/hip-archer2-gnu'; rec=D/'build/recorded-cmake'; rec.mkdir(parents=True); shutil.copy2(build/'CMakeCache.txt',rec/'CMakeCache.txt'); commands=subprocess.check_output([str(R/'hip-env/bin/ninja'),'-t','compdb'],cwd=build,text=True); (rec/'compile_commands.json').write_text(commands)
iso=D/'build/disable_editable'; iso.mkdir(parents=True); shutil.copy2(R/'baseline-feature-v3/build/disable_editable/sitecustomize.py',iso/'sitecustomize.py'); (D/'build/amd-sprint').mkdir(parents=True); shutil.copy2(C/'build/amd-sprint/mixed_batch_bench.py',D/'build/amd-sprint/mixed_batch_bench.py')
(R/'run_checkpoint_213_source.sh').write_text((R/'run_feature_v3_source.sh').read_text().replace('baseline-feature-v3','candidate-checkpoint-213'))
result={'source':cold_ab.source_record(D),'extensions':ext,'delta':delta,'cache_sha256':cold_ab.sha(rec/'CMakeCache.txt'),'compile_commands_sha256':cold_ab.sha(rec/'compile_commands.json')}; assert result['source']==record; (D/'build/snapshot-manifest.json').write_text(json.dumps(result,indent=2)+'\n'); (O/'preserved-manifest.json').write_text(json.dumps(result,indent=2)+'\n'); print('PRESERVED_213',record['sha256'],ext,flush=True)
