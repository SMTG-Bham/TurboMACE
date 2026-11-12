import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
R=Path(os.environ['R']); C=R/'checkout'; D=R/'candidate-host-tables-210'
sys.path.insert(0,str(R)); import cold_ab
old=json.loads((R/'baseline-feature-v3/build/snapshot-manifest.json').read_text())
manifest=json.loads((C/'build/host-tables/integrated-production-manifest.json').read_text())
for row in manifest: assert cold_ab.sha(C/row['path'])==row['sha256'],row
assert not D.exists(),D
subprocess.run(['git','worktree','add','--detach',str(D),'2cf975bc18d08abb5593fbf14f6d00afba090704'],cwd=C,check=True)
files=set(old['files'])|set(old['source_manifest']['files'])|{r['path'] for r in manifest}
for n in files:
 p=D/n; p.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(C/n,p)
for p in (R/'hip-env/lib/python3.11/site-packages/turbomace').glob('*.so'):
 shutil.copy2(p,D/'python/turbomace'/p.name)
 for d in (C,D): (d/'build/provenance').mkdir(parents=True,exist_ok=True)
 shutil.copy2(C/'build/provenance'/f'{cold_ab.sha(p)}.json',D/'build/provenance'/f'{cold_ab.sha(p)}.json')
record=D/'build/recorded-cmake'; record.mkdir(parents=True)
build=C/'build/hip-archer2-gnu'; shutil.copy2(build/'CMakeCache.txt',record/'CMakeCache.txt')
records=json.loads(subprocess.check_output([str(R/'hip-env/bin/ninja'),'-t','compdb'],cwd=build,text=True))
assert any('turbomace_hip_host_tables.dir' in r.get('output',r['command']) for r in records)
(record/'compile_commands.json').write_text(json.dumps(records,indent=2)+'\n')
iso=D/'build/disable_editable'; iso.mkdir(parents=True); shutil.copy2(R/'baseline-feature-v3/build/disable_editable/sitecustomize.py',iso/'sitecustomize.py')
(D/'build/amd-sprint').mkdir(parents=True); shutil.copy2(C/'build/amd-sprint/mixed_batch_bench.py',D/'build/amd-sprint/mixed_batch_bench.py')
wrapper=(R/'run_feature_v3_source.sh').read_text().replace('baseline-feature-v3','candidate-host-tables-210'); (R/'run_host_tables_210_source.sh').write_text(wrapper)
result={'source':cold_ab.source_record(D),'integration':manifest,'extensions':{p.name:cold_ab.sha(p) for p in (D/'python/turbomace').glob('*.so')},'cache_sha256':cold_ab.sha(record/'CMakeCache.txt'),'compile_commands_sha256':cold_ab.sha(record/'compile_commands.json')}
(D/'build/snapshot-manifest.json').write_text(json.dumps(result,indent=2)+'\n'); print('PRESERVED_NEW',result['source']['sha256'],result['extensions'],flush=True)
