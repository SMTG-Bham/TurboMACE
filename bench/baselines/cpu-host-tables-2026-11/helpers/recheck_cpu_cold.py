import importlib.util,json,statistics,subprocess,time
from pathlib import Path
ROOT=Path('/mnt/d/TurboMACE/wt/amd-host-tables')
script=ROOT/'build/host-tables/cpu_ab.py'
spec=importlib.util.spec_from_file_location('cpu_ab',script)
ab=importlib.util.module_from_spec(spec);spec.loader.exec_module(ab)
out=ab.OUT/'cold-recheck';out.mkdir(exist_ok=False)
rows=[]
for pair in range(5):
    phases=('baseline','candidate') if pair%2==0 else ('candidate','baseline')
    for phase in phases:
        stem=f'{pair}-{phase}'
        command=['taskset','-c','0',ab.PYTHON,str(script),'_worker',phase,'cold-recheck','2',str(out/(stem+'.json'))]
        row=dict(pair=pair,phase=phase,command=command,started=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        with (out/(stem+'.log')).open('w') as stream:
            run=subprocess.run(command,cwd=ROOT,env=ab.environment(phase),stdout=stream,stderr=subprocess.STDOUT)
        row['returncode']=run.returncode
        rows.append(row)
        (out/'execution.json').write_text(json.dumps(rows,indent=2)+'\n')
        if run.returncode:
            raise RuntimeError(stem+' failed')
summary=dict(status='complete',pair_order='AB BA AB BA AB',phase_stats={},paired_changes=[])
for phase in ('baseline','candidate'):
    values=[json.loads((out/f'{pair}-{phase}.json').read_text())['first_call_seconds'] for pair in range(5)]
    median=statistics.median(values)
    summary['phase_stats'][phase]=dict(median=median,mad=statistics.median(abs(x-median) for x in values),samples=values)
for pair in range(5):
    a,b=[json.loads((out/f'{pair}-{phase}.json').read_text()) for phase in ('baseline','candidate')]
    assert a['output_sha256']==b['output_sha256']
    summary['paired_changes'].append(b['first_call_seconds']/a['first_call_seconds']-1)
summary['change_fraction']=summary['phase_stats']['candidate']['median']/summary['phase_stats']['baseline']['median']-1
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
