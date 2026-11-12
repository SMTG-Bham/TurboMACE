"""Fresh, source-isolated four-case CPU A/B for the #210 host-table extraction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/mnt/d/TurboMACE/wt/amd-host-tables')
OUT=ROOT/'build/host-tables/cpu-ab'
PYTHON='/tmp/turbomace-host-tables-0678b21/venv/bin/python'
DEPS='/tmp/turbomace-cpu-ci-654ec32-IHMtAq/venv/bin'
BUILDS=json.loads((ROOT/'build/host-tables/cpu-ab-builds.json').read_text())
sys.path.insert(0,str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment(phase):
    row=next(item for item in BUILDS['builds'] if item['phase']==phase)
    env=dict(os.environ)
    for name in list(env):
        if name.startswith(('TM_','TURBOMACE_')):
            del env[name]
    env.update(PYTHONPATH=str(Path(row['source'])/'python'),
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',TM_ISA='base',
               LD_PRELOAD='/lib/x86_64-linux-gnu/libgomp.so.1',
               PATH=str(Path(PYTHON).parent)+':'+DEPS+':'+os.environ['PATH'])
    return env


def prepare():
    OUT.mkdir(exist_ok=False)
    import torch
    sys.path.insert(0,str(ROOT/'tests'))
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.save(make_model(**VARIANTS['nonlinear']),OUT/'nonlinear.model')
    config=json.loads((ROOT/'bench/baselines/cpu-nl-gate-2026-11/config.json').read_text())
    config['name']='cpu-host-table-extraction'
    config['defaults']['model']['path']=str(OUT/'nonlinear.model')
    (OUT/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (OUT/'preparation.json').write_text(json.dumps(dict(model_sha256=sha(OUT/'nonlinear.model'),
        config_sha256=sha(OUT/'config.json'),helper_sha256=sha(__file__),
        benchmark_sha256=sha(ROOT/'bench/suite.py'),source_config='bench/baselines/cpu-nl-gate-2026-11/config.json'),indent=2)+'\n')
    print('CPU_AB_PREPARED',flush=True)


def worker(phase,action,case_index,output):
    import numpy as np
    import torch
    import turbomace
    from turbomace import _core,_isa
    from turbomace.neighbors import build_graph
    from bench import suite
    row=next(item for item in BUILDS['builds'] if item['phase']==phase)
    assert Path(_core.__file__).resolve()==Path(row['extension']['path']).resolve()
    assert sha(_core.__file__)==row['extension']['sha256']
    assert _isa.name=='base'
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    case=suite.load_config(OUT/'config.json')['cases'][case_index]
    start=time.perf_counter()
    program,oracle,source=suite._model(case)
    export_seconds=time.perf_counter()-start
    start=time.perf_counter()
    model=turbomace.load(program,device='cpu',precision=case['precision'],radial=case['radial'],spline_tol=case['spline_tol'])
    model_load_seconds=time.perf_counter()-start
    atoms=suite._structures(case,program.meta['atomic_numbers'])
    graph,_,_=build_graph(atoms,model.r_max,model.species_of)
    graph.version=1
    start=time.perf_counter()
    initial=model.compute_graph(graph)
    first_seconds=time.perf_counter()-start
    assert not any('falling back to the exact radial MLP' in notice for notice in model.notices)
    for _ in range(10):
        model.compute_graph(graph)
    print('MEASURED_PROFILE_CALLS_BEGIN',case['name'],flush=True)
    start=time.perf_counter()
    for _ in range(30):
        actual=model.compute_graph(graph)
    elapsed=time.perf_counter()-start
    print('MEASURED_PROFILE_CALLS_END',case['name'],flush=True)
    assert all(np.array_equal(initial[key],actual[key]) for key in initial)
    report=dict(phase=phase,action=action,case=case,core_path=_core.__file__,core_sha256=sha(_core.__file__),
                checkpoint_and_export_seconds=export_seconds,model_load_seconds=model_load_seconds,
                first_call_seconds=first_seconds,warm_calls=10,measured_calls=30,measured_seconds=elapsed,
                first_call_scope='native workspace allocation, lazy spline tables if selected, and one graph evaluation',
                timing_scope='diagnostic profiled calls' if action=='profile' else 'unprofiled cold/load diagnostic',
                output_sha256=suite._array_hash(actual),program_sha256=suite._program_hash(program),
                memory_report=model.engine.memory_report(),peak_rss_bytes=suite._peak_rss_bytes(),
                notices=model.notices,spline_error=model.spline_error)
    Path(output).write_text(json.dumps(report,indent=2)+'\n')


def run():
    if not (OUT/'config.json').is_file():
        raise RuntimeError('prepare first')
    if json.loads((ROOT/'build/host-tables/full-cpu.json').read_text())['status']!='passed':
        raise RuntimeError('full CPU suite must finish successfully before timing')
    # There is deliberately no automatic idle detection/override: the coordinator
    # establishes that all task-owned local tests and builds have stopped first.
    summary=dict(status='running',started=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                 affinity=[0],builds=BUILDS['builds'],runs=[])
    (OUT/'run.json').write_text(json.dumps(summary,indent=2)+'\n')
    for phase in ('baseline','candidate'):
        env=environment(phase)
        cmd=['taskset','-c','0',PYTHON,'-m','bench.suite','run','--config',str(OUT/'config.json'),
             '--output',str(OUT/(phase+'.json')),'--require-all','--timeout','1200']
        with (OUT/(phase+'.log')).open('w') as stream:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        recorded_env={name:value for name,value in env.items() if name.startswith(('TM_','TURBOMACE_'))
                      or name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
                                  'VECLIB_MAXIMUM_THREADS','LD_PRELOAD','PYTHONPATH','PATH','TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD')}
        summary['runs'].append(dict(phase=phase,command=cmd,returncode=result.returncode,environment=recorded_env,
                                   source=str(next(r for r in BUILDS['builds'] if r['phase']==phase)['source'])))
        (OUT/'run.json').write_text(json.dumps(summary,indent=2)+'\n')
        print('CPU_BENCH',phase,result.returncode,flush=True)
        if result.returncode:
            raise RuntimeError('standard benchmark failed: '+phase)
    cmd=[PYTHON,'-m','bench.suite','compare',str(OUT/'baseline.json'),str(OUT/'candidate.json')]
    result=subprocess.run(cmd,cwd=ROOT,env=environment('candidate'),capture_output=True,text=True)
    (OUT/'compare.json').write_text(result.stdout)
    (OUT/'compare.stderr').write_text(result.stderr)
    summary['compare_returncode']=result.returncode
    # Fresh workers separately record load/cold times; never substitute these or
    # the instrumented operation profiles for the standard warmed comparison.
    for phase in ('baseline','candidate'):
        for action,repeats in (('cold',5),('profile',1)):
            env=environment(phase)
            if action=='profile':
                env['TM_PROFILE']='1'
            for case in range(4):
                for repeat in range(repeats):
                    stem=f'{phase}-{action}-{case}-{repeat}'
                    cmd=['taskset','-c','0',PYTHON,str(Path(__file__).resolve()),'_worker',phase,action,str(case),str(OUT/(stem+'.json'))]
                    with (OUT/(stem+'.log')).open('w') as stream:
                        result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                    if result.returncode:
                        raise RuntimeError('cold/profile worker failed: '+stem)
            print('CPU_AUX',phase,action,flush=True)
    summary.update(status='passed' if summary['compare_returncode']==0 else 'comparison_failed',
                   finished=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (OUT/'run.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('CPU_AB_COMPLETE',summary['status'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='_worker':
        worker(sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5])
    elif sys.argv[1]=='prepare':
        prepare()
    elif sys.argv[1]=='run':
        run()
    else:
        raise ValueError('prepare or run')
