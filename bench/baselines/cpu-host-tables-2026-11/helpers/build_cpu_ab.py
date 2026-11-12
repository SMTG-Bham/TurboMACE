import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

ROOT = Path('/mnt/d/TurboMACE/wt/amd-host-tables')
OUT = ROOT/'build/host-tables'
WORK = Path('/tmp/turbomace-host-tables-0678b21/cpu-ab')
PYTHON = '/tmp/turbomace-host-tables-0678b21/venv/bin/python'
DEPS = '/tmp/turbomace-cpu-ci-654ec32-IHMtAq/venv/bin'
WORK.mkdir(exist_ok=False)
archive = OUT/'cpu-ab-baseline-source.tar'
overlay = json.loads((OUT/'cpu-ab-overlay.json').read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
env = dict(os.environ,PATH=str(Path(PYTHON).parent)+':'+DEPS+':'+os.environ['PATH'],
           CXXFLAGS='-I/home/scanlon/anaconda3/include',
           OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
           LD_PRELOAD='/lib/x86_64-linux-gnu/libgomp.so.1',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
record = dict(status='running', started=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              archive_sha256=sha(archive),overlay={name:sha(ROOT/name) for name in overlay},builds=[])
report=OUT/'cpu-ab-builds.json'
report.write_text(json.dumps(record,indent=2)+'\n')
for phase in ('baseline','candidate'):
    source=WORK/(phase+'-source')
    source.mkdir()
    with tarfile.open(archive) as stream:
        stream.extractall(source,filter='data')
    if phase=='candidate':
        for name in overlay:
            target=source/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,target)
    build=WORK/(phase+'-build')
    command=[PYTHON,'-m','cmake','-S',str(source),'-B',str(build),'-G','Ninja',
             '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
             '-DCMAKE_MAKE_PROGRAM='+DEPS+'/ninja','-DCMAKE_CXX_COMPILER=/usr/bin/g++',
             '-DPython_EXECUTABLE='+PYTHON,'-DTURBOMACE_CUDA=OFF','-DTURBOMACE_METAL=OFF',
             '-DTURBOMACE_HIP=OFF','-DTURBOMACE_OPENMP=ON','-DTURBOMACE_NATIVE=OFF',
             '-DTURBOMACE_ISA_VARIANTS=OFF','-DTURBOMACE_DISPERSION=OFF','-DTURBOMACE_LAMMPS_LIB=OFF',
             '-DBLAS_LIBRARIES=/home/scanlon/anaconda3/lib/libopenblas.so']
    row=dict(phase=phase,source=str(source),build=str(build),steps=[])
    record['builds'].append(row)
    for label,cmd in [('configure',command),('compile',[PYTHON,'-m','cmake','--build',str(build),'--target','_core','-j2'])]:
        start=time.monotonic()
        with (OUT/('cpu-ab-'+phase+'-'+label+'.log')).open('w') as log:
            result=subprocess.run(cmd,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
        row['steps'].append(dict(name=label,command=cmd,returncode=result.returncode,seconds=time.monotonic()-start))
        report.write_text(json.dumps(record,indent=2)+'\n')
        print(phase,label,result.returncode,flush=True)
        if result.returncode:
            record['status']='failed'
            report.write_text(json.dumps(record,indent=2)+'\n')
            raise SystemExit(result.returncode)
    extension=next(build.glob('_core*.so'))
    installed=source/'python/turbomace'/extension.name
    shutil.copy2(extension,installed)
    row['extension']=dict(path=str(installed),sha256=sha(installed))
    runenv=dict(env,PYTHONPATH=str(source/'python'))
    result=subprocess.run([PYTHON,str(source/'build_tools/record_build.py'),'--build-dir',str(build)],
                          cwd=source,env=runenv,capture_output=True,text=True)
    (OUT/('cpu-ab-'+phase+'-provenance.log')).write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError('could not record exact build provenance: '+result.stderr)
    manifest=source/'build/provenance'/(row['extension']['sha256']+'.json')
    row['provenance']=json.loads(manifest.read_text())
    (ROOT/'build/provenance').mkdir(parents=True,exist_ok=True)
    shutil.copy2(manifest,ROOT/'build/provenance'/manifest.name)
    report.write_text(json.dumps(record,indent=2)+'\n')
record.update(status='passed',finished=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
report.write_text(json.dumps(record,indent=2)+'\n')
print('CPU_AB_BUILDS_READY',flush=True)
