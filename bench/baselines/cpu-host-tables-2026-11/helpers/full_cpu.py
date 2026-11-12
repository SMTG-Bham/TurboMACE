"""Full isolated CPU selection for #210, with immutable source/native scope checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/mnt/d/TurboMACE/wt/amd-host-tables')
OUT = ROOT / 'build/host-tables'
PYTHON = Path('/tmp/turbomace-host-tables-0678b21/venv/bin/python')
DEPS_BIN = Path('/tmp/turbomace-cpu-ci-654ec32-IHMtAq/venv/bin')
REPORT = OUT / 'full-cpu.json'
git_directory = (ROOT / '.git').read_text().strip().split(': ', 1)[1].replace('\\', '/')
if len(git_directory) > 2 and git_directory[1:3] == ':/':
    git_directory = '/mnt/' + git_directory[0].lower() + git_directory[2:]
GIT = ['git', '--git-dir='+git_directory, '--work-tree='+str(ROOT)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = subprocess.check_output(GIT+['ls-files', '--cached', '--others', '--exclude-standard',
                                     'python', 'cpp', 'tests', 'build_tools', 'CMakeLists.txt',
                                     'pyproject.toml', 'pytest.ini'], cwd=ROOT, text=True).splitlines()
    return {name: sha(ROOT/name) for name in sorted(set(paths)) if (ROOT/name).is_file()}


env = dict(os.environ,
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
           VECLIB_MAXIMUM_THREADS='1', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',
           PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', LD_PRELOAD='/lib/x86_64-linux-gnu/libgomp.so.1',
           PYTHONPATH=str(ROOT/'python'),
           PATH=str(PYTHON.parent)+os.pathsep+str(DEPS_BIN)+os.pathsep+os.environ.get('PATH', ''))
for name in list(env):
    if name.startswith(('TM_', 'TURBOMACE_')):
        del env[name]
probe = r'''
import hashlib, json, pathlib, sys
import turbomace
from turbomace import _core
root = pathlib.Path('/mnt/d/TurboMACE/wt/amd-host-tables/python').resolve()
modules = {name: pathlib.Path(module.__file__).resolve() for name, module in [('turbomace', turbomace), ('_core', _core)]}
assert all(path.is_relative_to(root) for path in modules.values()), modules
finders = [type(f).__module__ + '.' + type(f).__qualname__ for f in sys.meta_path]
assert not any('editable' in name.lower() for name in finders), finders
maps = pathlib.Path('/proc/self/maps').read_text().splitlines()
openmp = sorted({line.split()[-1] for line in maps if '/libgomp' in line or '/libomp.' in line})
assert len(openmp) == 1 and openmp[0].startswith('/usr/lib/'), openmp
print(json.dumps(dict(executable=sys.executable, paths={name:str(path) for name,path in modules.items()},
                     native_sha256=hashlib.sha256(modules['_core'].read_bytes()).hexdigest(),
                     sys_path=sys.path, meta_path=finders, openmp=openmp)))
'''
preflight = subprocess.run([str(PYTHON), '-c', probe], cwd=ROOT, env=env, text=True, capture_output=True)
(OUT/'full-cpu-imports.log').write_text(preflight.stdout+preflight.stderr)
if preflight.returncode:
    print(preflight.stdout+preflight.stderr, flush=True)
    raise SystemExit(preflight.returncode)
metadata = json.loads(preflight.stdout)
metadata.update(command=[str(PYTHON), '-m', 'pytest', '-q', '-ra', '-W', 'ignore', 'tests/',
                         '-m', 'not cuda and not hip and not metal and not slow', '--durations=30',
                         '--junitxml='+str(OUT/'full-cpu.xml')],
                source_hashes=source_hashes(),
                git_head=subprocess.check_output(GIT+['rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                git_status=subprocess.check_output(GIT+['status', '--short'], cwd=ROOT, text=True),
                environment={name:env[name] for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                   'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','LD_PRELOAD','PYTHONPATH','PATH',
                   'PYTEST_DISABLE_PLUGIN_AUTOLOAD','TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD')},
                started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),status='running')
REPORT.write_text(json.dumps(metadata,indent=2)+'\n')
print('FULL_CPU_STARTED '+str(REPORT),flush=True)
start=time.monotonic()
with (OUT/'full-cpu.log').open('w') as stream:
    result=subprocess.run(metadata['command'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
metadata.update(returncode=result.returncode,seconds=time.monotonic()-start,
                finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
current=source_hashes()
metadata['source_changed']=[name for name in sorted(set(current)|set(metadata['source_hashes']))
                            if current.get(name) != metadata['source_hashes'].get(name)]
metadata['native_unchanged'] = sha(Path(metadata['paths']['_core'])) == metadata['native_sha256']
metadata['status']='passed' if result.returncode==0 and not metadata['source_changed'] and metadata['native_unchanged'] else 'failed'
REPORT.write_text(json.dumps(metadata,indent=2)+'\n')
print((OUT/'full-cpu.log').read_text()[-16000:],flush=True)
print('FULL_CPU_COMPLETE '+metadata['status'],flush=True)
raise SystemExit(0 if metadata['status']=='passed' else 1)
