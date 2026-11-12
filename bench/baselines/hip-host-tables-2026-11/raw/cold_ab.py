#!/usr/bin/env python3
"""Issue #210 diagnostic controller; no production edits, downloads, or skips.

prepare exports identical fixtures/oracles once. build-probe compiles a separate
host-table inspector from each checkout's recorded compiler command. run uses
fresh, sequential source-isolated workers; --device cpu repeats the same matrix
for CPU preservation. Table hashes are host diagnostics, not device readbacks.
OMAT uses the recorded nonperiodic cluster_40 fixture (energy/forces only);
synthetic periodic fixtures cover stress. This is not full trained qualification.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
MODELS = ('residual', 'nonlinear', 'omat')
BUDGET = 1536 << 20
TOL = 1e-10
REMOVED_EDITABLE_FINDERS = []


def spline_tol(model, precision):
    # Existing trained-model qualification uses 1e-7 in both precisions;
    # strict synthetic fp64 qualification uses 1e-10. Oracle gates stay unchanged.
    return 1e-7 if model == 'omat' or precision == 'fp32' else TOL


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def source_record(root):
    files = {}
    for directory in ('cpp', 'python/turbomace', 'build_tools'):
        for path in sorted((root / directory).rglob('*')):
            if path.is_file() and path.suffix in {'.py', '.cpp', '.hpp', '.h', '.cu', '.cuh', '.hip', '.cmake'}:
                files[path.relative_to(root).as_posix()] = sha(path)
    files['CMakeLists.txt'] = sha(root / 'CMakeLists.txt')
    return dict(sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), files=files)


def stage(root, extensions, output):
    package = output / 'turbomace'
    shutil.copytree(root / 'python/turbomace', package,
                    ignore=shutil.ignore_patterns('__pycache__', '*.so', '*.pyd', '*.dylib'))
    binaries = list(extensions.glob('_core*.so')) + list(extensions.glob('_hip*.so'))
    if not any(p.name.startswith('_core.') for p in binaries) or not any(p.name.startswith('_hip.') for p in binaries):
        raise RuntimeError('extension directory must contain _core and _hip (plus any selected ISA modules)')
    for binary in binaries:
        shutil.copy2(binary, package / binary.name)
    return dict(root=str(root), package_parent=str(output), source=source_record(root),
                extensions={p.name: dict(path=str(p), sha256=sha(p)) for p in binaries})


def isolate(job):
    stage_path = Path(job['stage']['package_parent']).resolve()
    root = Path(job['stage']['root']).resolve()
    # scikit-build's installed editable redirector takes precedence over a
    # prepended package directory. Disable only TurboMACE's two known finders;
    # keep dependency finders and module-provided Python paths intact.
    if any(name == 'turbomace' or name.startswith('turbomace.') for name in sys.modules):
        raise RuntimeError('TurboMACE was imported before source isolation')
    for finder in list(sys.meta_path):
        module = getattr(finder, '__module__', type(finder).__module__)
        if module in {'_editable_skbc_turbomace', '_turbomace_editable'}:
            REMOVED_EDITABLE_FINDERS.append(module)
            sys.meta_path.remove(finder)
    sys.path[:0] = [str(stage_path), str(root), str(root / 'tests')]
    import turbomace
    if not Path(turbomace.__file__).resolve().is_relative_to(stage_path):
        raise RuntimeError('wrong Python package imported')
    return root, stage_path


def audit_runtime(stage_path, requested=None):
    import torch
    import turbomace._core as core
    from turbomace import _isa
    mappings = Path('/proc/self/maps').read_text().splitlines()
    paths = sorted({str(Path(line.split()[-1]).resolve()) for line in mappings
                    if any(token in line for token in ('libgomp', 'libomp', 'libiomp'))})
    if len(paths) != 1 or 'libgomp' not in Path(paths[0]).name:
        raise RuntimeError(f'expected one GNU OpenMP runtime, observed {paths}')
    imported = {}
    for name, module in list(sys.modules.items()):
        file = getattr(module, '__file__', None)
        if name.startswith('turbomace') and file:
            path = Path(file).resolve()
            if not path.is_relative_to(stage_path):
                raise RuntimeError(f'mixed source/binary import: {name}: {path}')
            if path.suffix == '.so':
                imported[name] = dict(path=str(path), sha256=sha(path))
    threads = dict(native=core.num_threads(), torch=torch.get_num_threads(),
                   requested=requested, affinity=sorted(os.sched_getaffinity(0)))
    if requested is not None and (threads['native'] != requested or threads['torch'] != requested):
        raise RuntimeError(f'effective thread count mismatch: {threads}')
    blas = sorted({str(Path(line.split()[-1]).resolve()) for line in mappings
                   if any(token in line.lower() for token in ('libopenblas', 'libblas.', 'libsci_'))})
    return dict(threads=threads, cpu_isa=_isa.name,
                editable_finders_removed=list(REMOVED_EDITABLE_FINDERS),
                openmp=[dict(path=p, sha256=sha(p)) for p in paths], extensions=imported,
                host_blas=[dict(path=p, sha256=sha(p)) for p in blas])


def arrays_hash(arrays):
    digest = hashlib.sha256()
    for key, array in sorted(arrays.items()):
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes(order='C'))
    return digest.hexdigest()


def table_difference(old_path, new_path, precision):
    """Compare labelled dump sections; stream large coefficient arrays in chunks."""
    import numpy as np
    fields = ('scalars', 'grid', 'seg_start', 'seg_n', 'seg_inv_h', 'pair_table',
              'pseg_start', 'pseg_n', 'pseg_inv_h', 'pseg_rec', 'coefficients')
    sections, index = [], 0
    with Path(old_path).open('rb') as old, Path(new_path).open('rb') as new:
        while True:
            heads = [stream.read(8) for stream in (old, new)]
            if heads == [b'', b'']:
                break
            if any(len(head) != 8 for head in heads):
                raise RuntimeError('table dump section count changed or truncated')
            sizes = [struct.unpack('Q', head)[0] for head in heads]
            name = fields[index % len(fields)]
            item = dict(radial=index // len(fields), field=name, old_bytes=sizes[0], new_bytes=sizes[1])
            if sizes[0] != sizes[1]:
                item['identical'] = False
                for stream, size in zip((old, new), sizes):
                    stream.seek(size, 1)
            elif name != 'coefficients':
                item['identical'] = old.read(sizes[0]) == new.read(sizes[1])
            else:
                dtype = np.dtype('f4' if precision == 'fp32' else 'f8')
                remaining, different, maximum = sizes[0], 0, 0.
                while remaining:
                    count = min(remaining, 1 << 21)
                    a, b = (np.frombuffer(stream.read(count), dtype=dtype) for stream in (old, new))
                    if a.nbytes != count or b.nbytes != count or not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise RuntimeError('nonfinite or truncated coefficient dump')
                    bits = np.dtype('u4' if precision == 'fp32' else 'u8')
                    different += int(np.count_nonzero(a.view(bits) != b.view(bits)))
                    maximum = max(maximum, float(np.abs(a.astype(float)-b.astype(float)).max()))
                    remaining -= count
                item.update(identical=different == 0, differing_coefficients=different, max_absolute=maximum)
            sections.append(item)
            index += 1
    return dict(identical=all(item['identical'] for item in sections), sections=sections)


def prepare_worker(job):
    root, stage_path = isolate(job)
    import numpy as np
    import torch
    from ase import Atoms
    from support.helpers import mace_batch
    from turbomace._testing import make_model, bulk_structures
    from turbomace.export.mace_export import export_model
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checkpoint = Path(job['checkpoint']).resolve(strict=True)
    if sha(checkpoint) != job['checkpoint_sha256'].lower():
        raise RuntimeError('trusted checkpoint SHA256 mismatch')
    assets = Path(job['assets'])
    fixtures = {}
    for name in MODELS:
        if name == 'omat':
            model = torch.load(checkpoint, map_location='cpu', weights_only=False).double().eval()
            unit = Atoms('SrTiO3', scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0],
                                                    [.5, 0, .5], [0, .5, .5]], cell=np.eye(3) * 3.905, pbc=True)
            atoms = [unit.repeat((2, 2, 2))]
            atoms[0].pbc = False
            atoms[0].center(vacuum=6)
            atoms[0].rattle(.05, seed=5)
        else:
            kwargs = {} if name == 'residual' else dict(block='RealAgnosticResidualNonLinearInteractionBlock',
                                                       first_block='RealAgnosticResidualNonLinearInteractionBlock')
            model = make_model(seed=210, **kwargs)
            atoms = bulk_structures(64, 1, [1, 6, 8], seed=210)
        program = export_model(model)
        program_file = assets / f'{name}.tmace'
        program.save(str(program_file))
        periodic = bool(all(at.pbc.all() for at in atoms))
        batch = mace_batch(model, atoms)
        oracle = model(batch.to_dict(), compute_force=True, compute_stress=periodic, training=False)
        expected = {key: oracle[key].detach().cpu().numpy().copy()
                    for key in (('energy', 'forces', 'stress') if periodic else ('energy', 'forces'))}
        if any(not np.isfinite(array).all() for array in expected.values()):
            raise RuntimeError('nonfinite oracle')
        np.savez(assets / f'{name}-oracle.npz', **expected)
        geometry = [dict(numbers=at.numbers.tolist(), positions=at.positions.tolist(),
                         cell=at.cell.array.tolist(), pbc=at.pbc.tolist()) for at in atoms]
        write(assets / f'{name}-atoms.json', geometry)
        present = sorted({program.meta['atomic_numbers'].index(int(z)) for at in atoms for z in at.numbers})
        fixtures[name] = dict(program_sha256=sha(program_file), oracle_sha256=arrays_hash(expected),
                              geometry_sha256=sha(assets / f'{name}-atoms.json'), present=present,
                              geometry='cluster_40' if name == 'omat' else 'periodic_HCO_diamond_64_seed210',
                              outputs='efs' if periodic else 'ef',
                              atoms=sum(map(len, atoms)), checkpoint_sha256=sha(checkpoint) if name == 'omat' else None)
    return dict(fixtures=fixtures, source=job['stage']['source'], runtime=audit_runtime(stage_path, 1),
                checkpoint=dict(path=str(checkpoint), sha256=sha(checkpoint)))


def worker(job):
    root, stage_path = isolate(job)
    import numpy as np
    import torch
    import turbomace
    from ase import Atoms
    from bench import suite
    from turbomace.program import Program
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(job['threads'])
    audit = audit_runtime(stage_path, job['threads'])
    assets = Path(job['assets'])
    name = job['model']
    tol = spline_tol(name, job['precision'])
    program_path = assets / f'{name}.tmace'
    oracle = dict(np.load(assets / f'{name}-oracle.npz'))
    atoms = [Atoms(**item) for item in json.loads((assets / f'{name}-atoms.json').read_text())]
    fixtures = json.loads((assets / 'fixtures.json').read_text())['fixtures'][name]
    if sha(program_path) != fixtures['program_sha256'] or arrays_hash(oracle) != fixtures['oracle_sha256']:
        raise RuntimeError('fixture/program hash changed')
    if sha(assets / f'{name}-atoms.json') != fixtures['geometry_sha256']:
        raise RuntimeError('geometry hash changed')
    original_load = turbomace.load
    spline_models = []
    def load(*args, **kwargs):
        model = original_load(*args, **kwargs)
        if kwargs.get('radial') == 'spline':
            model.engine.set_options(True, tol, BUDGET)
            spline_models.append(model)
        return model
    turbomace.load = load
    suite._model = lambda case: (Program.load(str(program_path)), None, dict(file_sha256=sha(program_path)))
    suite._structures = lambda case, atomic_numbers: atoms
    captured = {}
    def accuracy(actual, cpu_exact, structures, case, unused_oracle):
        if set(actual) != set(oracle) or set(cpu_exact) != set(oracle):
            raise RuntimeError('result key mismatch')
        for key in oracle:
            for label, values in (('actual', actual), ('cpu_exact', cpu_exact)):
                if values[key].shape != oracle[key].shape or not np.isfinite(values[key]).all():
                    raise RuntimeError(f'invalid {label} result {key}')
        limits = ({'energy_per_atom': 5e-10, 'forces': 1e-6, 'stress': 1e-8} if job['precision'] == 'fp64'
                  else {'energy_per_atom': 5e-7, 'forces': 1e-5, 'stress': 5e-8}) if name == 'omat' else (
                  {'energy_per_atom': 1e-6, 'forces': 1e-5, 'stress': 1e-6} if job['precision'] == 'fp64'
                  else {'energy_per_atom': 2e-5, 'forces': 2e-4, 'stress': 2e-5})
        # Existing synthetic gates scale only large synthetic outputs; trained gates are absolute.
        if name != 'omat':
            for key, source in (('energy_per_atom', oracle['energy'] / np.array([len(at) for at in atoms])),
                                ('forces', oracle['forces']), ('stress', oracle['stress'])):
                limits[key] *= max(1., float(np.abs(source).max()))
        if 'stress' not in oracle:
            limits.pop('stress')
        errors = dict(energy_per_atom=float(np.max(np.abs(actual['energy'] - oracle['energy']) /
                                                   np.array([len(at) for at in atoms]))),
                      forces=float(np.max(np.abs(actual['forces'] - oracle['forces']))))
        if 'stress' in oracle:
            errors['stress'] = float(np.max(np.abs(actual['stress'] - oracle['stress'])))
        # Match the existing HIP same-radial CPU path gate, outside every timing/memory snapshot.
        cpu = load(Program.load(str(program_path)), device='cpu', radial='spline',
                   precision=job['precision'], spline_tol=tol)
        cpu_spline = cpu.compute(atoms, forces=True, stress='stress' in oracle)
        if set(cpu_spline) != set(actual):
            raise RuntimeError('CPU spline path result key mismatch')
        path_errors = {}
        path_passed = True
        for key in actual:
            if cpu_spline[key].shape != actual[key].shape or not np.isfinite(cpu_spline[key]).all():
                raise RuntimeError(f'invalid CPU spline path result {key}')
            path_errors[key] = float(np.abs(actual[key]-cpu_spline[key]).max()/max(1., float(np.abs(cpu_spline[key]).max())))
            if job['precision'] == 'fp64':
                path_passed &= path_errors[key] <= 1e-9
            else:
                path_passed &= bool(np.allclose(actual[key], cpu_spline[key], rtol=2e-5, atol=2e-5))
        if any('falling back' in notice for notice in cpu.notices):
            raise RuntimeError('CPU spline path fell back')
        captured.update(output_sha256=arrays_hash(actual), cpu_exact_sha256=arrays_hash(cpu_exact),
                        cpu_spline_sha256=arrays_hash(cpu_spline))
        np.savez(Path(job['result']).with_suffix('.npz'), **actual,
                 **{'cpu_exact_' + key: value for key, value in cpu_exact.items()},
                 **{'cpu_spline_' + key: value for key, value in cpu_spline.items()})
        return dict(passed=path_passed and all(errors[key] <= limits[key] for key in limits), max_absolute_error=errors,
                    absolute_tolerances=limits, oracle='saved public mace-torch float64 oracle',
                    cpu_spline_path=dict(passed=path_passed, normalized_max_error=path_errors,
                                         gate='fp64 max-relative1e-9; fp32 allclose rtol=atol=2e-5'))
    suite._accuracy = accuracy
    case = dict(suite.DEFAULTS, name=f"{name}-{job['precision']}-t{job['threads']}", device=job['device'],
                precision=job['precision'], threads=job['threads'], spline_tol=tol, outputs=fixtures['outputs'], warmup=3,
                samples=30, iterations=1, model=dict(kind='program', path=str(program_path)))
    if job.get('profile'):
        from turbomace.neighbors import build_graph
        model = load(Program.load(str(program_path)), device=job['device'], precision=job['precision'],
                     radial='spline', spline_tol=tol)
        graph, _, _ = build_graph(atoms, model.r_max, model.species_of)
        model.compute_graph(graph, virial=fixtures['outputs'] == 'efs')
        if any('falling back' in notice for notice in model.notices):
            raise RuntimeError('profile case fell back')
        return dict(profile_only=True, spline_error=model.spline_error, runtime=audit_runtime(stage_path, job['threads']))
    result = suite._worker(case)
    if any('falling back' in notice for model in spline_models for notice in model.notices):
        raise RuntimeError('spline fallback invalidates the cold-table case')
    result.update(case=case, fixture=fixtures, snapshots=captured, source=job['stage']['source'],
                  runtime_before=audit, runtime_after=audit_runtime(stage_path, job['threads']))
    if not result['accuracy']['repeat_bitwise_equal']:
        result.update(status='error', error='repeat was not bitwise equal')
    return result


def environment(threads, profile=False):
    env = {key: value for key, value in os.environ.items() if not key.startswith('TM_')}
    env.update(OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads), OMP_DYNAMIC='FALSE',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS=str(threads), NUMEXPR_NUM_THREADS='1',
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    if profile:
        env['TM_PROFILE'] = '1'
    return env


def launch(python, action, job, output):
    write(output.with_suffix('.job.json'), job)
    with output.with_suffix('.log').open('w') as stream:
        # ARCHER2's module PyTorch is exposed through PYTHONPATH; -s rejects the
        # user site without discarding that module path as -I would.
        process = subprocess.run([python, '-s', str(Path(__file__).resolve()), action,
                                  str(output.with_suffix('.job.json'))], env=environment(job.get('threads', 1), job.get('profile', False)),
                                 stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f'worker failed; see {output.with_suffix(".log")}')
    return json.loads(output.read_text())


def build_probe(args):
    root, build = args.root.resolve(), args.build_dir.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    cache = dict(line.split('=', 1) for line in (build / 'CMakeCache.txt').read_text().splitlines()
                 if '=' in line and not line.startswith(('#', '//')))
    records = json.loads((build / 'compile_commands.json').read_text())
    host = next((r for r in records if 'turbomace_hip_host_tables.dir' in r.get('output', r['command'])), None)
    if not (root / 'cpp/src/cpu/radial_prepare.cpp').is_file():
        host = None  # Original source: inline preparation belongs to the HIP caller.
    elif host is None:
        raise RuntimeError('new source requires the recorded turbomace_hip_host_tables compile command')
    hip = next(r for r in records if r['file'].endswith('hip_radial.hip'))
    graph = next(r for r in records if 'turbomace_hip.dir' in r.get('output', r['command']) and r['file'].endswith('/graph.cpp'))
    old_root = cache.get('CMAKE_HOME_DIRECTORY:INTERNAL', str(root))
    commands = []
    def compile(entry, source, destination, host_only=False):
        command = shlex.split(entry['command'])
        # Use the selected source snapshot, retaining this build's compiler and flags.
        command = [item.replace(entry['directory'], str(build)).replace(old_root, str(root)) for item in command]
        for flag in ('-o', '-c', '-MF', '-MT', '-MQ'):
            if flag in command:
                position = command.index(flag)
                del command[position:position+2]
        command = [item for item in command if item not in ('-MD', '-MMD')]
        if host_only:
            command.append('--offload-host-only')
        command += [f'-I{root}/cpp/src/cpu', '-c', str(source), '-o', str(destination)]
        subprocess.run(command, cwd=build, check=True)
        commands.append(command)
    objects = []
    for name, source in (('probe', HERE / 'table_probe.cpp'), ('graph', root / 'cpp/src/common/graph.cpp'),
                         ('reader', root / 'cpp/src/common/tmace_reader.cpp'), ('blas', root / 'cpp/src/cpu/blas.cpp')):
        target = args.output / (name + '.o')
        compile((host or hip) if name == 'probe' else graph, source, target, name == 'probe' and host is None)
        objects.append(target)
    if host:
        target = args.output / 'prepare.o'
        compile(host, root / 'cpp/src/cpu/radial_prepare.cpp', target)
        objects.append(target)
    libraries = args.blas_library or next((value.split(';') for key, value in cache.items() if key.split(':')[0] == 'BLAS_LIBRARIES'), [])
    if not libraries or any(not Path(path).is_file() for path in libraries):
        raise RuntimeError('supply absolute --blas-library arguments matching the engine build')
    cxx = shlex.split(graph['command'])[0]
    executable = args.output / 'table-probe'
    command = [cxx, *(str(p) for p in objects), *libraries, '-o', str(executable), '-pthread', '-ldl']
    command += [f'-Wl,-rpath,{Path(path).parent}' for path in libraries]
    if host:
        command.append('-fopenmp')
    command += args.link_arg
    subprocess.run(command, check=True)
    commands.append(command)
    write(args.output / 'build.json', dict(executable=str(executable), sha256=sha(executable), commands=commands,
          mode='GNU host OpenMP' if host else 'original HIP compiler host-only serial', source=source_record(root),
          inspector_sha256=sha(HERE / 'table_probe.cpp'), blas={path: sha(path) for path in libraries}))


def run(args):
    if max(args.threads) > len(os.sched_getaffinity(0)):
        raise RuntimeError('timing matrix requests more threads than the allocated CPU affinity')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    stages = {label: stage(getattr(args, label+'_root').resolve(), getattr(args, label+'_extensions').resolve(), output / label)
              for label in ('old', 'new')}
    if not args.smoke_identical:
        module = '_core.' if args.device == 'cpu' else '_hip.'
        digests = [next(value['sha256'] for key, value in stages[label]['extensions'].items() if key.startswith(module))
                   for label in ('old', 'new')]
        if digests[0] == digests[1] or stages['old']['source']['sha256'] == stages['new']['source']['sha256']:
            raise RuntimeError('old/new source and target binaries must differ; identical-build smoke is not acceptance')
    probes = {}
    for label in ('old', 'new'):
        probe = getattr(args, label+'_probe').resolve(strict=True)
        probes[label] = json.loads((probe.parent / 'build.json').read_text())
        if probes[label]['sha256'] != sha(probe) or probes[label]['source']['sha256'] != stages[label]['source']['sha256']:
            raise RuntimeError(f'{label} table probe does not match the declared source snapshot/binary')
    fixtures = json.loads((args.assets / 'fixtures.json').read_text())
    rows, tables, profiles, table_differences = [], [], [], []
    started = time.monotonic()
    for name in args.models:
        for precision in ('fp64', 'fp32'):
            for threads in args.threads:
                stem = f'{name}-{precision}-t{threads}'
                for repeat in range(args.repeats):
                    for label in (('old', 'new') if repeat % 2 == 0 else ('new', 'old')):
                        result_path = output / f'{stem}-r{repeat}-{label}.json'
                        job = dict(stage=stages[label], assets=str(args.assets.resolve()), model=name, precision=precision,
                                   threads=threads, device=args.device, result=str(result_path))
                        result = launch(args.python, '_worker', job, result_path)
                        rows.append(dict(label=label, model=name, precision=precision, threads=threads,
                                         repeat=repeat, file=str(result_path), result=result))
                        write(output / 'progress.json', dict(rows=rows, tables=tables,
                              completed_workers=len(rows), expected_workers=len(args.models)*2*len(args.threads)*args.repeats*2,
                              elapsed_seconds=time.monotonic()-started))
                # Separate diagnostic processes cannot influence the cold/warm samples above.
                dumps = {}
                for label in ('old', 'new'):
                    probe = getattr(args, label+'_probe').resolve(strict=True)
                    report = output / f'{stem}-{label}-tables.json'
                    binary = report.with_suffix('.bin')
                    command = [str(probe), str(args.assets.resolve() / f'{name}.tmace'), str(binary), precision,
                               ','.join(map(str, fixtures['fixtures'][name]['present'])),
                               str(spline_tol(name, precision)), str(BUDGET), str(report)]
                    with report.with_suffix('.log').open('w') as stream:
                        subprocess.run(command, env=environment(threads), stdout=stream, stderr=subprocess.STDOUT, check=True)
                    table = json.loads(report.read_text())
                    libs = sorted({str(Path(path).resolve()) for path in table['mapped_libraries']})
                    if len(libs) > 1 or any('libgomp' not in Path(path).name for path in libs):
                        raise RuntimeError(f'table diagnostic mixed OpenMP runtimes: {libs}')
                    expected_threads = threads if label == 'new' else 1
                    if table['preparation_threads'] != expected_threads:
                        raise RuntimeError('table diagnostic thread mismatch')
                    tables.append(dict(label=label, model=name, precision=precision, threads=threads,
                                       sha256=sha(binary), probe_sha256=sha(probe), report=table))
                    dumps[label] = binary
                    if args.profiles:
                        profile = output / f'{stem}-{label}-profile.json'
                        job = dict(stage=stages[label], assets=str(args.assets.resolve()), model=name, precision=precision,
                                   threads=threads, device=args.device, result=str(profile), profile=True)
                        profiles.append(launch(args.python, '_worker', job, profile))
                table_differences.append(dict(model=name, precision=precision, threads=threads,
                    comparison=table_difference(dumps['old'], dumps['new'], precision)))
                for binary in dumps.values():
                    binary.unlink()  # retain digests/deltas, not gigabytes of transient coefficients
                write(output / 'progress.json', dict(rows=rows, tables=tables, table_differences=table_differences,
                                                     elapsed_seconds=time.monotonic()-started))
    comparisons = []
    for name in args.models:
        for precision in ('fp64', 'fp32'):
            hashes = {r['sha256'] for r in tables if r['model'] == name and r['precision'] == precision}
            thread_hashes = [{r['sha256'] for r in tables if (r['model'], r['precision'], r['label']) == (name, precision, label)}
                            for label in ('old', 'new')]
            for threads in args.threads:
                matching = [r for r in rows if (r['model'], r['precision'], r['threads']) == (name, precision, threads)]
                old = [r['result'] for r in matching if r['label'] == 'old']
                new = [r['result'] for r in matching if r['label'] == 'new']
                runtime_keys = ('python', 'platform', 'machine', 'cpu_model', 'cpu_affinity', 'packages',
                                'gpu', 'hip_runtime_version', 'hip_build_info', 'engine_threads', 'torch_threads')
                configurations = {json.dumps(dict(runtime={key: r['result']['provenance']['runtime'].get(key) for key in runtime_keys},
                                       cpu_isa=r['result']['runtime_after']['cpu_isa'],
                                       openmp=r['result']['runtime_after']['openmp'],
                                       host_blas=r['result']['runtime_after']['host_blas']), sort_keys=True) for r in matching}
                metrics = {}
                for field in ('setup_seconds', 'first_call_seconds', 'median_seconds'):
                    old_value = statistics.median(r['timing'][field] for r in old)
                    new_value = statistics.median(r['timing'][field] for r in new)
                    metrics[field] = dict(old=old_value, new=new_value, ratio=new_value / old_value)
                memory = {}
                for field in ('process_peak_rss_before_validation_bytes',):
                    old_value = statistics.median(r['memory'][field] for r in old)
                    new_value = statistics.median(r['memory'][field] for r in new)
                    memory[field] = dict(old=old_value, new=new_value, ratio=new_value/old_value)
                if args.device.startswith('hip'):
                    old_value = statistics.median(r['memory']['hip_owned_device']['peak_bytes'] for r in old)
                    new_value = statistics.median(r['memory']['hip_owned_device']['peak_bytes'] for r in new)
                    memory['hip_owned_peak_bytes'] = dict(old=old_value, new=new_value, ratio=new_value/old_value)
                import numpy as np
                left = dict(np.load(Path(next(r['file'] for r in matching if r['label'] == 'old')).with_suffix('.npz')))
                right = dict(np.load(Path(next(r['file'] for r in matching if r['label'] == 'new')).with_suffix('.npz')))
                if set(left) != set(right) or any(left[key].shape != right[key].shape for key in left):
                    raise RuntimeError('old/new result shape/key mismatch')
                output_deltas = {key: float(np.abs(left[key]-right[key]).max()) for key in left}
                for key in ('energy', 'cpu_exact_energy', 'cpu_spline_energy'):
                    output_deltas[key+'_per_atom'] = output_deltas.pop(key) / fixtures['fixtures'][name]['atoms']
                comparisons.append(dict(model=name, precision=precision, threads=threads, timing=metrics,
                    runtime_configuration_identical=len(configurations) == 1,
                    memory=memory, warm_regression_over_3_percent=metrics['median_seconds']['ratio'] > 1.03,
                    table_hashes_identical=len(hashes) == 1,
                    table_hashes_thread_invariant=all(len(hashes) == 1 for hashes in thread_hashes),
                    old_new_max_absolute_difference=output_deltas,
                    outputs_bitwise_identical=len({r['result']['snapshots']['output_sha256'] for r in matching}) == 1,
                    cpu_exact_bitwise_identical=len({r['result']['snapshots']['cpu_exact_sha256'] for r in matching}) == 1))
    passed = all(r['runtime_configuration_identical'] and r['table_hashes_thread_invariant'] and
                 r['cpu_exact_bitwise_identical'] for r in comparisons)
    write(output / 'summary.json', dict(passed=passed, acceptance_eligible=not args.smoke_identical,
          comparisons=comparisons, rows=rows, tables=tables,
          table_differences=table_differences,
          profiles=profiles, probes=probes, device=args.device, elapsed_seconds=time.monotonic()-started,
          created_utc=datetime.now(timezone.utc).isoformat(),
          helper_sha256=sha(__file__), scope='cold program load/graph setup; first call includes lazy tables; >=30 warm calls; no file-cache flushing',
          limitations='Host table hashes are standalone diagnostics, not live device readbacks. OMAT cluster_40 covers energy/forces, not stress; known broader trained failures remain out of this diagnostic scope. The controlled bench.suite 3% gate remains separate.'))
    if not passed:
        raise RuntimeError('runtime, within-compiler table determinism or CPU exact preservation failed; inspect summary.json')


def main():
    if len(sys.argv) == 3 and sys.argv[1] in ('_worker', '_prepare'):
        job = json.loads(Path(sys.argv[2]).read_text())
        try:
            result = worker(job) if sys.argv[1] == '_worker' else prepare_worker(job)
            write(job['result'], result)
            if result.get('status') == 'error':
                print(result.get('error'), result.get('accuracy'), file=sys.stderr)
                raise SystemExit(1)
        except Exception:
            write(job['result'], dict(status='error', traceback=traceback.format_exc()))
            raise
        return
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prepare = sub.add_parser('prepare')
    for name in ('root', 'extensions', 'checkpoint', 'output'):
        prepare.add_argument('--'+name, type=Path, required=True)
    prepare.add_argument('--checkpoint-sha256', required=True)
    prepare.add_argument('--python', default=sys.executable)
    build = sub.add_parser('build-probe')
    for name in ('root', 'build-dir', 'output'):
        build.add_argument('--'+name, type=Path, required=True)
    build.add_argument('--blas-library', action='append', default=[])
    build.add_argument('--link-arg', action='append', default=[])
    execute = sub.add_parser('run')
    for name in ('old-root', 'old-extensions', 'new-root', 'new-extensions', 'old-probe', 'new-probe', 'assets', 'output'):
        execute.add_argument('--'+name, type=Path, required=True)
    execute.add_argument('--python', default=sys.executable)
    execute.add_argument('--device', default='hip:0')
    execute.add_argument('--threads', type=int, nargs='+', default=[1, 4, 16])
    execute.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    execute.add_argument('--repeats', type=int, default=3)
    execute.add_argument('--profiles', action='store_true')
    execute.add_argument('--smoke-identical', action='store_true', help='test controller with identical builds; report cannot qualify acceptance')
    args = parser.parse_args()
    if args.action == 'prepare':
        args.output.mkdir(parents=True, exist_ok=False)
        staged = stage(args.root.resolve(), args.extensions.resolve(), args.output / 'stage')
        job = dict(stage=staged, checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=args.checkpoint_sha256,
                   assets=str(args.output.resolve()), result=str(args.output.resolve() / 'fixtures.json'))
        launch(args.python, '_prepare', job, args.output / 'fixtures.json')
    elif args.action == 'build-probe':
        build_probe(args)
    else:
        if args.repeats < 1 or any(n < 1 for n in args.threads) or not (args.device == 'cpu' or args.device.startswith('hip')):
            raise ValueError('positive repetitions/threads and cpu or hip device required')
        run(args)


if __name__ == '__main__':
    main()
