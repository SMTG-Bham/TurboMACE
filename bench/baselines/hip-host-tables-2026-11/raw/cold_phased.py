#!/usr/bin/env python3
"""Run old cold_ab workers now, then reuse them with its unchanged new controller.

This is a blocked old-then-new schedule, not an alternating AB/BA measurement.
The original raw old workers are retained and hash-verified before reuse.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

import cold_ab as helper


ENVIRONMENT_KEYS = (
    'ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES',
    'HSA_OVERRIDE_GFX_VERSION', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_DYNAMIC',
    'OMP_PROC_BIND', 'OMP_PLACES', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'LD_LIBRARY_PATH', 'LD_PRELOAD',
    'PYTHONPATH',
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def environment(threads):
    env = helper.environment(threads)
    return {key: env.get(key) for key in ENVIRONMENT_KEYS}


def extensions(stage):
    return {name: row['sha256'] for name, row in stage['extensions'].items()}


def old(args):
    if args.repeats < 1 or any(n < 1 for n in args.threads):
        raise ValueError('positive repetitions and threads required')
    if max(args.threads) > len(os.sched_getaffinity(0)):
        raise RuntimeError('requested threads exceed allocated affinity')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    staged = helper.stage(args.root.resolve(), args.extensions.resolve(), output / 'stage')
    assets = args.assets.resolve(strict=True)
    manifest = dict(schema_version=1, phase='old', status='running', created_utc=utc(),
                    helper_sha256=helper.sha(helper.__file__), adapter_sha256=helper.sha(__file__),
                    stage=staged, assets=str(assets), fixtures_sha256=helper.sha(assets / 'fixtures.json'),
                    python=str(Path(args.python).resolve()), device=args.device,
                    models=args.models, threads=args.threads, repeats=args.repeats,
                    affinity=sorted(os.sched_getaffinity(0)),
                    order='all old cold workers precede all new cold workers; not AB/BA', workers={})
    helper.write(output / 'old-cache.json', manifest)
    for name in args.models:
        for precision in ('fp64', 'fp32'):
            for threads in args.threads:
                for repeat in range(args.repeats):
                    result_path = output / f'{name}-{precision}-t{threads}-r{repeat}-old.json'
                    job = dict(stage=staged, assets=str(assets), model=name, precision=precision,
                               threads=threads, device=args.device, result=str(result_path))
                    result = helper.launch(args.python, '_worker', job, result_path)
                    if result.get('status') != 'success' or not result['accuracy']['passed']:
                        raise RuntimeError(f'old worker failed acceptance: {result_path}')
                    manifest['workers'][result_path.name] = dict(
                        file=str(result_path), environment=environment(threads), completed_utc=utc(),
                        hashes={suffix: helper.sha(result_path.with_suffix(suffix))
                                for suffix in ('.json', '.job.json', '.log', '.npz')})
                    helper.write(output / 'old-cache.json', manifest)
    manifest.update(status='complete', completed_utc=utc())
    helper.write(output / 'old-cache.json', manifest)


def resume(cache_path, arguments):
    cache_path = cache_path.resolve(strict=True)
    cache = json.loads(cache_path.read_text())
    if cache['status'] != 'complete' or cache['helper_sha256'] != helper.sha(helper.__file__):
        raise RuntimeError('old cache incomplete or worker helper changed')
    if cache['adapter_sha256'] != helper.sha(__file__):
        raise RuntimeError('phased adapter changed after old measurements')
    original_launch = helper.launch
    used = set()

    def launch(python, action, job, output):
        if action != '_worker' or job.get('profile') or not output.name.endswith('-old.json'):
            return original_launch(python, action, job, output)
        row = cache['workers'][output.name]
        source = Path(row['file'])
        if str(Path(python).resolve()) != cache['python']:
            raise RuntimeError('Python executable changed')
        if job['stage']['source'] != cache['stage']['source'] or extensions(job['stage']) != extensions(cache['stage']):
            raise RuntimeError('cached old source or extensions differ from requested old stage')
        if job['device'] != cache['device'] or environment(job['threads']) != row['environment']:
            raise RuntimeError('cached old device or recorded runtime environment differs')
        if sorted(os.sched_getaffinity(0)) != cache['affinity']:
            raise RuntimeError('CPU affinity changed between old and new phases')
        assets = Path(job['assets'])
        if helper.sha(assets / 'fixtures.json') != cache['fixtures_sha256']:
            raise RuntimeError('fixture manifest changed between phases')
        previous_job = json.loads(source.with_suffix('.job.json').read_text())
        for key in ('model', 'precision', 'threads', 'device'):
            if previous_job[key] != job[key]:
                raise RuntimeError(f'cached job differs: {key}')
        for suffix, digest in row['hashes'].items():
            original = source.with_suffix(suffix)
            if helper.sha(original) != digest:
                raise RuntimeError(f'cached raw worker artifact changed: {original}')
            destination = output.with_suffix(suffix)
            if destination.exists():
                raise RuntimeError(f'refusing to overwrite: {destination}')
            shutil.copy2(original, destination)
        helper.write(output.with_suffix('.reused.json'), dict(
            original=str(source), original_completed_utc=row['completed_utc'],
            reused_utc=utc(), hashes=row['hashes'], executed_again=False))
        used.add(output.name)
        return json.loads(output.read_text())

    helper.launch = launch
    sys.argv = [str(Path(helper.__file__).resolve()), 'run', *arguments]
    # The existing controller still runs new workers, both table probes, all
    # optional profiles, exact compatibility checks and its result comparisons.
    helper.main()
    if used != set(cache['workers']):
        raise RuntimeError('resume did not use the exact complete old-worker matrix')
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', type=Path, required=True)
    output_args, _ = parser.parse_known_args(arguments)
    summary_path = output_args.output.resolve() / 'summary.json'
    summary = json.loads(summary_path.read_text())
    summary['measurement_order'] = cache['order']
    summary['old_phase'] = dict(cache=str(cache_path), cache_sha256=helper.sha(cache_path),
                                created_utc=cache['created_utc'], completed_utc=cache['completed_utc'],
                                reused_workers=len(used), adapter_sha256=helper.sha(__file__))
    summary['limitations'] += ' Cold timings used a blocked old-then-new schedule; temporal drift is not controlled by AB/BA pairing.'
    helper.write(summary_path, summary)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'resume':
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--old-cache', type=Path, required=True)
        args, rest = parser.parse_known_args(sys.argv[2:])
        resume(args.old_cache, rest)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['old'])
    for name in ('root', 'extensions', 'assets', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--device', default='hip:0')
    parser.add_argument('--models', nargs='+', choices=helper.MODELS, default=list(helper.MODELS))
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 4, 16])
    parser.add_argument('--repeats', type=int, default=3)
    old(parser.parse_args())


if __name__ == '__main__':
    main()
