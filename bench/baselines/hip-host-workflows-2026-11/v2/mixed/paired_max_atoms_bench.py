#!/usr/bin/env python3
"""Read-only paired public compute(max_atoms=...) diagnostic; standard suite timing/oracles."""
import argparse,copy,json,sys
from pathlib import Path
SELF=Path(__file__).resolve()
ROOT=next(p for p in SELF.parents if (p/'bench/suite.py').is_file())
sys.path.insert(0,str(ROOT))
from bench import suite
ORIGINAL_WORKER=suite._worker
SUITE_HASH=suite._file_hash(Path(suite.__file__))
HELPER_HASH=suite._file_hash(SELF)
def worker(case):
    import numpy
    import torch
    from turbomace import TurboMACE
    original=TurboMACE.compute
    limit=case['diagnostic_max_atoms']
    def compute(model,*args,**kwargs):
        if model.is_hip:kwargs['max_atoms']=limit
        return original(model,*args,**kwargs)
    TurboMACE.compute=compute
    try:result=ORIGINAL_WORKER(case)
    finally:TurboMACE.compute=original
    result['provenance']['public_max_atoms_diagnostic']=dict(max_atoms=limit,helper_sha256=HELPER_HASH,bench_suite_sha256=SUITE_HASH,scope='Public argument A/B only; benchmark cases intentionally differ in max_atoms')
    return result
suite._worker=worker
suite.__file__=str(SELF)
if len(sys.argv)>1 and sys.argv[1]=='_worker':
    raise SystemExit(suite.main(sys.argv[1:]))
parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
if args.output.exists():parser.error('output must be new')
original=suite.load_config(ROOT/'build/hip-validation/15888420-main-2cf975b/baseline-config.json')
cases=[]
comparison=json.loads((ROOT/'build/hip-validation/15888420-candidate-v2/compare.json').read_text())
outliers={row['case_id'] for row in comparison['comparisons'] if row['status']=='regression'}
selected=[c for c in original['cases'] if c['scope']=='e2e' and c['batch']==128 and suite.case_id(c) in outliers]
assert selected
for base in selected:
    for round_index, limits in enumerate(((None,8192),(8192,None))):
        for limit in limits:
            case=copy.deepcopy(base);case['diagnostic_max_atoms']=limit
            case['name']=base['name']+f'-r{round_index}-'+('auto' if limit is None else 'explicit8192')
            cases.append(case)
config=dict(schema_version=suite.SCHEMA_VERSION,name='paired-public-max-atoms-diagnostic',cases=cases)
status=suite.run_suite(config,args.output,timeout=1200,require_all=True)
report=json.loads(args.output.read_text())
print('PAIRED_PUBLIC_ARGUMENT_DIAGNOSTIC',report['status'],len(report['results']),flush=True)
raise SystemExit(status)
