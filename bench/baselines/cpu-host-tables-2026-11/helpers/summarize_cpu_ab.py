import hashlib,json,statistics
from pathlib import Path
ROOT=Path('/mnt/d/TurboMACE/wt/amd-host-tables')
OUT=ROOT/'build/host-tables/cpu-ab'
reports={phase:json.loads((OUT/(phase+'.json')).read_text()) for phase in ('baseline','candidate')}
comparison=json.loads((OUT/'compare.json').read_text())
summary={'status':comparison['status'],'cases':[]}
for before,after in zip(reports['baseline']['results'],reports['candidate']['results']):
    assert before['case_id']==after['case_id']
    row={'name':before['case']['name'],'precision':before['case']['precision'],'radial':before['case']['radial']}
    change=next(item for item in comparison['comparisons'] if item['case_id']==before['case_id'])
    row['change_fraction']=change['change_fraction']
    snapshots=[]
    for phase,record in (('baseline',before),('candidate',after)):
        cold=[json.loads(path.read_text()) for path in OUT.glob(phase+'-cold-*.json')]
        cold=[item for item in cold if item['case']['name']==row['name']]
        assert len(cold)==5
        snapshots.extend(item['output_sha256'] for item in cold)
        profile=[json.loads(path.read_text()) for path in OUT.glob(phase+'-profile-*.json')]
        profile=[item for item in profile if item['case']['name']==row['name']]
        assert len(profile)==1 and profile[0]['measured_calls']==30
        snapshots.append(profile[0]['output_sha256'])
        cold_stats={}
        for key in ('checkpoint_and_export_seconds','model_load_seconds','first_call_seconds'):
            values=[item[key] for item in cold]
            median=statistics.median(values)
            cold_stats[key]={'median':median,'mad':statistics.median(abs(x-median) for x in values),'samples':values}
        row[phase]={'timing':record['timing'],'peak_rss_before_validation_bytes':record['memory']['process_peak_rss_before_validation_bytes'],
                    'peak_rss_bytes':record['memory']['process_peak_rss_bytes'],'accuracy':record['accuracy'],
                    'cold':cold_stats,'engine_memory':profile[0]['memory_report']}
    row['cross_build_and_fresh_process_output_identity']=len(set(snapshots))==1
    assert row['cross_build_and_fresh_process_output_identity']
    summary['cases'].append(row)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for row in summary['cases']:
    a,b=row['baseline'],row['candidate']
    print(row['name'],f"{a['timing']['median_seconds']*1000:.4f} -> {b['timing']['median_seconds']*1000:.4f} ms",
          f"{100*row['change_fraction']:+.3f}%",f"{b['timing']['atoms_per_second']:.0f} atoms/s",
          f"RSS {a['peak_rss_before_validation_bytes']/2**20:.2f} -> {b['peak_rss_before_validation_bytes']/2**20:.2f} MiB",
          f"MAD {100*a['timing']['mad_seconds']/a['timing']['median_seconds']:.2f}/{100*b['timing']['mad_seconds']/b['timing']['median_seconds']:.2f}%",
          f"load {a['cold']['model_load_seconds']['median']*1000:.3f}/{b['cold']['model_load_seconds']['median']*1000:.3f} ms",
          f"cold {a['cold']['first_call_seconds']['median']*1000:.3f}/{b['cold']['first_call_seconds']['median']*1000:.3f} ms")
print('CPU_AB_SUMMARY_VERIFIED')
