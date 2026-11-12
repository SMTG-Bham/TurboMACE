import json,os
from pathlib import Path
R=Path('/work/e05/e05/ogs353/turbomace-hip-20261111/checkpoint-213'); rows=[]
for case in sorted(Path(os.environ.get('TM_ROOMY_TRACE_DIR',str(R/'roomy-traces-r3'))).iterdir()):
 p=case/'result/roomy.json'
 if not p.exists(): continue
 report=json.loads(p.read_text()); events=[json.loads(x) for x in (case/'alloc.jsonl').read_text().splitlines() if x]; phases={x['name']:i for i,x in enumerate(events) if x['event']=='phase'}
 for item in report['passes']:
  stem=item['label']+'/'+item['phase']; start=phases[stem+'/before-compute']; stop=phases[stem+'/after-compute']; base=events[start]['free_bytes']; middle=events[start+1:stop]; arena=item['arena_bytes']; candidates=[i for i,x in enumerate(middle) if x['event']=='malloc' and x['requested_bytes']==arena and x['rc']==0]; assert candidates,(case,stem,arena)
  index=candidates[0]; values=[base,events[stop]['free_bytes']]; prefix_values=[base,middle[index]['free_before']]
  for i,x in enumerate(middle):
   if x['event'] in ('malloc','free'):
    assert x['info_before_rc']==x['info_after_rc']==0,x; values.extend([x['free_before'],x['free_after']]);
    if i<index: prefix_values.extend([x['free_before'],x['free_after']])
  prefix=max(0,base-min(prefix_values)); peak=max(0,base-min(values)); row={'case':case.name,'atoms':report['atoms'],'label':item['label'],'phase':item['phase'],'arena_bytes':arena,'pre_arena_observed_peak_bytes':prefix,'full_observed_peak_bytes':peak,'conservative_non_arena_bound_bytes':max(prefix,peak-arena,0),'initial_free_bytes':base,'first_arena_malloc':middle[index],'malloc_count':sum(x['event']=='malloc' for x in middle),'tracer_scope':'hipMalloc/hipFree with hipMemGetInfo around calls; phase endpoint snapshots; diagnostic only'}; rows.append(row)
summary={'rows':rows,'cases':len({r['case'] for r in rows}),'purpose':'Roomy diagnostics only; no pressure target is authorized by this summary alone.'}; (R/'roomy-trace-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for r in rows: print(r['case'],r['atoms'],r['label'],r['phase'],'A',r['arena_bytes'],'P',r['pre_arena_observed_peak_bytes'],'PEAK',r['full_observed_peak_bytes'],'BOUND',r['conservative_non_arena_bound_bytes'])
