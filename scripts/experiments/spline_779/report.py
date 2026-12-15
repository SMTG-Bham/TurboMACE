"""Compare all retained packing measurements with uncompressed fp32 and exact-radial fp64."""
from pathlib import Path
import argparse,json
import numpy as np

def read(directory, name):
    return {r['case']:r for r in map(json.loads,(directory/(name+'.jsonl')).read_text().splitlines())}

def errors(directory, case, candidate, reference):
    with np.load(directory/f'{candidate}-{case}.npz') as data, np.load(directory/f'{reference}-{case}.npz') as ref:
        n=len(data['forces'])
        result=[float(np.max(abs(data[k]-ref[k])))/scale for k,scale in
                [('energy',n),('node_energy',1),('forces',1),('dE_dstrain',float(data['volume'])),('fd',1)]]
        assert np.all(np.isfinite(result))
        return result

def report(d):
    for name in ['mpa0','mp0_medium','omat']:
        exact=name+'-exact'
        if not (d/(exact+'.jsonl')).exists():
            continue
        for f in sorted(d.glob(name+'-*.jsonl')):
            tag=f.stem
            mode=tag.split('-')[1]
            if mode=='exact':
                continue
            base=name+'-'+mode+'-0a'
            for case,r in read(d,tag).items():
                full=read(d,base)[case]
                info=dict(model=name,mode=mode,tag=tag,case=case,
                          delta_full=errors(d,case,tag,base),delta_exact=errors(d,case,tag,exact),
                          delta_fp32=errors(d,case,tag,name+'-fp32-0a'),fd=r['fd_error'],
                          device_mib=r['device_used']/2**20,peak_rss_mib=r['peak_rss_kib']/1024,
                          setup_ms=r['setup_ms'],us=r.get('us'),md_us=r.get('md_us'),
                          drift=r.get('drift'),nve_range=r.get('range_ev_atom'))
                if 'us' in r:
                    info['percent']=100*(r['us']/full['us']-1)
                print(json.dumps(info))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    report(p.parse_args().directory)
