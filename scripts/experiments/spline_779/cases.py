"""Paired storage-only CUDA experiment for MP, MPA and OMAT. Run from checkout."""
import argparse,os,time,resource,json
from pathlib import Path
import numpy as np
import torch
from ase import Atoms, units
from ase.build import bulk
import turbomace
from turbomace.neighbors import build_graph
from turbomace.md import MD,NVE
from bench.ase_overhead import srtio3

def make(case):
    if case.startswith('si'):
        a=bulk('Si','diamond',a=5.43,cubic=True)*int(case[2:])
    elif case=='oxide':
        a=srtio3(16)
        a.numbers[a.numbers==38]=56
    elif case=='alloy':
        a=bulk('Cu','fcc',a=3.72,cubic=True)*6
        a.numbers[:]=np.resize([26,27,28,29],len(a))
    elif case=='cutoff':
        return Atoms('Si2',positions=[[0.,0.,0.],[5.999,0.,0.]],cell=[18]*3,pbc=True)
    else:
        a=bulk('Si','diamond',a=4.2,cubic=True)*4
    a.rattle(.02,seed=917)
    return a

def run(args,case):
    a=make(case)
    n=len(a)
    ref=args.precision=='exact'
    m=turbomace.load(args.model,device='cuda',precision='fp64' if ref else args.precision,radial='exact' if ref else 'spline')
    if case=='cutoff':
        a.positions[1,0]=m.r_max-.001
    g,*_=build_graph([a],m.r_max+.015,m.species_of)
    dg=m.device_graph(g,repeated=False)
    pos=a.positions.copy()
    def call(x):
        dg.positions=x
        return m.compute_graph(dg,forces=True,virial=True,node_energy=True)
    t=time.perf_counter()
    y={k:v.copy() for k,v in call(pos).items()}
    setup=time.perf_counter()-t
    rep=m.engine.memory_report()
    assert all(np.isfinite(v).all() for v in y.values())
    out=dict(n=n,case=case,tag=args.tag,edges=len(g.sender),setup_ms=setup*1000,device_used=rep['device_used'],workspace=rep['op_workspaces'])
    if args.dump:
        print(json.dumps(out),flush=True)
        return
    h=.0002 if case=='cutoff' else .002
    direction=np.zeros_like(pos)
    direction[1,0]=h
    fd=(call(pos-direction)['energy'].copy()-call(pos+direction)['energy'].copy())/(2*h)
    out['fd_error']=abs(float(fd[0])-float(y['forces'][1,0]))
    np.savez(f'{args.dest}/{args.tag}-{case}.npz',volume=a.get_volume(),**y,fd=fd)
    if not ref and case not in ('cutoff','compressed'):
        frames=pos+np.random.default_rng(83).uniform(-.003,.003,(70,n,3))
        times=[]
        for x in frames:
            t=time.perf_counter()
            call(x)
            times.append(1.e6*(time.perf_counter()-t))
        out.update(us=np.median(times[30:]),atoms_s=n*1e6/np.median(times[30:]),samples=times[30:])
    if case in ('si4','alloy'):
        masses=a.get_masses()[:,None]
        v=np.random.default_rng(66).normal(size=pos.shape)*np.sqrt(units.kB*300/masses)
        a.set_velocities(v-(v*masses).sum(axis=0)/masses.sum())
        for steps in (10,100):
            md=MD(m,ensemble=NVE(),timestep=.5,log_interval=5,seed=11,skin=.5)
            start=time.perf_counter()
            result=md.run(a.copy(),temperature=300,steps=steps)
            assert not result.failed and result.steps==steps
            cons=np.asarray(result.log['conserved'])/n
            out.update(md_us=1e6*(time.perf_counter()-start)/steps,range_ev_atom=float(np.ptp(cons)),drift=float(cons[-1]-cons[0]))
    out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(out),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('precision')
    p.add_argument('dest')
    p.add_argument('tag')
    p.add_argument('cases',nargs='+')
    p.add_argument('--dump',action='store_true')
    args=p.parse_args()
    for case in args.cases:
        run(args,case)
