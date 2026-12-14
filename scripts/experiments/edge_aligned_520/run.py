"""All-path edge-aligned convolution on exported MP-0 and MPA-0. Research only."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk

import turbomace
from turbomace.neighbors import build_graph
from turbomace.program import Program
from turbomace.reference.executor import ReferenceExecutor


def harmonics(n):
    """TurboMACE real solid harmonics through degree 3, component normalization."""
    x, y, z = n.unbind(-1)
    a, b, c = x*x, y*y, z*z
    return torch.stack((
        torch.ones_like(x), math.sqrt(3)*x, math.sqrt(3)*y, math.sqrt(3)*z,
        math.sqrt(15)*x*z, math.sqrt(15)*x*y, math.sqrt(5)/2*(2*b-a-c),
        math.sqrt(15)*y*z, math.sqrt(15)/2*(c-a),
        math.sqrt(35/8)*x*(3*c-a), math.sqrt(105)*x*y*z,
        math.sqrt(42)/4*x*(4*b-a-c), math.sqrt(7)/2*y*(2*b-3*a-3*c),
        math.sqrt(42)/4*z*(4*b-a-c), math.sqrt(105)/2*y*(c-a),
        math.sqrt(35/8)*z*(c-3*a)), -1)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def frames(n, axes, twist):
    # The least-aligned Cartesian axis always gives a well-conditioned tangent.
    t = axes[n.abs().argmin(-1)]
    u = unit(torch.linalg.cross(n, t))
    v = torch.linalg.cross(u, n)
    if twist:
        c, s = math.cos(twist), math.sin(twist)
        u, v = c*u-s*v, s*u+c*v
    return torch.stack((u, n, v), dim=1)


def directional(n, t):
    # Exact polynomial identity for solid harmonics of degree <= 3.
    # The odd part has a linear and a cubic term. Subtract its pure cubic.
    diff = (harmonics(n+t) - harmonics(n-t))*0.5
    return torch.cat([diff[..., :9], diff[..., 9:]-harmonics(t)[..., 9:]], -1)


def plans(ref, op):
    assert op.attrs['sh_lmax'] == 3
    assert [x[1] for x in op.attrs['irreps_in']] == [0, 1]
    plans = []
    for k, ins in enumerate(op.attrs['instructions']):
        ib, ob = ins['in_block'], ins['out_block']
        channels, ell, _ = op.attrs['irreps_out'][ob]
        assert channels == op.attrs['irreps_in'][ib][0] == 128
        assert ob == k
        idx = ref.T[op.params[f'cg_idx{k}']].long().cpu().numpy()
        val = ref.t(op.params[f'cg_val{k}']).cpu().numpy()
        # The only surviving harmonic at local +y is m=0.
        polar = [(int(i)-ell, int(j)-ib, float(v)*math.sqrt(2*ins['sh_l']+1))
                 for (i,j,h),v in zip(idx,val) if h == ins['sh_l']]
        assert all(i == j for i,j,_ in polar)
        weights = {i:v for i,j,v in polar}
        assert len(weights) == len(polar) == 1 + 2*min(ell,ib)
        assert math.isclose(weights.get(-1,0),weights.get(1,0),rel_tol=1e-6), weights
        plans.append((ib,ell,ins['w_off'],weights[0],weights.get(1),len(val)))
    assert len(plans) == len(op.attrs['irreps_out']) == 10
    return plans


def aligned(n, h, radial, snd, rcv, paths, axes, twist=0.0):
    frame = frames(n, axes, twist)
    edge = torch.bmm(frame, h[1][snd])
    scalar = h[0][snd]
    y = harmonics(n)
    dy = directional(n[:,None], frame[:,[0,2]])
    # The two transverse columns are normalized derivatives at the pole.
    # Share the rotated transverse feature across different radial paths.
    para, perp, zero = {}, {}, {}
    messages = []
    for ib,ell,off,alpha,beta,_ in paths:
        span = slice(ell**2,(ell+1)**2)
        if ell not in zero:
            zero[ell] = y[:,span,None]/math.sqrt(2*ell+1)
        if (ib,ell) not in para:
            para[ib,ell] = zero[ell]*(scalar if not ib else edge[:,1:2])
        msg = alpha*para[ib,ell]
        if beta is not None:
            if ell not in perp:
                col = dy[:,:,span].transpose(1,2)/math.sqrt(ell*(ell+1)*(2*ell+1)/2)
                perp[ell] = torch.bmm(col, edge[:,[0,2]])
            msg = msg + beta*perp[ell]
        msg = msg*radial[:,None,off:off+128]
        out = msg.new_zeros(len(h[0]),2*ell+1,128)
        messages.append(out.index_add(0,rcv,msg))
    return messages


def graph(program, size, device, special):
    a = bulk('Si','diamond',a=5.43,cubic=True)*size
    if special == 'rattle':
        a.rattle(0.03,seed=5)
    elif special == 'alloy':
        a[0].symbol = 'C'
        a.rattle(0.04,seed=7)
    symbols = program.meta['atomic_numbers']
    graph, *_ = build_graph([a], 6., lambda zs: np.asarray([symbols.index(z) for z in zs],np.int32))
    snd,rcv,species = [torch.as_tensor(t,device=device,dtype=torch.long) for t in
                       [graph.sender,graph.receiver,graph.species]]
    pos = torch.as_tensor(a.positions,device=device)
    vec = pos[rcv]-pos[snd]+torch.as_tensor(graph.shifts,device=device).reshape(-1,3)
    return vec,dict(snd=snd,rcv=rcv,species=species,N=len(a))


def setup(ref, vec, kw):
    values = {'r':vec.norm(dim=-1),'Y':harmonics(unit(vec))}
    for op in ref.p.ops:
        if op.op=='conv' and op.output=='conv1':
            return op, values[op.inputs[0]], radial_op, values['R']
        if op.op == 'zbl':
            continue
        if op.op == 'radial':
            radial_op = op
        values[op.output] = getattr(ref,'op_'+op.op)(op,values,**kw)
    raise ValueError('missing conv1')


def test(path, size, special, dtype, device, timed):
    ref = ReferenceExecutor(Program.load(str(path)),dtype=dtype,device=device)
    vec,kw = graph(ref.p,size,device,special)
    vec = vec.to(dtype)
    with torch.no_grad():
        op, h, radial_op, weights = setup(ref,vec,kw)
    paths = plans(ref, op)
    axes = torch.eye(3,dtype=dtype,device=device)
    h = [v.detach().requires_grad_() for v in h]
    vec.requires_grad_()
    weights.requires_grad_()
    seed = [torch.randn((kw['N'],2*l+1,c),device=device,dtype=dtype)
            for c,l,_ in op.attrs['irreps_out']]

    def run(mode, radial=False, twist=0.):
        n = unit(vec)
        r = ref.op_radial(radial_op, {'r':vec.norm(dim=-1)}, **kw) if radial else weights
        if mode == 'direct':
            v = {op.inputs[0]:h,'R':r,'Y':harmonics(n)}
            out = ref.op_conv(op,v,**kw)
        else:
            out = aligned(n,h,r,kw['snd'],kw['rcv'],paths,axes,twist)
        grad = torch.autograd.grad(out,[*h,r,vec],grad_outputs=seed)
        return [torch.cat(out,dim=1).detach(),*grad]

    def error(a,b):
        diff = a-b
        return dict(max=float(diff.abs().max()),rel=float(diff.norm()/a.norm().clamp_min(1e-30)))

    report = dict(model=path.stem,N=kw['N'],E=len(vec),case=special,dtype=str(dtype),
                  paths=paths,direct_terms=sum(p[-1] for p in paths),
                  polar_terms=sum(1+2*int(p[4] is not None) for p in paths))
    for radial in [False,True]:
        target = run('direct',radial)
        for angle in [0.,0.713]:
            got = run('aligned',radial,angle)
            errors = {k:error(x,y) for k,x,y in zip(('out','ds','dv','dR','dvec'),target,got)}
            report[f'radial{int(radial)}-angle{angle}'] = errors
            if max(q['rel'] for q in errors.values()) > (1e-9 if dtype==torch.float64 else 1e-4):
                print(json.dumps(report),flush=True)
                raise ArithmeticError('reference mismatch')
    if timed:
        timings=[]
        for mode in ('direct','aligned','aligned','direct'):
            for _ in range(32):
                run(mode)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(51)]
            start = time.perf_counter_ns()
            for event in starts[:-1]:
                event.record()
                run(mode)
            starts[-1].record()
            torch.cuda.synchronize()
            us = (time.perf_counter_ns()-start)/50e3
            samples = [a.elapsed_time(b)*1e3 for a,b in zip(starts,starts[1:])]
            timings.append(dict(mode=mode,wall_us=us,atom_s=kw['N']*1e6/us,
                                median_us=statistics.median(samples),event_us=samples,
                                peak_bytes=torch.cuda.max_memory_allocated(),
                                incremental_bytes=torch.cuda.max_memory_allocated()-before))
        report['timing']=timings
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',type=Path,nargs='+')
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args()
    torch.manual_seed(520)
    print(json.dumps(dict(binary=turbomace._core.__file__,torch=torch.__version__,
                          device='cpu' if args.cpu else torch.cuda.get_device_name())),flush=True)
    for model in args.models:
        if args.cpu:
            test(model,1,'rattle',torch.float64,'cpu',False)
        else:
            for dtype in (torch.float64, torch.float32):
                for size,special in [(1,'ideal'),(2,'alloy'),(2,'rattle'),(4,'rattle')]:
                    test(model,size,special,dtype,'cuda',special=='rattle')
