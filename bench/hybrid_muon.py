"""Force fine-tuning with Adam everywhere against Muon on the channel matrices plus Adam on the rest (#806).

``python -m bench.hybrid_muon MODEL.tmace DATA_DIR [--device cuda] [--molecules ethanol malonaldehyde uracil]``

#806's held-out protocol on rMD17 split 01 (``DATA_DIR`` as for ``bench.readout_ridge``): per molecule, train-file
frames [512, 576) fit, [576, 608) validate, test-file frames [384, 480) evaluate (original frame ids checked
disjoint). Each update takes eight training frames, drawn per seed and identical in both arms; the loss is the
centred energy MSE (the batch's energy residuals minus their mean, eV per molecule: #805's loss for one
composition) plus the force-component MSE (eV/Angstrom), from identical initial weights. At each checkpoint the
energy offset is calibrated on the training frames (their mean residual, in float64) and applied to validation and
test. Learning rates 3e-5, 1e-4, 3e-4; checkpoints after 40, 80 and 160 updates; seeds 17, 29, 51; the
checkpoint and rate are chosen per seed on validation energy MSE + force MSE. Adam is ``torch.optim.Adam`` (fused on
CUDA); the hybrid is :func:`turbomace.optim.hybrid_optimizer` with the molecule's elements. Reports the median
across seeds of the test MAE (meV per molecule, meV/Angstrom per component) and of the training time of 160 updates.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np

KCAL = 0.0433641153087705
RATES = [3e-5, 1e-4, 3e-4]
CHECKPOINTS = [40, 80, 160]
SEEDS = [17, 29, 51]


def _load(path, rows):
    from ase import Atoms

    d = np.load(path)
    z = d["nuclear_charges"].astype(int)
    return ([Atoms(numbers=z, positions=d["coords"][i]) for i in rows], d["energies"][rows] * KCAL,
            d["forces"][rows] * KCAL, d["old_indices"][rows])


class _Batches:
    """Graph tensors of a frame set, built once; ``take(idx)`` concatenates the chosen frames."""

    def __init__(self, model, frames, energies, forces, device, dtype):
        import torch

        from turbomace.neighbors import build_graph

        self.items = []
        for a, e, f in zip(frames, energies, forces):
            g, _, _ = build_graph([a], model.r_max, model.species_of)
            t = lambda x, dt=dtype: torch.as_tensor(np.asarray(x), dtype=dt, device=device)  # noqa: E731
            self.items.append((t(g.positions), t(g.species, torch.long), t(g.sender, torch.long),
                               t(g.receiver, torch.long), t(g.shifts), float(e), t(f)))
        self.device, self.dtype = device, dtype

    def take(self, idx):
        import torch

        pos, spc, snd, rcv, sh, sys_, e, f = [], [], [], [], [], [], [], []
        off = 0
        for s, i in enumerate(idx):
            p, z, a, b, h, en, fr = self.items[i]
            pos.append(p)
            spc.append(z)
            snd.append(a + off)
            rcv.append(b + off)
            sh.append(h)
            sys_.append(torch.full((len(p),), s, dtype=torch.long, device=self.device))
            e.append(en)
            f.append(fr)
            off += len(p)
        return ((torch.cat(pos), torch.cat(spc), torch.cat(sys_), torch.cat(snd), torch.cat(rcv), torch.cat(sh),
                 len(idx)), torch.tensor(e, dtype=self.dtype, device=self.device), torch.cat(f))


def _predict(net, data, offset, n):
    import torch

    es, fs = [], []
    for start in range(0, n, 16):
        args, _, _ = data.take(range(start, min(n, start + 16)))
        e, f = net.energy_forces(*args, create_graph=False)
        es.append(e.detach().double() + offset)  # the offset added in float64
        fs.append(f.detach())
    return torch.cat(es), torch.cat(fs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--molecules", nargs="+", default=["ethanol", "malonaldehyde", "uracil"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch

    from turbomace import load
    from turbomace.optim import hybrid_optimizer
    from turbomace.program import Program
    from turbomace.training import TrainableProgram

    dtype = getattr(torch, a.dtype)
    cuda = a.device.startswith("cuda")
    program = Program.load(a.model)
    model = load(program, radial="exact")
    base = TrainableProgram(program).to(device=a.device, dtype=dtype)
    rows = []
    for mol in a.molecules:
        trf, tre, trF, tid = _load(os.path.join(a.data, f"rmd17_{mol}_train_01.npz"), range(512, 576))
        vaf, vae, vaF, vid = _load(os.path.join(a.data, f"rmd17_{mol}_train_01.npz"), range(576, 608))
        tsf, tse, tsF, sid = _load(os.path.join(a.data, f"rmd17_{mol}_test_01.npz"), range(384, 480))
        assert not (set(tid) & set(vid) or set(tid) & set(sid) or set(vid) & set(sid)), "frames shared"
        train = _Batches(model, trf, tre, trF, a.device, dtype)
        val = _Batches(model, vaf, vae, vaF, a.device, dtype)
        test = _Batches(model, tsf, tse, tsF, a.device, dtype)
        elements = sorted({int(z) for z in trf[0].numbers})
        out = {}
        for arm in ("adam", "hybrid"):
            per_seed = []
            for seed in SEEDS:
                best = None
                times = []
                for rate in RATES:
                    net = copy.deepcopy(base)
                    if arm == "adam":
                        opt = torch.optim.Adam([w for w in net.weights.values()], lr=rate, fused=cuda)
                    else:
                        opt = hybrid_optimizer(net, lr=rate, elements=elements, adam_kwargs=dict(fused=cuda))
                    rng = np.random.default_rng(seed)
                    order = [rng.choice(len(trf), 8, replace=False) for _ in range(CHECKPOINTS[-1])]
                    elapsed = 0.0
                    for step, idx in enumerate(order, 1):
                        if cuda:
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        args, e_ref, f_ref = train.take(idx)
                        e, f = net.energy_forces(*args)
                        r = e - e_ref
                        loss = ((r - r.mean()) ** 2).mean() + ((f - f_ref) ** 2).mean()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        if cuda:
                            torch.cuda.synchronize()
                        elapsed += time.perf_counter() - t0
                        if step in CHECKPOINTS:
                            pe, _ = _predict(net, train, 0.0, len(trf))
                            offset = float(np.mean(tre - pe.double().cpu().numpy()))
                            ve, vf = _predict(net, val, offset, len(vaf))
                            score = float(((ve.double().cpu().numpy() - vae) ** 2).mean()
                                          + ((vf.double().cpu().numpy() - vaF.reshape(-1, 3)) ** 2).mean())
                            if best is None or score < best[0]:
                                te, tf = _predict(net, test, offset, len(tsf))
                                best = (score, rate, step,
                                        float(np.abs(te.double().cpu().numpy() - tse).mean() * 1e3),
                                        float(np.abs(tf.double().cpu().numpy() - tsF.reshape(-1, 3)).mean() * 1e3))
                    times.append(elapsed)
                per_seed.append(dict(seed=seed, rate=best[1], steps=best[2], energy_mae=best[3], force_mae=best[4],
                                     seconds_160=float(np.median(times))))
            out[arm] = per_seed
            med = lambda k: float(np.median([s[k] for s in per_seed]))  # noqa: E731
            print(f"{mol} {arm}: {med('energy_mae'):.2f} / {med('force_mae'):.2f}, 160 updates "
                  f"{med('seconds_160'):.3f} s, chosen {[(s['rate'], s['steps']) for s in per_seed]}", flush=True)
        rows.append(dict(molecule=mol, elements=elements, **out))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, dtype=a.dtype, torch=torch.__version__, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
