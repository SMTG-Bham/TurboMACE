"""Force fine-tuning objectives compared on #805's second subset: total energy, centred energy, per-atom energy and
forces only, each plus the force MSE.

``python -m bench.centred_energy MODEL.tmace DATA_DIR [--device cuda] [--molecules ethanol malonaldehyde uracil]``

#805's protocol on rMD17 split 01 (``DATA_DIR`` as for ``bench.readout_ridge``): per molecule, train-file frames
[256, 320) fit, [320, 352) validate, test-file frames [128, 224) evaluate (original frame ids checked disjoint).
Fresh model per fit (MACE-OMAT-0 medium, exact radial, every weight trainable), Adam (fused on CUDA), eight training
frames per update drawn per seed and identical across objectives. Objectives, each plus the force-component MSE
(eV/Angstrom):

* ``total``: energy MSE (eV per molecule) against references shifted by the mean training residual of the initial
  model (static calibration, in float64 before casting);
* ``centred``: :func:`turbomace.training.centred_energy_mse` with ``population=64``;
* ``per_atom``: the ``total`` energy MSE divided by the atom count squared;
* ``forces``: no energy term.

Learning rates 3e-5, 1e-4, 3e-4; checkpoints after 40, 80, 160 updates; seeds 17, 29, 51. At each checkpoint the
energy offset is fitted to the training frames alone (:class:`turbomace.training.CompositionOffsets`, one
composition: the mean residual, float64) and applied to validation and test. Checkpoint and rate are chosen per
seed on validation energy MSE + force MSE. Reports, per objective, the median across seeds of the test energy and
force MAE (meV per molecule, meV/Angstrom per component). It also counts the matched cases where the best centred
validation score at 80 updates beats the best ``total`` score at 160.
"""

from __future__ import annotations

import argparse
import copy
import json
import os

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
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--json")
    a = p.parse_args(argv)
    seeds = a.seeds
    import torch

    from turbomace import load
    from turbomace.program import Program
    from turbomace.training import CompositionOffsets, TrainableProgram, centred_energy_mse

    dtype = getattr(torch, a.dtype)
    cuda = a.device.startswith("cuda")
    program = Program.load(a.model)
    model = load(program, radial="exact")
    base = TrainableProgram(program).to(device=a.device, dtype=dtype)
    rows = []
    for mol in a.molecules:
        trf, tre, trF, tid = _load(os.path.join(a.data, f"rmd17_{mol}_train_01.npz"), range(256, 320))
        vaf, vae, vaF, vid = _load(os.path.join(a.data, f"rmd17_{mol}_train_01.npz"), range(320, 352))
        tsf, tse, tsF, sid = _load(os.path.join(a.data, f"rmd17_{mol}_test_01.npz"), range(128, 224))
        assert not (set(tid) & set(vid) or set(tid) & set(sid) or set(vid) & set(sid)), "frames shared"
        train = _Batches(model, trf, tre, trF, a.device, dtype)
        val = _Batches(model, vaf, vae, vaF, a.device, dtype)
        test = _Batches(model, tsf, tse, tsF, a.device, dtype)
        n_atoms = len(trf[0])
        counts = np.ones((len(trf), 1)) * n_atoms
        pe0, _ = _predict(base, train, 0.0, len(trf))
        shift = float(np.mean(tre - pe0.double().cpu().numpy()))  # static calibration of the initial model
        out = {}
        envelope = {}
        for arm in ("total", "centred", "per_atom", "forces"):
            per_seed = []
            for seed in seeds:
                best = None
                best_at = {}
                for rate in RATES:
                    net = copy.deepcopy(base)
                    opt = torch.optim.Adam([w for w in net.weights.values()], lr=rate, fused=cuda)
                    rng = np.random.default_rng(seed)
                    order = [rng.choice(len(trf), 8, replace=False) for _ in range(CHECKPOINTS[-1])]
                    for step, idx in enumerate(order, 1):
                        args, e_ref, f_ref = train.take(idx)
                        e, f = net.energy_forces(*args)
                        loss = ((f - f_ref) ** 2).mean()
                        if arm == "centred":
                            loss = loss + centred_energy_mse(e, e_ref, population=len(trf))
                        elif arm == "total":
                            loss = loss + ((e - (e_ref - shift)) ** 2).mean()
                        elif arm == "per_atom":
                            loss = loss + ((e - (e_ref - shift)) ** 2).mean() / n_atoms ** 2
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        if step in CHECKPOINTS:
                            pe, _ = _predict(net, train, 0.0, len(trf))
                            offset = float(CompositionOffsets(counts, tre - pe.double().cpu().numpy())(
                                counts[:1])[0])
                            ve, vf = _predict(net, val, offset, len(vaf))
                            score = float(((ve.double().cpu().numpy() - vae) ** 2).mean()
                                          + ((vf.double().cpu().numpy() - vaF.reshape(-1, 3)) ** 2).mean())
                            best_at[step] = min(best_at.get(step, np.inf), score)
                            if best is None or score < best[0]:
                                te, tf = _predict(net, test, offset, len(tsf))
                                best = (score, rate, step,
                                        float(np.abs(te.double().cpu().numpy() - tse).mean() * 1e3),
                                        float(np.abs(tf.double().cpu().numpy() - tsF.reshape(-1, 3)).mean() * 1e3))
                per_seed.append(dict(seed=seed, rate=best[1], steps=best[2], energy_mae=best[3], force_mae=best[4],
                                     val_by_step={str(k): v for k, v in best_at.items()}))
                envelope[(arm, seed)] = best_at
            out[arm] = per_seed
            med = lambda k: float(np.median([s[k] for s in per_seed]))  # noqa: E731
            print(f"{mol} {arm}: {med('energy_mae'):.2f} / {med('force_mae'):.2f}, chosen "
                  f"{[(s['rate'], s['steps']) for s in per_seed]}", flush=True)
        wins = sum(envelope[("centred", s)][80] < envelope[("total", s)][160] for s in seeds)
        print(f"{mol}: centred at 80 updates beats total at 160 in {wins} of {len(seeds)} seeds", flush=True)
        rows.append(dict(molecule=mol, n_atoms=n_atoms, shift=shift, centred_80_beats_total_160=int(wins), **out))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, dtype=a.dtype, torch=torch.__version__, rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
