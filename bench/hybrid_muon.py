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
import itertools
import json
import math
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


def _backward(net, shift, args, e_ref, f_ref):
    def objective(e, f):
        r = e - e_ref
        return ((r - r.mean()) ** 2).mean() + ((f - f_ref) ** 2).mean()

    if shift is not None:
        shift.backward(objective, *args)
    else:
        objective(*net.energy_forces(*args)).backward()


def _lr_factor(step, steps, warmup):
    if warmup is None:
        return 1.
    if step <= warmup:
        return step / warmup
    # Count the last update too. The rate reaches zero immediately after it.
    return .5 * (1. + math.cos(math.pi * (step - warmup) / (steps + 1 - warmup)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--molecules", nargs="+", default=["ethanol", "malonaldehyde", "uracil"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--arms", choices=["adam", "hybrid", "channels", "radial", "rms", "soap"],
                   nargs="+", default=["adam", "hybrid"])
    p.add_argument("--gradients", nargs="+", choices=["exact", "one-shift"], default=["exact"],
                   help="compare exact and estimated force gradients for each optimizer")
    p.add_argument("--shift-step", type=float, default=.01, help="target OneShift displacement in Angstrom")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="independent training seeds")
    p.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS,
                   help="increasing validation steps, ending at the update budget")
    p.add_argument("--rates", type=float, nargs="+", default=RATES)
    p.add_argument("--soap-rates", type=float, nargs="+", default=[1.e-5, 3.e-5, 1.e-4])
    p.add_argument("--frequency", type=int, default=10, help="SOAP basis refresh period")
    p.add_argument("--max-matrix-dim", type=int)
    p.add_argument("--channel-fan-in", action="store_true")
    p.add_argument("--warmup", type=int, help="linear warm-up steps followed by cosine decay, default constant")
    p.add_argument("--json")
    a = p.parse_args(argv)
    if not 0 < a.shift_step < math.inf or len(set(a.gradients)) != len(a.gradients):
        p.error("provide a finite positive shift step and each gradient method only once")
    if sorted(set(a.checkpoints)) != a.checkpoints or a.checkpoints[0] < 1:
        p.error("checkpoints must be positive and strictly increasing")
    if len(set(a.seeds)) != len(a.seeds) or any(not 0 <= s < 2 ** 64 for s in a.seeds):
        p.error("seeds must be distinct unsigned 64-bit integers")
    updates = a.checkpoints[-1]
    if a.warmup is not None and not 0 < a.warmup < updates:
        p.error("warm-up must be positive and shorter than the fit")
    if (a.frequency < 1 or a.max_matrix_dim is not None and a.max_matrix_dim < 1
            or any(not 0 < lr < math.inf for lr in a.rates + a.soap_rates)):
        p.error("provide finite positive learning rates, frequency and dimension")
    if len(a.arms) != len(set(a.arms)):
        p.error("provide each arm only once")
    import torch

    from turbomace import load
    from bench.materials_transfer import _channel_scales, _optimizer, _step, _storage
    from turbomace.program import Program
    from turbomace.training import OneShift, TrainableProgram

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
        if len(set(tid) | set(vid) | set(sid)) != len(tid) + len(vid) + len(sid):
            raise ValueError(f"{mol} has repeated frame IDs")
        train = _Batches(model, trf, tre, trF, a.device, dtype)
        val = _Batches(model, vaf, vae, vaF, a.device, dtype)
        test = _Batches(model, tsf, tse, tsF, a.device, dtype)
        elements = sorted({int(z) for z in trf[0].numbers})
        out = {}
        for arm, method in itertools.product(a.arms, a.gradients):
            label = arm if method == "exact" else arm + "_one_shift"
            per_seed = []
            for seed in a.seeds:
                best = None
                times, curve = [], []
                search_start = time.perf_counter()
                for rate in a.soap_rates if arm == "soap" else a.rates:
                    net = copy.deepcopy(base)
                    opt = _optimizer(net, "muon" if arm == "hybrid" else arm, rate, elements, a.frequency,
                                     a.max_matrix_dim, fused=cuda)
                    scales = _channel_scales(net) if a.channel_fan_in else []
                    # Each rate starts a fresh estimator. Its signs cannot advance the
                    # batch stream or change when we reorder the hyperparameter search.
                    shift = None
                    if method == "one-shift":
                        signs = torch.Generator(device=a.device).manual_seed(seed)
                        shift = OneShift(net, step=a.shift_step, generator=signs)
                    rng = np.random.default_rng(seed)
                    order = [rng.choice(len(trf), 8, replace=False) for _ in range(updates)]
                    elapsed = 0.0
                    for step, idx in enumerate(order, 1):
                        if cuda:
                            torch.cuda.synchronize(a.device)
                        t0 = time.perf_counter()
                        args, e_ref, f_ref = train.take(idx)
                        opt.zero_grad()
                        _backward(net, shift, args, e_ref, f_ref)
                        if a.warmup is not None:
                            for group in opt.param_groups:
                                group["lr"] = rate * _lr_factor(step, len(order), a.warmup)
                        _step(opt, scales)
                        if cuda:
                            torch.cuda.synchronize(a.device)
                        elapsed += time.perf_counter() - t0
                        if step in a.checkpoints:
                            pe, _ = _predict(net, train, 0.0, len(trf))
                            offset = float(np.mean(tre - pe.double().cpu().numpy()))
                            ve, vf = _predict(net, val, offset, len(vaf))
                            score = float(((ve.double().cpu().numpy() - vae) ** 2).mean()
                                          + ((vf.double().cpu().numpy() - vaF.reshape(-1, 3)) ** 2).mean())
                            if not math.isfinite(score):
                                raise ValueError(f"non-finite validation score on {mol}, {label}, step {step}")
                            curve.append(dict(score=score, rate=rate, step=step, training_s=elapsed,
                                              search_s=time.perf_counter() - search_start,
                                              state_bytes=_storage(opt.state_dict())))
                            if shift is not None:
                                curve[-1]["limited"] = shift.limited
                            if best is None or score < best[0]:
                                best = (score, rate, step, offset, copy.deepcopy(net.state_dict()))
                    times.append(elapsed)
                net.load_state_dict(best[4])
                te, tf = _predict(net, test, best[3], len(tsf))
                per_seed.append(dict(seed=seed, rate=best[1], steps=best[2], curve=curve,
                                     gradient=method, validation_score=best[0],
                                     energy_mae=float(np.abs(te.double().cpu().numpy() - tse).mean() * 1e3),
                                     force_mae=float(np.abs(tf.double().cpu().numpy() - tsF.reshape(-1, 3)).mean() * 1e3),
                                     updates=updates, seconds=float(np.median(times))))
                if updates == 160:  # retain the published protocol's JSON field
                    per_seed[-1]["seconds_160"] = per_seed[-1]["seconds"]
            out[label] = per_seed
            med = lambda k: float(np.median([s[k] for s in per_seed]))  # noqa: E731
            print(f"{mol} {label}: {med('energy_mae'):.2f} / {med('force_mae'):.2f}, {updates} updates "
                  f"{med('seconds'):.3f} s, chosen {[(s['rate'], s['steps']) for s in per_seed]}", flush=True)
        rows.append(dict(molecule=mol, elements=elements, **out))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(device=a.device, dtype=a.dtype, torch=torch.__version__, options=vars(a), rows=rows),
                      fh, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
