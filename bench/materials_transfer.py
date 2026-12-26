"""Compare full-batch fits on small periodic datasets at fixed validation targets.

Provide train.xyz, validation.xyz and test.xyz in each case directory in
extended XYZ format (ASE energies, forces and stresses). An optional
retention.xyz holds unrelated structures for checking changes to the base
model. The selection criterion is the sum of the three squared ratios of
validation MAEs to the requested tolerances. Timings include train-only
calibration and validation, with feature and solver costs for ridge paths.
The held-out labels are used only after model selection.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


ARMS = ("offset", "ridge", "readout", "total", "centred", "per-atom", "forces", "weak", "joint", "warm",
        "muon", "channels", "radial", "rms", "soap")
METRICS = ("energy_mev_atom", "force_mev_a", "stress_gpa")


def _identity(a):
    # Catch reordered atoms, whole-cell wrapping and trivial translations.
    coords = a.get_scaled_positions(wrap=False)
    keys = []
    for origin in coords:
        f = np.mod(np.round(coords - origin, 8), 1.)
        keys.append(tuple(sorted((int(z), *x) for z, x in zip(a.numbers, f))))
    return tuple(np.round(a.cell.array.ravel(), 8)), min(keys)


def _read(folder):
    from ase.io import read

    seen, ids, groups = {}, {}, {}
    for part in ("train", "validation", "test", "retention"):
        path = folder / f"{part}.xyz"
        if part == "retention" and not path.exists():
            continue
        frames = read(path, index=":", format="extxyz")
        if not frames:
            raise ValueError(f"empty {part} split")
        for a in frames:
            if (not len(a) or not a.pbc.all() or not np.isfinite(a.positions).all()
                    or not np.isfinite(a.cell.array).all() or abs(np.linalg.det(a.cell.array)) < 1.e-12):
                raise ValueError(f"{part} needs nonempty periodic structures with finite positions and cells")
            name = a.info.get("sample_id")
            if name is not None:
                if str(name) in ids:
                    raise ValueError(f"sample_id {name} repeated in {ids[str(name)]} and {part}")
                ids[str(name)] = part
            key = _identity(a)
            if key in seen:
                raise ValueError(f"repeated geometry in {seen[key]} and {part}")
            seen[key] = part
        groups[part] = frames
    return groups


def _voigt(strain, volumes):
    from ase.stress import full_3x3_to_voigt_6_stress

    return full_3x3_to_voigt_6_stress(strain / volumes[:, None, None])


class _Batch:
    def __init__(self, atoms, model, elements, labelled=True):
        import torch

        from turbomace.neighbors import build_graph

        self.atoms = atoms
        self.graph, _, _ = build_graph(atoms, model.r_max, model.species_of)
        self.volumes = np.asarray([a.get_volume() for a in atoms])
        self.sizes = np.asarray([len(a) for a in atoms])
        self.counts = np.array([[np.sum(a.numbers == z) for z in elements] for a in atoms], dtype=float)
        if not labelled:
            return
        if not np.array_equal(self.counts.sum(1), self.sizes):
            raise ValueError("a labelled split contains an element missing from training")
        self.targets = (np.array([a.get_potential_energy() for a in atoms]),
                        np.concatenate([a.get_forces() for a in atoms]), np.array([a.get_stress() for a in atoms]))
        if not all(np.isfinite(v).all() for v in self.targets):
            raise ValueError("labels must be finite")
        g = self.graph
        self.args = tuple(torch.as_tensor(np.asarray(a), dtype=dt) for a, dt in (
            (g.positions, torch.float64), (g.species, torch.long), (g.system, torch.long),
            (g.sender, torch.long), (g.receiver, torch.long), (g.shifts, torch.float64))) + (len(atoms),)

    def native(self, engine):
        out = engine.compute_graph(self.graph)
        return out["energy"], out["forces"], _voigt(out["dE_dstrain"], self.volumes)

    def predict(self, net):
        values = net.energy_forces_strain(*self.args, create_graph=False)
        e, f, strain = (v.detach().numpy() for v in values)
        return e, f, _voigt(strain, self.volumes)

    def errors(self, predictions, offset):
        from ase.units import GPa

        e, f, s = predictions
        a, b, c = self.targets
        if not all(np.isfinite(v).all() for v in (e, f, s, offset)):
            raise ValueError("non-finite prediction or offset")
        return dict(energy_mev_atom=1.e3 * float(np.mean(np.abs(e + offset - a) / self.sizes)),
                    force_mev_a=1.e3 * float(np.mean(np.abs(f - b))), stress_gpa=float(np.mean(np.abs(s - c))) / GPa)


def _score(errors, targets):
    ratios = np.asarray([errors[k] for k in METRICS]) / targets
    if not np.isfinite(ratios).all():
        raise ValueError("non-finite validation result")
    return float(ratios @ ratios), bool(np.all(ratios <= 1))


def _projector(counts):
    """Remove only the energy differences explainable by elemental zeros."""
    u, s, _ = np.linalg.svd(counts, full_matrices=False)
    span = u[:, s > 1.e-10 * s.max()]
    return np.eye(len(counts)) - span @ span.T


def _channel_scales(net):
    """Test the effect of parameterising each folded channel matrix W as U / sqrt(fan_in)."""
    from turbomace.optim import parameter_roles

    roles = parameter_roles(net)
    return [(p, float(np.sqrt(p.shape[-2]))) for k, p in net.weights.items()
            if p.requires_grad and roles[k] in ("channel", "element_channel")]


def _step(optimizer, scales):
    import torch

    if not scales:
        optimizer.step()
        return
    # U has the same object identity at every optimizer call. Keep the running
    # moments in U coordinates and always evaluate/export the program in W.
    with torch.no_grad():
        active = [(p, factor) for p, factor in scales if p.grad is not None]
        for p, factor in active:
            p.mul_(factor)
            p.grad.div_(factor)
        try:
            optimizer.step()
        finally:
            for p, factor in active:
                p.div_(factor)
                p.grad.mul_(factor)


def _train_step(net, optimizer, batch, arm, offset, projector, stress_weight, scales, energy_weight):
    import torch

    from turbomace._readout_sweeps import voigt

    optimizer.zero_grad()
    energy, force, strain = net.energy_forces_strain(*batch.args)
    stress = voigt(strain) / torch.as_tensor(batch.volumes[:, None])
    e, f, s = batch.targets
    delta = energy - torch.as_tensor(e - offset)
    if arm == "per-atom":
        delta = delta / torch.as_tensor(batch.sizes)
    elif arm == "weak":
        delta = energy_weight * delta
    elif arm not in ("total", "joint"):
        delta = projector @ delta
    loss = (force - torch.as_tensor(f)).square().mean()
    if arm != "forces":
        loss = loss + delta.square().mean() + stress_weight ** 2 * (stress - torch.as_tensor(s)).square().mean()
    if not bool(torch.isfinite(loss)):
        raise ValueError(f"non-finite training loss for {arm}")
    loss.backward()
    _step(optimizer, scales)


def _optimizer(net, arm, rate, elements, frequency, max_dim, *, fused=None):
    import torch

    from turbomace.optim import hybrid_optimizer
    from turbomace.readout_fit import readout_weights

    if arm == "readout":
        names = set(readout_weights(net.program))
        for key, weight in net.weights.items():
            weight.requires_grad_(net.tensor_names.get(key) in names)
    if arm not in ("muon", "channels", "radial", "rms", "soap"):
        return torch.optim.Adam((p for p in net.parameters() if p.requires_grad), lr=rate, fused=fused)
    roles = ("channel",) if arm == "channels" else ("channel", "element_channel")
    if arm == "radial":
        roles += ("radial",)
    kw = dict(matrix_optimizer="soap", frequency=frequency) if arm == "soap" else dict(normalize_rms=arm == "rms")
    return hybrid_optimizer(net, lr=rate, elements=elements, muon_roles=roles, max_matrix_dim=max_dim,
                            adam_kwargs=dict(fused=fused), **kw)


def _storage(value):
    import torch

    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(_storage(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_storage(v) for v in value)
    return 0


def _report(program, test, offset, retention, original, nve_steps):
    from ase.units import GPa

    from turbomace import load
    from turbomace.md import MD, NVE

    engine = load(program, radial="exact")
    predictions = test.native(engine)
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        test.native(engine)
        durations.append(time.perf_counter() - start)
    row = dict(test=test.errors(predictions, offset(test.counts)), inference_s=float(np.median(durations)))
    if retention is not None:
        _, f, s = retention.native(engine)
        row["retention"] = dict(force_delta_mev_a=1.e3 * float(np.mean(np.abs(f - original[1]))),
                                stress_delta_gpa=float(np.mean(np.abs(s - original[2]))) / GPa)
    if nve_steps:
        runs = MD(engine, ensemble=NVE(), timestep=.25, log_interval=1, seed=711).run(
            test.atoms, steps=nve_steps, temperature=300.)
        done = [r for r in runs if not r.failed and r.steps == nve_steps]
        row["nve"] = dict(steps=nve_steps, completed=len(done), attempted=len(runs),
                          range_mev_atom=[1.e3 * float(np.ptp(r.log["conserved"])) / len(r.atoms) for r in done])
    return row


def _ridge(program, train, options):
    from turbomace.readout_fit import readout_features, ridge_path

    started = time.perf_counter()
    features = readout_features(program, train.atoms, stress=True)
    extracted = time.perf_counter()
    energy, forces, stress = train.targets

    def solve(loo):
        return ridge_path(features, energy, forces, lambdas=options.penalties, stresses=stress,
                          stress_weight=options.stress_weight, leave_one_out=loo)

    fits = solve(False)
    solved = time.perf_counter()
    costs = dict(features_s=extracted - started, path_s=solved - extracted,
                 feature_bytes=sum(a.nbytes for a in vars(features).values() if isinstance(a, np.ndarray)))
    if options.loo:
        started = time.perf_counter()
        folds = solve(True)
        costs.update(loo_path_s=time.perf_counter() - started, folds=len(train.atoms),
                     loo_force_mev_a=[1.e3 * float(np.mean(abs(fit.loo_forces))) for fit in folds])
    return features, fits, costs


def run_case(program, folder, options):
    import torch

    from bench.suite import _peak_rss_bytes
    from turbomace import load
    from turbomace.readout_fit import apply_fit
    from turbomace.training import CompositionOffsets, TrainableProgram

    frames = _read(folder)
    base = load(program, radial="exact")
    elements = sorted({int(z) for a in frames["train"] for z in a.numbers})
    train, valid, test = (_Batch(frames[k], base, elements) for k in ("train", "validation", "test"))
    retention = original = None
    if "retention" in frames:
        retention = _Batch(frames["retention"], base, elements, labelled=False)
        original = retention.native(base)
    started = time.perf_counter()
    static = CompositionOffsets(train.counts, train.targets[0] - train.native(base)[0])
    static(valid.counts)
    static(test.counts)
    projector = torch.as_tensor(_projector(train.counts))
    projected = set(options.arms) - {"offset", "total", "joint", "weak", "per-atom", "forces"}
    if projected and (projector.diag() < 1.e-10).any():
        raise ValueError("a training energy is completely determined by the offset fit, add more structures")
    common = time.perf_counter() - started
    results = dict(case=str(folder), elements=elements, rank=static.rank, calibration_s=common,
                   sizes={k: [len(a) for a in v] for k, v in frames.items()}, arms={})
    if set(options.arms) & {"ridge", "warm"}:
        features, fits, costs = _ridge(program, train, options)
        results["ridge"] = costs

    for arm in options.arms:
        print(folder.name, arm, file=sys.stderr, flush=True)
        started = time.perf_counter()
        prep = common
        if arm in ("ridge", "warm"):
            prep += costs["features_s"] + costs["path_s"]
        best_score, best, first = np.inf, None, None
        curve = []

        def record(prediction, offset, export, **settings):
            nonlocal best_score, best, first
            errors = valid.errors(prediction, offset(valid.counts))
            score, hit = _score(errors, options.targets)
            elapsed = prep + time.perf_counter() - started
            curve.append(dict(**settings, validation=errors, elapsed_s=elapsed, hit=hit, score=score))
            if hit and first is None:
                first = elapsed
            if score < best_score:
                best_score, best = score, (export(), offset, len(curve) - 1)

        if arm == "offset":
            record(valid.native(base), static, lambda: program)
        elif arm == "ridge":
            for fit in fits:
                changed = apply_fit(program, fit, features)
                model = load(changed, radial="exact")
                # apply_fit already includes the learned offsets. Calibrate only the remaining residual.
                offset = CompositionOffsets(train.counts, train.targets[0] - train.native(model)[0])
                record(valid.native(model), offset, lambda: changed, penalty=fit.lam, norm=fit.norm)
        else:
            initial = apply_fit(program, fits[0], features) if arm == "warm" else program
            for rate in options.soap_rates if arm == "soap" else options.rates:
                net = TrainableProgram(initial, elements=elements, train_e0=arm == "joint")
                opt = _optimizer(net, arm, rate, elements, options.frequency, options.max_matrix_dim)
                scales = _channel_scales(net) if options.channel_fan_in else []
                training = 0.
                for step in range(1, max(options.checkpoints) + 1):
                    t = time.perf_counter()
                    _train_step(net, opt, train, arm, static(train.counts), projector, options.stress_weight,
                                scales, options.weak_weight)
                    training += time.perf_counter() - t
                    if step in options.checkpoints:
                        offset = CompositionOffsets(train.counts, train.targets[0] - train.predict(net)[0])
                        record(valid.predict(net), offset, net.to_program, rate=rate, step=step,
                               training_s=training, state_bytes=_storage(opt.state_dict()))
                del net, opt, scales
        total = prep + time.perf_counter() - started
        selected, offset, index = best
        report = _report(selected, test, offset, retention, original, options.nve_steps)
        results["arms"][arm] = dict(curve=curve, selected=index, first_hit_s=first, total_s=total,
                                    calibration_ev=offset.weights.tolist(), **report)
    results["process_peak_rss_bytes"] = _peak_rss_bytes()
    return results


def main(argv=None):
    from turbomace.program import Program

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("cases", type=Path, nargs="+")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--rates", type=float, nargs="+", default=[3.e-5, 1.e-4])
    p.add_argument("--soap-rates", type=float, nargs="+", default=[1.e-5, 3.e-5])
    p.add_argument("--checkpoints", type=int, nargs="+", default=[1, 3])
    p.add_argument("--penalties", type=float, nargs="+", default=[1.e-4, 1.e-2],
                   help="ridge penalties, first for the warm start")
    p.add_argument("--loo", action="store_true", help="time a separate leave-one-structure-out ridge path")
    p.add_argument("--targets", nargs=3, type=float, default=[15., 80., .5], metavar=METRICS)
    p.add_argument("--stress-weight", type=float, default=10.)
    p.add_argument("--weak-weight", type=float, default=.1, help="energy weight for the weak control")
    p.add_argument("--channel-fan-in", action="store_true", help="step in U for channel weights W = U / sqrt(fan_in)")
    p.add_argument("--max-matrix-dim", type=int, default=512)
    p.add_argument("--frequency", type=int, default=2, help="SOAP basis refresh period")
    p.add_argument("--nve-steps", type=int, default=8, help="short post-selection check, 0 disables")
    p.add_argument("--json", type=Path)
    a = p.parse_args(argv)
    for values in (a.rates, a.soap_rates, a.penalties, a.targets, a.checkpoints,
                   [a.stress_weight, a.weak_weight, a.frequency, a.max_matrix_dim]):
        if not np.isfinite(values).all() or min(values) <= 0:
            p.error("rates, penalties, targets, steps, weights and dimensions must be finite and positive")
    if a.nve_steps < 0 or len(set(a.arms)) != len(a.arms):
        p.error("need a nonnegative NVE length and distinct arms")
    program = Program.load(a.model)
    results = [run_case(program, folder, a) for folder in a.cases]
    out = json.dumps(dict(options=vars(a), results=results), indent=2, default=str, allow_nan=False)
    if a.json:
        a.json.write_text(out + "\n")
    else:
        print(out)


if __name__ == "__main__":
    main()
