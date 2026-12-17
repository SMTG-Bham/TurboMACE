"""Fit bootstrap OMAT scalar readouts to local DFT phonon forces and validate held-out configurations."""
import argparse
import gc
from pathlib import Path
from time import perf_counter
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", metavar="MODEL.tmace")
parser.add_argument("data", type=Path, metavar="DATA_DIR")
parser.add_argument("--all-readouts", action="store_true")
parser.add_argument("--md", action="store_true")
args = parser.parse_args()

import numpy as np
import yaml
from ase import Atoms
from turbomace import Committee, Program, load
from turbomace._committee_affine import certified_basis


def displacements(folder):
    cell = yaml.safe_load((folder / "phonopy_disp.yaml").read_text())["supercell"]
    crystal = Atoms([p["symbol"] for p in cell["points"]], cell=cell["lattice"],
                    scaled_positions=[p["coordinates"] for p in cell["points"]], pbc=True)
    tokens = iter((folder / "FORCE_SETS").read_text().split())
    n, count = int(next(tokens)), int(next(tokens))
    assert n == len(crystal)
    frames, labels = [], []
    for _ in range(count):
        frame = crystal.copy()
        atom = int(next(tokens)) - 1
        frame.positions[atom] += [float(next(tokens)) for _ in range(3)]
        labels.append(np.array([float(next(tokens)) for _ in range(3*n)]).reshape(n, 3))
        frames.append(frame)
    assert next(tokens, None) is None
    return frames, np.array(labels)


def program(weights):
    tensors = dict(base.tensors)
    start = 0
    for name in names:
        original_tensor = np.asarray(tensors[name], dtype=float)
        count = min(original_tensor.size, len(weights) - start)
        if count <= 0:
            break
        tensor = original_tensor.copy()
        tensor.flat[:count] = weights[start:start+count]
        tensors[name] = tensor
        start += count
    return Program(dict(base.meta), base.ops, tensors)


def features(frames, width):
    weights = original[:width]
    responses = []
    for j in range(width+1):
        params = weights.copy()
        if j:
            params[j-1] += 1
        model = load(program(params), radial="exact")
        responses.append(np.array([model.compute(a, stress=False)["forces"] for a in frames]))
        del model
    return responses[0], np.moveaxis(responses[1:] - responses[0], 0, -1)


base = Program.load(args.model)
energy = next(o for o in base.ops if o.op == "energy")
names = [op.params["w0"] for op in base.ops if op.op == "linear" and op.output in energy.inputs]
original = np.concatenate([np.asarray(base.tensors[name], dtype=float).ravel() for name in names])
widths = (original.size,) if args.all_readouts else (1, 6)
for dataset in ("IrO2", "Ba4IrO6"):
    frames, labels = displacements(args.data / dataset)
    baseline, design = features(frames, max(widths))
    rng = np.random.default_rng(792)
    for width in widths:
        heads = []
        for _ in range(8):
            # Bootstrap training configurations and atoms. The final displacement is reserved for validation.
            ids = rng.choice(len(frames)-1, len(frames)-1, replace=True)
            atom_ids = rng.choice(len(frames[0]), size=(len(ids), len(frames[0])), replace=True)
            x = design[ids[:, None], atom_ids, :, :width].reshape(-1, width)
            y = (labels-baseline)[ids[:, None], atom_ids, :].ravel()
            shift = np.linalg.solve(x.T @ x + 1e-4*np.eye(width), x.T @ y)
            heads.append(original.ravel()[:width] + shift)
        for size in (3, 5, 8):
            values = np.asarray(heads[:size])
            basis = certified_basis(values)
            print(dataset, "features", width, "members", size,
                  "affine dimension", np.linalg.matrix_rank(values-values[0]),
                  "evaluations", size if basis is None else len(basis[0]), flush=True)
        # Public API and the compiled mean on independent held-out DFT geometry.
        models = [load(program(w), radial="exact", precision="fp64") for w in heads[:5]]
        direct = Committee(models)
        start = perf_counter()
        fast = Committee(models, affine=True)
        setup = perf_counter()-start
        assert (fast._basis is None) == (width >= 6)
        ordinary = direct.compute(frames[-1], node_energy=True)
        recovered = fast.compute(frames[-1], node_energy=True)
        assert ordinary.keys() == recovered.keys()
        for key in ordinary:
            np.testing.assert_allclose(recovered[key], ordinary[key], atol=2e-9, rtol=1e-12, err_msg=key)
        merged_model = direct.mean_model()
        mean = merged_model.compute(frames[-1], node_energy=True)
        for key in ("energy", "forces", "node_energy", "stress"):
            np.testing.assert_allclose(mean[key], ordinary[key], atol=2e-9, rtol=1e-12, err_msg=key)
        print(dataset, width, "held-out max reconstructed force error", np.max(abs(recovered["forces_comm"]-ordinary["forces_comm"])),
              "compiled mean force error", np.max(abs(mean["forces"]-ordinary["forces"])),
              "mean vs DFT force RMSE", np.mean((mean["forces"]-labels[-1])**2)**0.5, flush=True)
        if args.md:
            from ase.io import read
            from turbomace.md import MD, NVE

            unit_cell = read(args.data / dataset / "POSCAR")
            unit_cell.rattle(0.015, seed=791)
            runs = [MD(m, ensemble=NVE(), timestep=0.25, seed=791, log_interval=1, trajectory_interval=1)
                    .run([unit_cell.copy()], temperature=150, steps=32)[0] for m in (direct, merged_model, fast)]
            assert all(r.steps == 32 and not r.failed for r in runs)
            for method, run in zip(("compiled", "affine"), runs[1:]):
                error = np.max(abs(run.trajectory - runs[0].trajectory))
                print(dataset, width, method, "32-step max position difference", error, flush=True)
                np.testing.assert_allclose(run.trajectory, runs[0].trajectory, atol=1e-9, rtol=0)
                np.testing.assert_allclose(run.log["energy"], runs[0].log["energy"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(runs[2].log["force_dev"], runs[0].log["force_dev"], atol=1e-10, rtol=0)
            continue
        times = [[], []]
        for i in range(6):
            for ix in ((0, 1) if i % 2 == 0 else (1, 0)):
                start = perf_counter()
                (direct, fast)[ix].compute(frames[-1], node_energy=True)
                times[ix].append(perf_counter()-start)
        print(dataset, width, "setup seconds", setup, "direct / affine median seconds",
              [median(t) for t in times], flush=True)
        del fast, direct, models
        gc.collect()
