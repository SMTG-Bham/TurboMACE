"""Runs of a nudged elastic band whose images stay in device memory (``NEB.run_fire``, ``NEB.run_anderson`` and the
stages of ``AutoNEB``).

Between two model calls the optimiser and the band's projection take about a millisecond in NumPy, several times the
model's own time on a small cell, and each call needs a new neighbour list. Here the forces of the band and the
optimiser's step are two or three CUDA kernels (``cpp/include/turbomace/math/band_step.hpp``), and the list reaches past
the cutoff and is kept, as in a relaxation. The steps are those of ASE's ``FIRE`` and of
:class:`~turbomace.neb.Anderson`, up to rounding. ``TM_NEB_FUSED=0``: the optimisers on the host.
"""

from __future__ import annotations

import numpy as np

from . import _core
from ._env import env_get

#: The most atoms of an image: one block of threads handles it. Above this the model takes nearly all of the time.
MAX_ATOMS = 8192
#: The longest history of Anderson mixing (``kBandMaxPairs`` of band.hpp).
MAX_PAIRS = 16


def enabled(model) -> bool:
    """Whether bands on ``model`` can take these steps: on CUDA, and on the CPU only with ``TM_NEB_FUSED=1``."""
    setting = env_get("TM_NEB_FUSED")
    if setting == "0" or not hasattr(model, "compute_torch"):
        return False
    if model.device == "cpu":
        return setting == "1"
    return model.is_cuda and hasattr(_core, "_band_step_cuda")


def run(band, group, solver, fmax, steps):
    """Move the images of ``band`` with the settings of the unused optimiser ``solver``, until the largest force of the
    band is below ``fmax`` or for ``steps`` steps.

    Every image has the results of its current positions. Returns the number of steps, or ``None`` with the images as
    they were when ``solver`` has to do the run."""
    import torch

    from ._batching import _atom_budget, _is_device_oom, _release_device_workspace

    inner = band.images[1:-1]
    S, n, kind = len(inner), len(inner[0]), "cuda" if group.model.is_cuda else "cpu"
    cell, pbc = inner[0].cell.array, inner[0].pbc
    window = band._window_of(cell, pbc)
    if (not enabled(group.model) or group.batch_size < S or not 0 < n <= MAX_ATOMS or any(len(a) != n for a in inner)
            or not window[0] > 0 or getattr(solver, "memory", 0) > MAX_PAIRS):
        return None
    dev = torch.device("cuda", group.model._cuda_index()) if kind == "cuda" else torch.device("cpu")
    if S * n > _atom_budget(None, dev, kind, group.model):
        return None
    try:
        return _Run(band, group, solver, _reduced(cell, pbc), dev).run(fmax, steps)
    except RuntimeError as exc:
        if not _is_device_oom(kind, exc):
            raise
    _release_device_workspace(kind, group.model)
    return None


def _reduced(cell, pbc):
    """The vectors of the Minkowski-reduced cell, zero where it is open, the reciprocal ones as columns, and the length up
    to which a displacement is its own minimum image."""
    from ase.geometry import complete_cell, minkowski_reduce

    from .neb import _image_window

    vectors, inverse = np.zeros((3, 3)), np.zeros((3, 3))
    if pbc.any():
        vectors[pbc] = minkowski_reduce(complete_cell(np.where(pbc[:, None], cell, 0.)), pbc)[0][pbc]
    radius, reciprocal = _image_window(vectors, pbc)
    if reciprocal is not None:
        inverse[:, pbc] = reciprocal
    return vectors, inverse, radius


class _Run:
    def __init__(self, band, group, solver, window, dev):
        import torch

        from ._evaluation import make_evaluator
        from ._simulation import BatchGeometry
        from .neighbors import packed_skin, resolve_skin
        from .relax.driver import RelaxStats, _Item

        model, images = group.model, band.images
        inner = images[1:-1]
        self.band, self.group, self.dev = band, group, dev
        S, n = len(inner), len(inner[0])
        cells, pbcs = np.array([a.cell.array for a in inner]), np.array([a.pbc for a in inner])
        batch = self.batch = BatchGeometry([_Item(i, a.numbers, a.positions, a.cell.array, a.pbc)
                                            for i, a in enumerate(inner)], dev, model.species_of)
        batch.system, batch.system32 = BatchGeometry.system_indices(batch.counts, dev)
        batch.nl = None
        cuda = dev.type == "cuda"
        wide = packed_skin(model, S * n, cells, pbcs, dev, np.full(S, n),
                           np.concatenate([a.numbers for a in inner])) if cuda else 0.
        self.skin = wide or resolve_skin("auto", S * n, cuda)
        self.evaluator = make_evaluator(model, inner, model.r_max + self.skin, RelaxStats())
        self.evaluator.host_fixed_cell = True

        def put(a, dtype=torch.float64):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=dev)

        zeros = lambda *shape: torch.zeros(shape, dtype=torch.float64, device=dev)  # noqa: E731
        results = [a.calc.results for a in images]
        self.x, self.x_new = batch.pos, zeros(S * n, 3)
        self.energy = put([r["energy"] for r in results[1:-1]])
        self.forces = put(np.concatenate([r["forces"] for r in results[1:-1]]))
        self.anchor, self.status = self.x.clone(), zeros(3)
        m = getattr(solver, "memory", 0)  # (0: FIRE)
        a = self.args = _core.BandStepArgs()
        self.arrays = dict(  # (the arrays the addresses belong to)
            first=put(images[0].positions), last=put(images[-1].positions), springs=put(band.k),
            energy=self.energy, forces=self.forces, v=zeros(S * n, 3), f=zeros(S * n, 3), anchor=self.anchor,
            state=zeros(12 + m * (m + 1)), scratch=zeros(S * (6 + 3 * m)), status=self.status,
            ticket=torch.zeros(1, dtype=torch.int32, device=dev))
        if m:
            self.arrays.update(ds=zeros(m, S * n, 3), df=zeros(m, S * n, 3), x_last=zeros(S * n, 3),
                               f_last=zeros(S * n, 3))
        fixed = np.zeros((S, n), dtype=bool)
        for mask, image in zip(fixed, inner):
            for constraint in image.constraints:
                mask[constraint.index] = True
        if fixed.any():
            self.arrays["fixed"] = put(fixed.reshape(-1), torch.bool)
        for name, t in self.arrays.items():
            setattr(a, name, t.data_ptr())
        a.images, a.atoms, a.climb = S, n, int(bool(band.climb))
        a.e_first, a.e_last = results[0]["energy"], results[-1]["energy"]
        vectors, inverse, a.radius = window
        a.set_cell(vectors.reshape(-1).tolist(), inverse.reshape(-1).tolist())
        a.maxstep = solver.maxstep
        if m:
            a.pairs, a.scale = m, solver.scale
        else:
            a.n_min, a.dt, a.a, a.dtmax = solver.Nmin, solver.dt, solver.a, solver.dtmax
            a.finc, a.fdec, a.astart, a.fa = solver.finc, solver.fdec, solver.astart, solver.fa

    def _step(self):
        """The band's forces at ``x`` and the next images ``x_new``: ``(largest force, largest change of a distance
        since the list, void)``."""
        self.args.x, self.args.x_new = self.x.data_ptr(), self.x_new.data_ptr()
        if self.dev.type == "cpu":
            _core._band_step_host(self.args)
        else:
            import torch

            with torch.cuda.device(self.dev):
                _core._band_step_cuda(self.args, torch.cuda.current_stream().cuda_stream)
        return self.status.tolist()  # the step's one host sync

    def run(self, fmax, steps):
        group, batch, done = self.group, self.batch, 0
        rebuild = True  # the first evaluation follows the first step
        while True:
            largest, moved, void = self._step()
            if void or not np.isfinite(largest):
                return None  # an atom half a cell from its next image (ASE's search chooses), or a diverged model
            if largest < fmax or done == steps:
                break
            self.x, self.x_new = self.x_new, self.x
            rebuild = rebuild or not moved < self.skin
            if rebuild:
                self.anchor.copy_(self.x)
            out = self.evaluator.evaluate(batch, self.x, batch.cell, rebuild=rebuild, virial=False,
                                          **({"out": (self.energy, self.forces, None)} if self.dev.type == "cuda" else {}))
            if out["energy"] is not self.energy:
                self.energy.copy_(out["energy"])
                self.forces.copy_(out["forces"])
            rebuild = False
            done += 1
        self._store(done)
        return done

    def _store(self, steps):
        inner = self.band.images[1:-1]
        shape = len(inner), -1, 3
        x, forces = (t.cpu().numpy().reshape(shape) for t in (self.x, self.forces))
        self.band.set_positions(x.reshape(-1, 3))
        for image, energy, force in zip(inner, self.energy.tolist(), forces):
            image.calc.store(image, energy, force.copy())
        self.group.calls += steps
        self.group.evaluations += steps * len(inner)
