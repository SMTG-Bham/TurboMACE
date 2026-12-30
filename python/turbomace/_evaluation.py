"""Force evaluation adapters; scheduling and algorithm state belong to the runs."""

import numpy as np

from ._batching import _dispersion_charges, _dispersion_inputs, _polar_inputs
from ._driver_graph import build_graph, graph_inputs, note_rebuild_oom
from ._memory import _is_oom
from .embedding import driver_features, select_features


def make_evaluator(model, structures, r_list, stats, *, fixed_cell=False):
    factory = getattr(model, "_batched_evaluator", None)
    if factory is not None:
        return factory(structures, r_list, stats, fixed_cell=fixed_cell)
    return BatchedEvaluator(model, structures, r_list, stats, fixed_cell=fixed_cell)


class BatchedEvaluator:
    """Evaluate one packed batch, with its graph invalidated by refill or replay.

    The batch owns the graph slot because captured MD steps and relaxation
    compaction also inspect it. This adapter owns its construction and preparation.
    Calls must stay inside the run's memory-recovery boundary.
    """

    def __init__(self, model, structures, r_list, stats, *, fixed_cell=False):
        self.model, self.r_list, self.stats = model, r_list, stats
        self.fixed_cell = fixed_cell
        # the cell cannot change while a graph lives, so the dispersion may read it from a host copy taken once per
        # graph; a fixed-cell relaxation sets it without fixed_cell, which also selects build_graph's caching
        self.host_fixed_cell = fixed_cell
        # FourierD3 keeps the mesh of each structure's first cell as the cell changes: no energy jumps
        self.start_cells = None
        if getattr(getattr(model, "dispersion", None), "model", None) == "fourier_d3":
            self.start_cells = [np.array(at.cell.array, dtype=np.float64) for at in structures]
        self.nl_ws = {}  # receives the search's bin table at each rebuild (build_graph round 2)
        self.charges = _dispersion_charges(model, structures)
        self.polar = _polar_inputs(model, structures)  # charge, spin and field of polar models
        # joint-embedding features (charge, spin) of every structure, read as compute() reads them
        self.features = driver_features(model, structures)

    def model_inputs(self, batch, cell):
        pbc, host_cells = batch.pbc, None
        graph = getattr(batch, "nl", None)  # read here: subclasses override model_inputs(batch, cell)
        if graph is not None and getattr(self.model, "dispersion", None) is not None:
            pbc, host_cells = self.host_geometry(batch, cell, graph)
        kw = _dispersion_inputs(self.model, self.charges, cell, pbc, batch.items, self.polar)
        if kw and host_cells is not None:
            kw["host_cells"] = host_cells
        elif kw and self.start_cells is not None:  # a cell that can change
            kw["start_cells"] = np.stack([self.start_cells[it.index] for it in batch.items])
        feats = select_features(self.features, [it.index for it in batch.items])
        if feats is not None:
            kw["features"] = feats
        return kw

    def host_geometry(self, batch, cell, graph):
        """Host copies of the periodic flags and, with a fixed cell, of the cells, read by the dispersion correction
        on the host. They are copied once per graph, at the evaluation after its rebuild (which synchronises anyway),
        instead of from the device at every call. The flags of a batch never change; nor does a fixed cell
        between rebuilds (the list's shifts and skin bound rely on that too). Batches that change their systems
        (relaxation compaction, MD requeues) start from a new graph."""
        host = graph.get("host_geometry")
        if host is None:
            pbc = batch.pbc.detach().cpu().numpy() if hasattr(batch.pbc, "detach") else np.asarray(batch.pbc)
            cells = None
            if self.fixed_cell or getattr(self, "host_fixed_cell", False):
                cells = np.ascontiguousarray(cell.detach().cpu().numpy() if hasattr(cell, "detach") else cell,
                                             dtype=np.float64)
            host = graph["host_geometry"] = (np.ascontiguousarray(pbc, dtype=bool), cells)
        return host

    def build(self, batch, positions, cell, cache=None):
        """Replace the batch's neighbour graph without evaluating the model."""
        batch.nl = None
        batch.nl = build_graph(
            self.model,
            positions,
            cell,
            batch.pbc,
            batch.system,
            len(batch.counts),
            self.r_list,
            fixed_cell=self.fixed_cell,
            cache=cache,
            ws=self.nl_ws,
        )
        self.stats.rebuilds += 1

    def evaluate(self, batch, positions, cell, *, rebuild, virial, cache=None, out=None,
                 reserve=None, reserve_bytes=0, forces=True, node_energy=False):
        tm = self.model
        rebuilt = rebuild or batch.nl is None
        if rebuilt:
            self.build(batch, positions, cell, cache)
        graph = batch.nl
        kw = self.model_inputs(batch, cell)
        edges, extra = graph_inputs(tm, graph, batch.species, batch.system32, cell, len(batch.counts),
                                     positions=positions)
        kw.update(extra)
        if out is not None:
            kw["out"] = (out[0], out[1], out[2] if virial else None)
        if node_energy:  # per-atom energies (the float32 Metal state sums its log rows from them in float64)
            kw["node_energy"] = True
        if reserve is not None:
            reserve.update(batch, batch.n_atoms, reserve_bytes)
        try:
            return tm.compute_torch(
                positions.contiguous(),
                batch.species,
                batch.system32,
                *edges,
                len(batch.counts),
                graph["version"],
                forces=forces,  # False: energy only (MonteCarloBarostat trials)
                virial=virial,
                **kw,
            )
        except RuntimeError as exc:
            if rebuilt and _is_oom(exc):  # the caller backs off as before; later rebuilds release first
                note_rebuild_oom(tm, batch.n_atoms)
            raise


class DistributedEvaluator:
    """Evaluate owned rows without gathering; retain the already-reduced host energy."""

    def __init__(self, domain):
        self.domain = domain

    def evaluate(self, positions=None, cell=None, *, rebuild=False, virial=False):
        # The domain owns geometry, migration and ghost updates. Energy is already
        # reduced to a host scalar: keep it there rather than round-tripping it
        # through a device tensor to imitate a packed batch.
        if rebuild:
            self.domain.build()
        out = self.domain.compute(forces=True, stress=virial)
        if virial:
            volume = abs(float(np.linalg.det(self.domain.grid.cell)))
            out["volume"] = volume
            out["dE_dstrain"] = (out["stress"] * volume).reshape(1, 3, 3)
        return out
