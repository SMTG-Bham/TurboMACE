"""Evaluate a fixed-cell relaxation on the force support of its mobile sites.

A site energy of the supported programs depends on at most two hops. Only
the energies within two hops of mobile atoms can change. Computing these
needs two further hops of context, but only three hops of receiver rows.
Other energies computed on the patch have zero derivative on mobile atoms.
Their values and all boundary forces are discarded.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .._driver_graph import build_graph
from .._env import env_off
from .._evaluation import BatchedEvaluator
from .._graph_version import next_graph_version
from ..constraints import FixAtoms
from ..model import TurboMACE
from .linesearch import LineSearchOptimizer


def for_batch(full, batch, steps, skin, optimizer):
    """A local evaluator only lives as long as this batch's fixed mask, species and cell."""
    if (type(full) is not BatchedEvaluator or batch.relax_cell or len(batch.items) != 1
            or batch.node_e is not None or not batch.items[0].cons or steps < 6 or skin < 0.15
            or not 4096 <= batch.n_atoms <= 131072 or env_off("TM_RELAX_LOCAL")):
        return full
    # The work of line searches hides much of a small GPU evaluation.
    # On a B200 the extraction cost outweighed the saving at 8k sites.
    if batch.n_atoms < 8192 and isinstance(optimizer, LineSearchOptimizer):
        return full
    tm = full.model
    if (type(tm) is not TurboMACE or not tm.is_cuda or tm.precision != "fp64"
            or tm.dispersion is not None or tm.takes_system_inputs or tm._hx_id is not None
            or tm._head_id is not None or not tm.engine._repeated_allowed):
        return full
    # Both signatures have exactly two local convolutions. The optional ZBL
    # and density terms read only one-hop geometry. No global coupling.
    from .._repeated import _MP, _MPA

    if " ".join(op.op for op in tm.program.ops) not in (_MP, _MPA):
        return full
    mobile = np.ones(batch.n_atoms, dtype=bool)
    for constraint, data in batch.items[0].cons:
        if type(constraint) is not FixAtoms:
            return full
        mobile[data["idx"]] = False
    indices = np.flatnonzero(mobile)
    if not 0 < len(indices) <= batch.n_atoms // 16:
        return full
    return _LocalEvaluator(full, torch.from_numpy(indices))


@dataclass
class _Patch:
    keep: torch.Tensor
    mobile: torch.Tensor
    target: torch.Tensor
    local_target: torch.Tensor
    local_mobile: torch.Tensor
    species: torch.Tensor
    system: torch.Tensor
    edges: tuple
    version: int

    def evaluate(self, model, pos, cell, offset):
        local = model.compute_torch(pos.index_select(0, self.keep), self.species, self.system,
                                    *self.edges, 1, self.version, forces=True, virial=False,
                                    cells=cell, node_energy=True)
        energy = offset + local["node_energy"].index_select(0, self.local_target).sum()
        # FixAtoms would zero these rows in the driver. Never expose a
        # boundary force to a caller that expects raw per-atom forces.
        forces = torch.zeros_like(pos)
        forces.index_copy_(0, self.mobile, local["forces"].index_select(0, self.local_mobile))
        return {"energy": energy, "forces": forces}


def _extract(graph, species, system, mobile):
    """Propagate influence forward, then dependencies backward over the same skin edges."""
    if "sender" not in graph or "cells" in graph or graph["shifts_idx"].dtype != torch.int32:
        return None
    s, r = graph["sender"], graph["receiver"]
    if not len(s):
        return None

    def grow(mask, src, dst):
        out = mask.clone()
        return out.scatter_reduce_(0, dst.long(), mask.index_select(0, src), "amax")

    mobile = mobile.to(species.device)
    mask = torch.zeros_like(species)
    mask[mobile] = 1
    target = grow(grow(mask, s, r), s, r)
    rows = grow(target, r, s)
    keep = grow(rows, r, s).nonzero().flatten()
    if len(keep) * 10 > len(species) * 7:
        return None
    take = rows.index_select(0, r).nonzero().flatten()
    if not len(take) or len(take) * 2 > len(s):
        return None
    remap = torch.empty_like(species)
    remap[keep] = torch.arange(len(keep), device=keep.device, dtype=torch.int32)
    edges = (remap.index_select(0, s.index_select(0, take)), remap.index_select(0, r.index_select(0, take)),
             graph["shifts_idx"].index_select(0, take))
    target = target.nonzero().flatten()
    return _Patch(keep, mobile, target, remap[target], remap[mobile], species.index_select(0, keep),
                  system.index_select(0, keep), edges, next_graph_version())


class _LocalEvaluator:
    """One full reference at each skin rebuild, then only local calls until the next rebuild."""

    def __init__(self, full, mobile):
        self.full = full
        self.mobile = mobile
        self.disabled = False

    def evaluate(self, batch, positions, cell, *, rebuild, virial, node_energy, reserve, reserve_bytes):
        full = self.full
        kw = dict(virial=virial, node_energy=node_energy, reserve=reserve, reserve_bytes=reserve_bytes)
        if self.disabled or virial or node_energy:
            # A local call replaces the graph owned by the engine.
            self.disabled = True
            reset = batch.nl is not None and "local" in batch.nl
            return full.evaluate(batch, positions, cell, rebuild=rebuild or reset, **kw)
        if rebuild or batch.nl is None:
            batch.nl = None
            graph = batch.nl = build_graph(full.model, positions, cell, batch.pbc, batch.system, 1,
                                           full.r_list, ws=full.nl_ws, own=False)  # (its edges make the patch)
            full.stats.rebuilds += 1
            if "sender" not in graph or "cells" in graph or graph["shifts_idx"].dtype != torch.int32:
                self.disabled = True
                return full.evaluate(batch, positions, cell, rebuild=False, **kw)
            # graph_inputs transfers ownership to the engine. Hold the skin
            # arrays only until the next step. Consecutive rebuilds (large
            # trial moves) should pay no patch extraction cost.
            edges = {k: graph[k] for k in ("sender", "receiver", "shifts_idx")}
            kw["node_energy"] = True
            result = full.evaluate(batch, positions, cell, rebuild=False, **kw)
            graph["reference"] = edges, result["energy"], result.pop("node_energy")
            return result

        graph = batch.nl
        if "reference" in graph:
            edges, energy, sites = graph.pop("reference")
            patch = _extract(edges, batch.species, batch.system32, self.mobile)
            if patch is None:
                self.disabled = True
                return full.evaluate(batch, positions, cell, rebuild=False, **kw)
            offset = energy - sites.index_select(0, patch.target).sum()
            graph["local"] = patch, offset
            full.stats.local_rebuilds += 1
        patch, offset = graph["local"]
        full.stats.local_steps += 1
        return patch.evaluate(full.model, positions, cell, offset)
