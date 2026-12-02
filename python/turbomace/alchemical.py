"""Training-free alchemical mixing on the native CPU and CUDA engines (#546; Nam, Peng and Gomez-Bombarelli,
arXiv:2404.10746).

:class:`Alchemical` evaluates the same compositional states as :class:`turbomace.reference.AlchemicalReference`
with a loaded :class:`~turbomace.TurboMACE` model: the engine takes a weight per node (its state's weight in the
energy) and per edge (messages, learned densities and the pair repulsion of an alchemical sender at an ordinary
receiver) and returns dE/dweight, from which the fraction derivatives follow by the chain rule.
"""

import numpy as np
import torch

from ._graph_version import next_graph_version
from .reference.alchemical import AlchemicalStructure

__all__ = ["Alchemical"]


class Alchemical(AlchemicalStructure):
    """Prepare one ASE structure for composition scans with a native CPU float64 or CUDA model.

    Parameters
    ----------
    model : TurboMACE
        A model loaded on the CPU in float64, or on a CUDA device in float64 or float32 (``turbomace.load(path)``;
        ``radial="exact"`` for float64 results that match the reference executor to rounding). Its engine is shared:
        calls on the model between scans are fine. CUDA calls run untiled and without CUDA-graph replay.
    atoms : ase.Atoms
        The structure; its geometry is copied here.
    reference_element : str or int
        The element whose sites are mixed.
    candidates : sequence of str or int
        The candidate elements, in the order of the fractions.
    max_joint_states : int, optional
        Bound on the K**M joint states of independent per-site fractions (default 256).

    Raises
    ------
    NotImplementedError
        Outside the CPU float64 and CUDA engines, or with a dispersion correction.
    ValueError
        For programs the formulation does not cover (see :class:`~turbomace.reference.AlchemicalReference`).
    """

    @torch.inference_mode(False)
    def __init__(self, model, atoms, *, reference_element, candidates, max_joint_states=256):
        self._cuda = bool(getattr(model, "is_cuda", False))
        if (model.device != "cpu" and not self._cuda) or getattr(model, "is_metal", False):
            raise NotImplementedError(f"alchemical evaluation runs on the CPU and CUDA engines only so far, not "
                                      f"{model.device} (#546)")
        if model.precision != "fp64" and not self._cuda:
            raise NotImplementedError("alchemical evaluation needs the float64 engine (precision='fp64')")
        if model.dispersion is not None:
            raise NotImplementedError("alchemical evaluation does not mix a dispersion correction: load the model "
                                      "without one")
        if not hasattr(model.engine, "set_alchemical_weights"):
            raise NotImplementedError("this engine has no alchemical weights")
        super().__init__(model.program, atoms, reference_element=reference_element, candidates=candidates,
                         max_joint_states=max_joint_states)
        self.model = model
        self._arrays = {}

    def _engine_arrays(self, graph):
        key = id(graph)
        hit = self._arrays.get(key)
        if hit is None or hit[0] is not graph:
            parent = graph.parent.numpy()
            hit = (graph, {
                "positions": np.ascontiguousarray(self._positions.numpy()[parent]),
                "species": np.ascontiguousarray(graph.species.numpy(), dtype=np.int32),
                "system": np.zeros(len(parent), dtype=np.int32),
                "sender": np.ascontiguousarray(graph.edges[0].numpy(), dtype=np.int32),
                "receiver": np.ascontiguousarray(graph.edges[1].numpy(), dtype=np.int32),
                "shifts": np.ascontiguousarray(graph.shifts.numpy(), dtype=np.float64),
                "node_state": graph.node_state.numpy(),
                "edge_state": graph.edge_state.numpy(),
                "parent": parent,
                "version": next_graph_version(),
            })
            self._arrays[key] = hit
        return hit[1]

    def compute(self, fractions):
        """Return energy (eV), forces on physical atoms (eV/Å), stress (eV/Å³), and ``dE_dlambda`` (eV).

        As :meth:`turbomace.reference.AlchemicalReference.compute`: a vector gives the shared fractions, a matrix one
        row per mixed site in ASE atom order; derivatives are unprojected, with the shape of the input.
        """
        values = self._fractions(fractions)
        with torch.inference_mode(False), torch.enable_grad():
            lam = torch.tensor(values, dtype=torch.float64, requires_grad=True)
            graph, weights = self._state_weights(lam)
        a = self._engine_arrays(graph)
        w = weights.detach().numpy()
        N, E = len(a["parent"]), len(a["sender"])
        energy, forces, virial = np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3))
        node_energy, edge_grad = np.zeros(N), np.zeros(E)
        eng = self.model.engine
        eng.set_alchemical_weights(np.ascontiguousarray(w[a["node_state"]]), np.ascontiguousarray(w[a["edge_state"]]))
        try:
            if self._cuda:
                self._compute_cuda(a, energy, forces, virial, node_energy)
            else:
                eng.compute(a["positions"], a["species"], a["system"], a["sender"], a["receiver"], a["shifts"], 1,
                            a["version"], True, True, energy, forces, virial, node_energy)
            eng.alchemical_edge_grad(edge_grad)
        finally:
            eng.set_alchemical_weights(np.zeros(0), np.zeros(0))
        self.model._flush_notices()
        # dE/dweight of each state: its nodes' energies and its edges' derivatives
        n_w = len(w)
        grad_w = (np.bincount(a["node_state"], weights=node_energy, minlength=n_w)
                  + np.bincount(a["edge_state"], weights=edge_grad, minlength=n_w))
        with torch.inference_mode(False), torch.enable_grad():
            grad_lambda, = torch.autograd.grad(weights, lam, torch.from_numpy(grad_w))
        physical = np.zeros((len(self._mixed), 3))
        np.add.at(physical, a["parent"], forces)
        stress = virial[0] / self._volume if self._volume else np.zeros((3, 3))
        return {"energy": float(energy[0]), "forces": physical, "stress": stress,
                "dE_dlambda": grad_lambda.numpy()}

    def _compute_cuda(self, a, energy, forces, virial, node_energy):
        """One CUDA engine call on device copies of the state graph (kept with it), outputs into the host arrays."""
        dev = torch.device(self.model.device)
        d = a.get("cuda")
        if d is None:
            d = a["cuda"] = {k: torch.from_numpy(a[k]).to(dev)
                             for k in ("positions", "species", "system", "sender", "receiver", "shifts")}
        N, E = len(a["parent"]), len(a["sender"])
        out = {"energy": torch.empty(1, dtype=torch.float64, device=dev),
               "forces": torch.empty((N, 3), dtype=torch.float64, device=dev),
               "virial": torch.empty((1, 3, 3), dtype=torch.float64, device=dev),
               "node_energy": torch.empty(N, dtype=torch.float64, device=dev)}
        ptr = lambda t: t.data_ptr() if t.numel() else 0  # noqa: E731
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev)
            self.model.engine.compute_ptr(N, E, 1, ptr(d["positions"]), ptr(d["species"]), ptr(d["system"]),
                                          ptr(d["sender"]), ptr(d["receiver"]), ptr(d["shifts"]), a["version"], True,
                                          True, ptr(out["energy"]), ptr(out["forces"]), ptr(out["virial"]),
                                          ptr(out["node_energy"]), stream.cuda_stream)
            stream.synchronize()
        for host, key in ((energy, "energy"), (forces, "forces"), (virial, "virial"), (node_energy, "node_energy")):
            host[...] = out[key].cpu().numpy()
