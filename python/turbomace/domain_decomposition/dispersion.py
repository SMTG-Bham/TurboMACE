"""The dispersion correction of a model over the ranks of a :class:`~turbomace.domain_decomposition.DomainSystem`.

D2, D3 and D4 reach tens of Angstrom, far past a rank's ghosts, but take nothing of the atoms except their elements and
positions. So every rank gathers the positions of the whole structure (24 bytes per atom) and evaluates the correction
for its own atoms. On CUDA the ranks share the work: each goes through the pairs of its own atoms and the triangles whose
first atom is one of them, and what an atom gets from the others (coordination numbers, the derivatives of the energy by
them and by the charges, the forces of triangles) is added up over the ranks. The charges of D4 are solved on every rank.
On the CPU, and below 512 atoms with D4 or the three-body term, each rank evaluates the whole structure and keeps the rows
of its own atoms, which takes as long as on one rank."""

from __future__ import annotations

import numpy as np

__all__ = ["DomainDispersion"]


def _adder(comm, device):
    """The function that adds an array at a device address up over the ranks. The context keeps it, so it must not refer
    to the context's owner."""
    import torch

    from .driver import _DeviceArray

    def add(ptr, n, single):
        comm.allreduce(torch.as_tensor(_DeviceArray(ptr, n, "<f4" if single else "<f8"), device=device))
        torch.cuda.synchronize(device)

    return add


class DomainDispersion:
    """Evaluates ``model.dispersion`` for the atoms of each rank. ``charge``: the total charge of the structure, for D4."""

    def __init__(self, model, comm, charge=None):
        config = model.dispersion
        if config.model not in ("d2", "d3", "d4"):
            raise NotImplementedError("domains= supports Dispersion corrections over several ranks, not FourierD3")
        self.model, self.comm, self.config = model, comm, config
        self.charge = float(config.total_charges(1, charge if config.model == "d4" else None)[0])
        self.shares = bool(getattr(model, "is_cuda", False))
        self.context = None
        self._version = None  # the build whose owned atoms the context has

    def _create(self, dom):
        """The context of all atoms in the order of their ids, the same on every rank."""
        import torch

        at, n = dom.atoms, dom._global_owned
        numbers = torch.zeros(n, dtype=torch.int64, device=at.device)
        known = (at.ids >= 0) & (at.ids < n)
        numbers[at.ids[known].to(torch.int64)] = at.numbers[known].to(torch.int64)
        self.comm.allreduce(numbers)
        if bool((numbers == 0).any()):  # (on every rank)
            raise ValueError(f"a dispersion correction over several ranks needs the atom ids 0 to {n - 1}, each once")
        state = self.model._dispersion_state
        return self.config.create_context(numbers.cpu().numpy(), state.device, charge=self.charge,
                                          **state._context_options)

    def compute(self, dom, forces: bool, stress: bool):
        """The energy and the forces of this rank's atoms, in their order, and its part of the strain derivative."""
        import contextlib

        import torch

        from .._threads import omp_threads

        at = dom.atoms
        dev, n = at.device, dom._global_owned
        ids = at.ids.to(torch.int64)
        if self.context is None:
            self.context = self._create(dom)
        if self._version != dom.version:  # atoms have moved between the ranks
            if self.shares:
                self.context.share(ids.cpu().numpy().astype(np.int32), _adder(self.comm, dev))
            self._version = dom.version
        positions = torch.zeros((n, 3), dtype=torch.float64, device=dev)
        positions[ids] = at.positions
        self.comm.allreduce(positions)  # (each from one rank, so the same bits on all)

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.float64, device=dev)

        energy, atom_energies = zeros(1), zeros(n)
        gradient, virial = zeros(n, 3) if forces else None, zeros(3, 3) if stress else None
        cuda = dev.type == "cuda"
        with contextlib.nullcontext() if cuda else omp_threads(self.model):
            self.context.compute_ptr(
                positions.data_ptr(), np.ascontiguousarray(dom.grid.cell, dtype=np.float64), [True, True, True],
                energy.data_ptr(), 0 if gradient is None else gradient.data_ptr(),
                0 if virial is None else virial.data_ptr(), atom_energies.data_ptr(), 0,
                torch.cuda.current_stream(dev).cuda_stream if cuda else 0, True)
        if virial is not None and not self.shares and self.comm.rank:
            virial.zero_()  # (rank 0 has the whole one)
        return atom_energies[ids].sum(), None if gradient is None else gradient[ids], virial
