"""Fixed point charges with direct Ewald, smooth particle mesh Ewald or damped shifted forces."""

import math
import operator

import numpy as np
import torch

from ._batching import _structure_list, _validate_batch_limits
from ._evaluation import BatchedEvaluator
from ._stress import stress_volume
from .neighbors import build_graph

# e²/(4 pi epsilon_0), eV Å.
COULOMB = 14.3996454784255
_MESH_STEP = 0.175  # automatic PME grid: largest spacing times alpha (0.5 Å at alpha = 0.35)
_GRID_MARGIN = 1.1  # automatic grids fit cells this much longer: MD and relaxation keep the grid of the input cell


def _green(indices, inv_cell, alpha):
    wavevectors = (2 * math.pi) * (indices @ inv_cell.T)
    k2 = wavevectors.square().sum(-1)
    safe = torch.where(k2 == 0, 1.0, k2)
    return torch.where(k2 == 0, 0.0, torch.exp(-safe / (4 * alpha**2)) / safe)


def _direct_block(frac, q, inv_cell, block, alpha):
    phase = (2 * math.pi) * (frac @ block.T)
    c, s = phase.cos(), phase.sin()
    g = _green(block, inv_cell, alpha)
    return c @ ((q @ c) * g) + s @ ((q @ s) * g)


def _direct_potential(frac, q, inv_cell, grid, alpha):
    axes = [torch.arange(-n, n + 1, device=q.device, dtype=q.dtype) for n in grid]
    modes = torch.cartesian_prod(*axes)
    potential = torch.zeros_like(q)
    block_size = max(1, 262144 // max(1, len(q)))
    for block in modes.split(block_size):
        if len(modes) > block_size and torch.is_grad_enabled():
            # Recompute the phases during differentiation to bound the O(N*k) storage.
            from torch.utils.checkpoint import checkpoint
            value = checkpoint(_direct_block, frac, q, inv_cell, block, alpha,
                               use_reentrant=False, preserve_rng_state=False)
        else:
            value = _direct_block(frac, q, inv_cell, block, alpha)
        potential = potential + value
    return potential


def _smoothing(h, n):
    """Per axis: what spreading a charge with cubic B-splines multiplies wave ``h`` of an ``n``-point mesh by.

    Spreading and interpolating each scale the wave by ``sinc(x)^4``, ``x = h / n``, and mix in its aliases at
    ``x + m``. Over charges at random places, the mean square error of the potential is least when the mesh
    is divided by the square of ``sum_m sinc(x + m)^8 / sinc(x)^4``. The sum over ``m`` has this closed form."""
    theta = 2 * math.pi * h / n
    aliases = (1208 + 1191 * theta.cos() + 120 * (2 * theta).cos() + (3 * theta).cos()) / 2520
    return aliases / torch.sinc(h / n)**4


def _mesh_potential(frac, q, inv_cell, grid, alpha):
    # Cubic cardinal B-spline assignment and its adjoint interpolation (Essmann et al., 1995).
    dims = torch.tensor(grid, device=q.device)
    u = frac * dims
    base = u.floor().long()
    t = u - base
    weights = torch.stack(((1-t)**3, 4 - 6*t*t + 3*t**3, 1 + 3*t + 3*t*t - 3*t**3, t**3), -1) / 6
    offsets = torch.arange(4, device=q.device)
    ix, iy, iz = ((base[:, :, None] + offsets - 1) % dims[:, None]).unbind(1)
    wx, wy, wz = weights.unbind(1)
    sites = ((ix[:, :, None, None] * grid[1] + iy[:, None, :, None]) * grid[2] + iz[:, None, None, :]).flatten(1)
    w = (wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]).flatten(1)
    density = q.new_zeros(math.prod(grid)).scatter_add_(0, sites.flatten(), (q[:, None] * w).flatten())
    rho = torch.fft.fftn(density.reshape(grid))
    axes = [torch.fft.fftfreq(n, d=1/n, device=q.device, dtype=q.dtype) for n in grid]
    h = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
    sx, sy, sz = (_smoothing(k, n) for k, n in zip(axes, grid))
    smoothing = sx[:, None, None] * sy[:, None] * sz
    field = torch.fft.ifftn(rho * _green(h, inv_cell, alpha) / smoothing.square(), norm="forward").real
    return (field.flatten().index_select(0, sites.flatten()).view_as(w) * w).sum(1)


class Electrostatics:
    """Fixed-charge potential on CPU or CUDA. Set atomic charges with Atoms.set_initial_charges.

    cutoff is in Å and alpha in inverse Å. For ewald, grid gives the maximum positive
    Fourier index per axis. For pme it gives the FFT dimensions. By default each structure
    gets its own from the lengths of its cell vectors: the ewald sum then converges like the
    pair sum at the cutoff, and the pme spacing is at most 0.175/alpha, which leaves force
    errors of about 0.3 meV/Å between unit charges. MD and relaxation keep the grid of the
    input cell. Set grid to compare energies of one structure at different cell sizes.
    Both use conducting boundaries and a uniform neutralizing background. DSF uses the
    shifted pair energy with zero at the cutoff and no position-independent self offset.
    """

    supports_domains = False

    def __init__(self, method, *, cutoff=10.0, alpha=0.35, grid=None, device="cpu"):
        if method not in ("ewald", "pme", "dsf"):
            raise ValueError("method must be 'ewald', 'pme' or 'dsf'")
        self.method = method
        self.r_max, self.alpha = float(cutoff), float(alpha)
        if not (math.isfinite(self.r_max) and self.r_max > 0 and math.isfinite(self.alpha)
                and (self.alpha > 0 or (method == "dsf" and self.alpha == 0))):
            raise ValueError("cutoff and alpha must be finite and positive (DSF also accepts alpha=0)")
        if method == "dsf" and grid is not None:
            raise ValueError("DSF has no reciprocal grid")
        self.grid = None if grid is None else tuple(operator.index(n) for n in grid)
        if grid is not None and (len(self.grid) != 3 or min(self.grid) < (4 if method == "pme" else 1)):
            raise ValueError("grid needs three positive dimensions (at least four for PME)")
        dev = torch.device(device)
        if dev.type not in ("cpu", "cuda"):
            raise NotImplementedError("Electrostatics supports CPU and CUDA")
        self.is_cuda = dev.type == "cuda"
        self.device = str(torch.device("cuda", torch.cuda.current_device()) if self.is_cuda and dev.index is None else dev)

    @staticmethod
    def species_of(numbers):
        return np.asarray(numbers, dtype=np.int32)

    def _grid(self, cell):
        """The reciprocal grid for a ``cell`` (3, 3): the caller's, or one from the lengths of its vectors.

        Ewald: a term of index ``n`` along a vector of length ``L`` has ``k >= 2 pi n / L``. Stopping at
        ``k = 2 alpha^2 cutoff`` leaves ``exp(-k^2 / 4 alpha^2)`` as small as the pair term at the cutoff."""
        if self.grid is not None or self.method == "dsf":
            return self.grid
        lengths = _GRID_MARGIN * np.linalg.norm(np.asarray(cell), axis=1)
        if self.method == "ewald":
            return tuple(max(1, math.ceil(self.alpha**2 * self.r_max * x / math.pi)) for x in lengths)
        from scipy.fft import next_fast_len
        return tuple(next_fast_len(max(4, math.ceil(self.alpha * x / _MESH_STEP)), real=True) for x in lengths)

    def _charges(self, at):
        if self.method != "dsf" and (not at.pbc.all() or abs(np.linalg.det(at.cell)) < 1e-10):
            raise ValueError("Ewald and PME require a fully periodic nonsingular cell")
        if not at.has("initial_charges"):
            raise ValueError("set fixed point charges with atoms.set_initial_charges()")
        q = at.get_initial_charges()
        if not np.isfinite(q).all():
            raise ValueError("atomic charges must be finite")
        return q

    def _batched_evaluator(self, structures, r_list, stats, *, fixed_cell=False):
        return _ChargeEvaluator(self, structures, r_list, stats, fixed_cell=fixed_cell)

    def compute(self, atoms_list, forces=True, stress=True, node_energy=False, max_atoms=None):
        """Compute additive properties in the same shapes and units as TurboMACE.compute."""
        structures, single = _structure_list(atoms_list)
        _validate_batch_limits(max_atoms=max_atoms)
        energies, stresses, gradients, nodes = [], [], [], []
        for at in structures:
            q = self._charges(at)
            g, cells, _ = build_graph([at], self.r_max, self.species_of)
            def tensor(x):
                return torch.as_tensor(np.asarray(x), device=self.device)

            result = self.compute_torch(tensor(g.positions), None, tensor(g.system), tensor(g.sender),
                                        tensor(g.receiver), tensor(g.shifts), 1, forces=forces, virial=stress,
                                        cells=tensor(cells), charges=tensor(q), counts=[len(at)],
                                        node_energy=node_energy, grids=[self._grid(at.cell)])
            energies.append(result["energy"].item())
            if forces:
                gradients.append(result["forces"].cpu().numpy())
            if stress:
                vol = stress_volume(at.cell.array, at.pbc)  # any cell with a positive volume
                stresses.append(result["dE_dstrain"][0].cpu().numpy() / vol if vol else np.zeros((3, 3)))
            if node_energy:
                nodes.append(result["node_energy"].cpu().numpy())
        result = {"energy": energies[0] if single else np.asarray(energies)}
        if stress:
            result["stress"] = stresses[0] if single else np.asarray(stresses).reshape(-1, 3, 3)
        if forces:
            result["forces"] = np.concatenate(gradients) if gradients else np.empty((0, 3))
        if node_energy:
            result["node_energy"] = np.concatenate(nodes) if nodes else np.empty(0)
        return result

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      *, cells, charges, counts, forces=True, virial=True, node_energy=False, out=None, grids=None):
        # The virial strains both Cartesian displacements (including periodic images) and
        # the reciprocal cell at fixed fractional coordinates. Return derivatives in eV.
        # grids: the reciprocal grid of every system (default: chosen from cells).
        with torch.inference_mode(False), torch.set_grad_enabled(forces or virial):
            pos = positions.detach().clone().requires_grad_(forces)
            strain = pos.new_zeros((n_systems, 3, 3), requires_grad=virial)
            # A caller may wrap inference in torch.inference_mode(). Autograd needs normal
            # tensors for immutable geometry/indices saved in the local derivative graph.
            cells, charges, sender, receiver, system = (
                x.clone() if x.is_inference() else x for x in (cells, charges, sender, receiver, system)
            )
            i, j = sender.long(), receiver.long()
            # index_select, not pos[j], wherever gradients flow: on CUDA the backward pass of indexing with a
            # tensor took over 90% of a call.
            dr = pos.index_select(0, j) - pos.index_select(0, i) + shifts
            if virial:
                dr = dr + (dr[:, None, :] @ strain.index_select(0, system[i].long())).squeeze(1)
            r = torch.linalg.vector_norm(dr, dim=1)
            rad = torch.erfc(self.alpha * r) / r
            if self.method == "dsf":
                rc, a = self.r_max, self.alpha
                value = math.erfc(a*rc) / rc
                slope = (value + 2*a/math.sqrt(math.pi) * math.exp(-(a*rc)**2)) / rc
                rad = rad - value + slope * (r - rc)
            pair = torch.where(r < self.r_max, rad, 0.0) * charges[i] * charges[j] * 0.5
            atom = torch.zeros_like(charges).index_add(0, i, pair)
            if self.method != "dsf":
                reciprocal = _direct_potential if self.method == "ewald" else _mesh_potential
                if grids is None:
                    grids = [self._grid(cell) for cell in cells.detach().cpu().numpy()]
                parts = []
                for s, (xyz, q) in enumerate(zip(pos.split(counts), charges.split(counts))):
                    cell = cells[s]
                    frac = xyz @ torch.linalg.inv(cell)
                    deformed = cell + cell @ strain[s] if virial else cell
                    volume = torch.linalg.det(deformed).abs()
                    potential = reciprocal(frac, q, torch.linalg.inv(deformed), grids[s], self.alpha)
                    parts.append(2 * math.pi / volume * q * potential
                                 - self.alpha / math.sqrt(math.pi) * q.square()
                                 - math.pi / (2 * self.alpha**2 * volume) * q * q.sum())
                atom = atom + torch.cat(parts)
            atom = COULOMB * atom
            energy = torch.stack([part.sum() for part in atom.split(counts)])
            result = {"energy": energy.detach()}
            if forces or virial:
                variables = [x for x in (pos, strain) if x.requires_grad]
                derivatives = torch.autograd.grad(energy.sum(), variables)
                if forces:
                    result["forces"] = -derivatives[0]
                if virial:
                    w = derivatives[-1]
                    result["dE_dstrain"] = 0.5 * (w + w.transpose(1, 2))
            if node_energy:
                result["node_energy"] = atom.detach()
        if out is not None:
            for key, dest in zip(("energy", "forces", "dE_dstrain"), out):
                if dest is not None and key in result:
                    result[key] = dest.copy_(result[key])
        return result


class _ChargeEvaluator(BatchedEvaluator):
    def __init__(self, model, structures, *args, **kwargs):
        super().__init__(model, structures, *args, **kwargs)
        self.atomic_charges = [model._charges(at) for at in structures]
        self.grids = [model._grid(at.cell) for at in structures]  # kept as cells change: no energy jumps

    def model_inputs(self, batch, cell):
        if "charges" not in batch.nl:
            q = np.concatenate([self.atomic_charges[it.index] for it in batch.items])
            batch.nl["charges"] = torch.as_tensor(q, device=cell.device, dtype=cell.dtype)
        return dict(charges=batch.nl["charges"], cells=cell, counts=batch.counts,
                    grids=[self.grids[it.index] for it in batch.items])
