"""External modes of a free gas-phase instanton and its reactant fragments."""

import numpy as np

from .. import units


def fragment_indices(fragments, n):
    """Check a partition of all atoms into at least two reactants."""
    if fragments is None:
        raise ValueError("reactant='fragments' needs a partition of the reactant atom indices")
    groups = [np.asarray(g) for g in fragments]
    if (len(groups) < 2 or any(g.ndim != 1 or not len(g) or g.dtype.kind not in "iu" for g in groups)
            or not np.array_equal(np.sort(np.concatenate(groups)), np.arange(n))):
        raise ValueError("fragments must partition every atom exactly once into at least two nonempty groups")
    return groups


def external_modes(x, masses, groups, beta_slice):
    """Mass-weighted rigid generators, log partition per volume per group, for bead coordinates [N,n,3].

    Treat the N beads of each fragment together as one rotor at beta/N. Integrating its centre of mass per
    unit volume gives (N M / (2 pi beta_N hbar²))^(3/2). The angular integral is over a labelled sphere
    (4 pi, linear) or SO(3) (8 pi², nonlinear). The singular values of the mass-weighted rotation
    generators are the square roots of the principal moments of the whole bead path.
    """
    N, n, _ = x.shape
    log_z = 0.
    vectors = []
    thermal = 2 * np.pi * beta_slice * units.hbar**2
    for g in groups:
        m = masses[g]
        sqrt_m = np.sqrt(m)[None, :, None]
        points = x[:, g]
        com = (points * m[None, :, None]).sum((0, 1)) / (N * m.sum())
        d = points - com
        trans = np.broadcast_to(sqrt_m[..., None] * np.eye(3), (N, len(g), 3, 3))
        trans = trans.reshape(-1, 3) / np.sqrt(N * m.sum())
        # Each column rotates every bead of this fragment about a Cartesian axis through its centre of mass.
        angular = np.stack([sqrt_m * np.cross(axis, d) for axis in np.eye(3)], axis=-1).reshape(-1, 3)
        basis, inertia_sqrt, _ = np.linalg.svd(angular, full_matrices=False)
        rotating = inertia_sqrt > 1e-8 * max(inertia_sqrt[0], 1e-12)
        rank = int(rotating.sum())
        if rank not in (0, 2, 3):
            raise ValueError("could not resolve the rotational rank of a fragment")
        log_z += 1.5 * np.log(N * m.sum() / thermal)
        if rank:
            volume = 4 * np.pi if rank == 2 else 8 * np.pi**2
            log_z += np.log(volume) + np.log(inertia_sqrt[rotating]).sum() - 0.5 * rank * np.log(thermal)
        local = np.column_stack((trans, basis[:, rotating]))
        full = np.zeros((N, n, 3, 3 + rank))
        full[:, g] = local.reshape(N, len(g), 3, 3 + rank)
        vectors.append(full.reshape(N*n*3, -1))
    return np.column_stack(vectors), float(log_z)


def check_external(H, mvec, basis, force, label):
    """The declared free translations/rotations must be potential symmetries at a stationary geometry."""
    D = H / np.sqrt(np.outer(mvec, mvec))
    if np.abs(force).max() > 1e-5 or np.linalg.norm(D @ basis) > 1e-5 * max(1., np.linalg.norm(D)):
        raise ValueError(f"{label} must be stationary with independently free translations and rotations")
