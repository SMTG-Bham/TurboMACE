"""Physical estimators of a path-integral run (#59).

With ``P`` beads, physical masses and ``beta = 1/(kB T)``, sampled at ``exp(-beta H_P / P)``:

* ``potential``: ``(1/P) sum_s V(q_s)``, the estimator of the potential energy;
* ``kinetic_cv``: the centroid-virial kinetic energy ``3N/(2 beta) - 1/(2P) sum_{s,i} (q_si - qbar_i) . F^V_si``
  with ``F^V`` the forces of the potential alone (no bias, no springs) (Herman, Bruskin and Berne, J. Chem. Phys.
  76, 5150 (1982); Ceriotti et al. 2010);
* ``kinetic_prim``: the primitive estimator ``3NP/(2 beta) - (1/P) U`` with ``U`` the spring energy
  (``sum_{s,i} m_i omega_P^2/2 |q_si - q_{s+1,i}|^2`` for Trotter springs, ``sum_{k,i} m_i omega_ki^2/2 |Q_ki|^2`` in
  normal modes for any other circulant springs, such as Eco's, :mod:`turbomace.pimd.eco`), equal on average but
  with a variance that grows with ``P`` (a diagnostic);
* ``energy``: ``kinetic_cv + potential``, the quantum total energy;
* ``spring``, ``kinetic_md``: the ring polymer's spring energy and the kinetic energy of its fictitious momenta (bead
  sums, not physical observables);
* ``temperature``: ``2 kinetic_md / (3 N P^2 kB)``, the physical-scale temperature of the fictitious momenta (``T``
  on average);
* ``conserved``: ``H_P + P B + heat``, the extended Hamiltonian with the bias plus the energy the thermostat took
  out (constant up to integration error);
* ``bias``, ``bias_ext``: the physical bias ``B(qbar)`` and ``P B`` in ``H_P``;
* ``rgyr``: the mean over atoms of the radius of gyration ``sqrt((1/P) sum_s |q_si - qbar_i|^2)``;
* ``ti_correction``: the Takahashi-Imada correction ``dV = (eps^2 hbar^2/(24 P)) sum_{s,i} |F^V_si|^2/m_i`` with
  ``eps = beta/P`` (eV), from the forces already computed (#136). The Takahashi-Imada partition function, fourth
  order in ``1/P`` against Trotter's second, is the Trotter one reweighted by ``exp(-beta dV)``; derivatives of its
  logarithm give the fourth-order estimators of :func:`takahashi_imada` (Takahashi and Imada, J. Phys. Soc. Jpn.
  53, 3765 (1984); Jang, Jang and Voth, J. Chem. Phys. 115, 7832 (2001)). It is derived for Trotter springs, so an
  Eco run logs NaN.

:func:`kinetic_cv_atoms` splits ``kinetic_cv`` by atom, ``K_i = 3/(2 beta) - 1/(2P) sum_s (q_si - qbar_i) . F^V_si``
(the per-atom terms sum to ``kinetic_cv``); with the mass derivative ``dF/dm_i = -<K_i>/m_i`` it gives isotope free
energies by thermodynamic integration (Ceriotti and Markland, J. Chem. Phys. 138, 014112 (2013)).
:func:`kinetic_cv_tensors` resolves ``K_i`` into its tensor ``K_i,ab = (kB T/2) delta_ab - 1/(2P) sum_s
sym[(q_si - qbar_i)_a F_si,b]`` (the outer product where ``K_i`` takes a dot product, symmetrised; its trace is
``K_i``), and :func:`bond_frame` turns it into a frame that moves with a bond (#525).

All estimators are per walker and computed on the device. They count three degrees of freedom per atom, less its
fixed Cartesian components (``FixAtoms``, ``FixCartesian``; #527): a fixed coordinate is classical and immobile,
with no kinetic energy, bead spread or Takahashi-Imada term. A walker with ``FixCom`` (#527) has a fixed centroid
centre of mass: its kinetic estimators lose the centre of mass's ``(3/2) kB T`` (each atom its mass share
``m_i/M``), so that they give the kinetic energy of the motion relative to the centre of mass, and its temperature
counts three fewer bead momenta. A biased run's averages are biased-ensemble averages and
need reweighting.
"""

from __future__ import annotations

from .. import units

__all__ = ["FIELDS", "STRESS_FIELDS", "STRESS_LOG_FIELDS", "TI_FIELDS", "bond_frame", "estimators", "kinetic_cv_atoms",
           "kinetic_cv_tensors", "radius_of_gyration", "takahashi_imada"]

FIELDS = ("potential", "kinetic_cv", "kinetic_prim", "energy", "spring", "kinetic_md", "temperature", "conserved",
          "bias", "bias_ext", "rgyr", "ti_correction")
#: The Voigt components of the logged stress (#524), with their tensor indices.
STRESS_FIELDS = (("stress_cv_xx", 0, 0), ("stress_cv_yy", 1, 1), ("stress_cv_zz", 2, 2), ("stress_cv_yz", 1, 2),
                 ("stress_cv_xz", 0, 2), ("stress_cv_xy", 0, 1))
#: The log fields of a run with ``log_stress=True`` (#524), after :data:`FIELDS`.
STRESS_LOG_FIELDS = ("pressure_cv",) + tuple(name for name, _, _ in STRESS_FIELDS)

#: Log fields with a Takahashi-Imada estimator, and the multiple of ``ti_correction`` each adds (#136).
TI_FIELDS = {"potential": 2.0, "kinetic_prim": 1.0, "energy": 3.0, "rgyr": 0.0}


def _spread(state, free):
    """``q_si - qbar_i`` ``[P, A, 3]``, zero along fixed coordinates (``free`` ``[A, 3]``, 1 where free; #527): their
    beads coincide, but their mean need not round back to the shared position."""
    d = state.q - state.centroid()[None]
    return d if free is None else d * free


def radius_of_gyration(state, free=None):
    """Per-atom radius of gyration ``[A]`` (Angstrom); ``free`` as in :func:`kinetic_cv_atoms`."""
    d = _spread(state, free)
    return (d * d).sum(-1).mean(0).sqrt()


def kinetic_cv_atoms(state, forces, free=None, com=None):
    """Per-atom centroid-virial kinetic energy ``[A]`` (eV), from the potential's own forces ``[P, A, 3]``. With
    fixed coordinates (#527), ``free`` ``[A, 3]`` is 1 for the free ones: each counts ``kB T/2``, a fixed one
    nothing. With a fixed centroid centre of mass (FixCom, #527), ``com`` ``[A]`` is each atom's mass share
    ``m_i/M`` of its walker (0 for walkers without): atom ``i`` loses that share of the centre of mass's
    ``(3/2) kB T``."""
    virial_atom = (_spread(state, free) * forces).sum(-1).sum(0)
    if free is None:
        k = 1.5 * state.kt_atom() - virial_atom / (2 * state.P)
    else:
        k = 0.5 * free.sum(-1) * state.kt_atom() - virial_atom / (2 * state.P)
    return k if com is None else k - 1.5 * state.kt_atom() * com


def kinetic_cv_tensors(state, forces, free=None, com=None):
    """Per-atom centroid-virial kinetic-energy tensor ``[A, 3, 3]`` (eV), from the potential's own forces
    ``[P, A, 3]`` (#525): ``K_i,ab = (kB T/2) delta_ab - 1/(2P) sum_s sym[(q_si - qbar_i)_a F_si,b]``, symmetrised.
    Its trace is :func:`kinetic_cv_atoms`; with ``free`` (as there) the rows and columns of fixed coordinates are
    zero, and with ``com`` (as there) the diagonal loses ``(kB T/2) m_i/M``."""
    import torch

    v = torch.einsum("sia,sib->iab", _spread(state, free), forces)
    eye = torch.eye(3, dtype=v.dtype, device=v.device)
    if free is None:
        k = 0.5 * state.kt_atom()[:, None, None] * eye - (v + v.transpose(1, 2)) / (4 * state.P)
    else:
        v = v * free[:, None, :]
        k = 0.5 * state.kt_atom()[:, None, None] * eye * free[:, None, :] - (v + v.transpose(1, 2)) / (4 * state.P)
    return k if com is None else k - (0.5 * state.kt_atom() * com)[:, None, None] * eye


def bond_frame(tensors, positions, atom: int, bonded: int, plane=None, cell=None):
    """An atom's tensors in a frame that moves with a bond (#525), as numpy ``[frames, 3, 3]``.

    ``tensors`` ``[frames, n, 3, 3]`` (``PIMDResult.kinetic_cv_tensors``) and ``positions`` ``[frames, n, 3]`` (the
    centroids, ``PIMDResult.trajectory``). Axis 1 points from ``atom`` to ``bonded``; axis 2 is perpendicular to it
    in the plane of ``atom``, ``bonded`` and ``plane`` (towards ``plane``); axis 3 is perpendicular to both. Without
    ``plane`` axes 2 and 3 are an arbitrary perpendicular pair: only the ``[0, 0]`` component and the sum of the
    ``[1, 1]`` and ``[2, 2]`` components mean anything then. With ``cell`` ``[3, 3]`` (or ``[frames, 3, 3]``) the
    bond vectors are minimum images. In the laboratory frame the tensor of a rotating molecule averages to an
    isotropic one; in its bond frame it resolves the motion along and across the bond."""
    import numpy as np

    t = np.asarray(tensors, dtype=np.float64)
    x = np.asarray(positions, dtype=np.float64)
    if t.ndim != 4 or t.shape[2:] != (3, 3) or x.shape != t.shape[:3]:
        raise ValueError(f"tensors must be [frames, n, 3, 3] and positions [frames, n, 3], got {t.shape} and "
                         f"{x.shape}")

    sites = [bonded] if plane is None else [bonded, plane]
    vectors = x[:, sites] - x[:, atom, None, :]
    if cell is not None:
        from ase.geometry import find_mic, minkowski_reduce

        c = np.asarray(cell, dtype=np.float64)

        def minimum_image(v, lattice):
            if not np.isfinite(lattice).all() or np.linalg.matrix_rank(lattice) < 3:
                raise ValueError("bond_frame requires a finite nonsingular periodic cell")
            reduced, _ = minkowski_reduce(lattice)
            return find_mic(v, reduced, pbc=True)[0]

        if c.shape == (3, 3):
            vectors = minimum_image(vectors.reshape(-1, 3), c).reshape(vectors.shape)
        else:
            cells = np.broadcast_to(c, (len(x), 3, 3))
            for i, lattice in enumerate(cells):
                vectors[i] = minimum_image(vectors[i], lattice)

    e1 = vectors[:, 0]
    e1 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    if plane is None:  # any perpendicular: the lab axis least aligned with the bond, made orthogonal to it
        u = np.eye(3)[np.argmin(np.abs(e1), axis=1)]
    else:
        u = vectors[:, 1]
    e2 = u - (u * e1).sum(1, keepdims=True) * e1
    e2 = e2 / np.linalg.norm(e2, axis=1, keepdims=True)
    R = np.stack([e1, e2, np.cross(e1, e2)], axis=1)  # rows are the frame's axes
    return np.einsum("fab,fbc,fdc->fad", R, t[:, atom], R)


def estimators(state, energy, forces, heat, bias=None, springs=None, free=None, stress=None, volume=None, com=None):
    """Dictionary of per-walker tensors ``[W]`` (see the module docstring).

    ``energy`` ``[P, W]`` and ``forces`` ``[P, A, 3]`` are the potential's own (without bias); ``heat`` ``[W]`` the
    energy removed by the thermostat; ``bias`` ``[W]`` the physical centroid bias or ``None``. ``springs``: ``None``
    for Trotter springs, or ``(C, omega, blocks)`` (the normal-mode transform, the mode frequencies ``[P, A]`` and the
    walkers' atom ranges, as the integrator uses them) for any other circulant springs. ``free``: ``None``, or
    ``[A, 3]`` with 1 for free and 0 for fixed coordinates (#527): the kinetic estimators and the temperature count
    the free ones, ``rgyr`` averages over the atoms with any, and fixed atoms add no Takahashi-Imada term. ``com``:
    ``None``, or each atom's mass share ``m_i/M`` of a walker whose centroid centre of mass is fixed (FixCom, #527;
    0 elsewhere) ``[A]``: the kinetic estimators lose the centre of mass's ``(3/2) kB T`` and the temperature its
    three centroid momenta. ``stress``: the centroid-virial pressure tensor ``[W, 3, 3]`` (eV/A^3, #524), giving the
    :data:`STRESS_LOG_FIELDS` too (GPa; NaN for isolated walkers), or ``None``. ``volume`` ``[W]`` (A^3): the
    cells' volumes of a run with a barostat (#65), logged as ``volume``."""
    import torch

    P = state.P
    n = torch.as_tensor(state.counts(), dtype=torch.float64, device=state.device)
    kt = state.kt()
    m = state.masses
    if springs is None:
        wP = P * kt / units.hbar  # omega_P per walker
        dq = state.q - state.q.roll(-1, 0)
        spring_atom = 0.5 * m * wP[state.walker] ** 2 * (dq * dq).sum(-1).sum(0)  # [A]
    else:
        from .normal_modes import to_modes

        C, omega, blocks = springs
        Q = to_modes(C, state.q, blocks)
        spring_atom = 0.5 * m * (omega * omega * (Q * Q).sum(-1)).sum(0)  # [A]
    spring = state.walker_sum(spring_atom)
    kinetic_cv = state.walker_sum(kinetic_cv_atoms(state, forces, free, com))
    potential = energy.mean(0)
    kinetic_md = state.walker_sum(0.5 * (state.p * state.p).sum(-1).sum(0) / m)
    b = torch.zeros_like(potential) if bias is None else bias
    if free is None:
        dof = 3.0 * n
        kinetic_prim = 1.5 * n * P * kt - spring / P
        rg = state.walker_sum(radius_of_gyration(state)) / n
        f2m = state.walker_sum((forces * forces).sum(-1).sum(0) / m)  # sum_{s,i} |F_si|^2 / m_i
    else:  # fixed coordinates (#527)
        dof = state.walker_sum(free.sum(-1))
        kinetic_prim = 0.5 * dof * P * kt - spring / P
        rg = state.walker_sum(radius_of_gyration(state, free)) / state.walker_sum((free.sum(-1) > 0).to(m.dtype))
        ff = forces * free
        f2m = state.walker_sum((ff * ff).sum(-1).sum(0) / m)
    momenta = dof * P  # the bead momenta's degrees of freedom
    if com is not None:  # FixCom (#527): 1 for a walker with it
        on = state.walker_sum(com)
        kinetic_prim = kinetic_prim - 1.5 * on * kt
        momenta = momenta - 3.0 * on
    eps_hbar = units.hbar / (P * kt)  # eps hbar = beta hbar / P per walker
    ti = eps_hbar * eps_hbar * f2m / (24.0 * P)
    if springs is not None:  # derived for Trotter springs only
        ti = torch.full_like(ti, float("nan"))
    out = {
        "potential": potential,
        "kinetic_cv": kinetic_cv,
        "kinetic_prim": kinetic_prim,
        "energy": kinetic_cv + potential,
        "spring": spring,
        "kinetic_md": kinetic_md,
        "temperature": 2.0 * kinetic_md / (dof * P * P * units.kB) if com is None else
        2.0 * kinetic_md / (momenta * P * units.kB),
        "conserved": kinetic_md + spring + energy.sum(0) + P * b + heat,
        "bias": b,
        "bias_ext": P * b,
        "rgyr": rg,
        "ti_correction": ti,
    }
    if stress is not None:
        out["pressure_cv"] = stress.diagonal(dim1=1, dim2=2).sum(1) / (3.0 * units.GPa)
        for name, a, b in STRESS_FIELDS:  # ASE's sign: -trace/3 is the pressure
            out[name] = -stress[:, a, b] / units.GPa
    if volume is not None:
        out["volume"] = volume
    return out


def takahashi_imada(log, name: str, temperature: float):
    """Takahashi-Imada estimator of log field ``name`` (#136): ``(values, log_weights)``, the per-row estimator and
    ``-beta ti_correction``, for :func:`~turbomace.pimd.statistics.reweighted_mean`.

    With ``Z_TI = Z_Trotter <exp(-beta dV)>``, the mass derivative gives the kinetic energy
    ``<w (kinetic_prim + dV)>/<w>`` and the temperature derivative the total ``<w (kinetic_prim + potential +
    3 dV)>/<w>``, so the potential is ``<w (potential + 2 dV)>/<w>`` (``w = exp(-beta dV)``). Each is fourth order
    in ``1/P``. ``energy`` here is the primitive form, not the logged ``kinetic_cv +
    potential``. For ``rgyr`` the weighted mean gives the geometry of the finite-P TI paths.
    Use ``PIMDResult.mean("kinetic_cv", reweight="ti")`` for the virial estimator, which also has an
    unweighted term."""
    import numpy as np

    if name not in TI_FIELDS:
        hint = " (use PIMDResult.mean for the centroid-virial estimator)" if name == "kinetic_cv" else ""
        raise ValueError(f"no Takahashi-Imada estimator for {name!r}{hint}; available: {', '.join(TI_FIELDS)}")
    if "ti_correction" not in log.dtype.names or np.isnan(log["ti_correction"]).any():
        raise ValueError("the log has no ti_correction: it was written by an older TurboMACE (rerun to reweight) or "
                         "by an Eco run (path_integral='eco'), which has no Takahashi-Imada estimator")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    dv = log["ti_correction"]
    if not np.isfinite(dv).all():
        raise ValueError("nonfinite ti_correction in log")
    base = log["kinetic_prim"] + log["potential"] if name == "energy" else log[name]
    return base + TI_FIELDS[name] * dv, -dv / (units.kB * float(temperature))
