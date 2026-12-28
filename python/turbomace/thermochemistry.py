"""Thermal properties from mode energies. Energies are in eV and temperatures in K."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import units
from ._validation import count, number

# Bound the floating-point work arrays for a large phonon mesh or temperature sweep.
_BLOCK = 49152
_LOG_TWO = np.log(2.)
_Value = float | np.ndarray


@dataclass(frozen=True)
class ThermoResult:
    """Harmonic thermodynamic quantities at one or more temperatures.

    Energies are in eV and include the potential energy and zero-point
    contribution. Entropy and constant-volume heat capacity are in eV/K.
    Scalar temperatures return scalars. Otherwise each thermal property
    has the temperature array's shape. ``mode_weight`` is the sum of
    retained weights. The three counts describe omitted zero modes,
    omitted unstable modes and positive energies raised to a floor.
    """

    temperature: _Value
    internal_energy: _Value
    entropy: _Value
    helmholtz_energy: _Value
    cv: _Value
    zero_point_energy: float
    mode_weight: float
    zero_modes: int
    imaginary_modes: int
    raised_modes: int


def _array(name, values):
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a.astype(float, copy=False)


def _spectrum(energies, weights, imaginary, zero_cutoff, raise_to):
    if imaginary not in ("raise", "ignore"):
        raise ValueError("imaginary must be 'raise' or 'ignore'")
    cutoff = number("zero_cutoff", zero_cutoff, positive=False, minimum=0.)
    floor = number("raise_to", raise_to, positive=False, minimum=0.)
    values = np.asarray(energies)
    if values.ndim != 1 or values.dtype.kind not in "iufc" or not np.isfinite(values).all():
        raise ValueError("energies must be a finite one-dimensional array in eV")
    if values.dtype.kind in "iu":
        values = values.astype(float)
    weights = np.ones(len(values)) if weights is None else _array("weights", weights)
    if values.shape != weights.shape or (weights < 0).any():
        raise ValueError("provide one nonnegative weight per mode")
    used = weights > 0
    zero = (np.abs(values) <= cutoff) & used
    unstable = used & ~zero & ((values.real < 0) | (values.imag != 0))
    n_unstable = int(unstable.sum())
    if n_unstable and imaginary == "raise":
        raise ValueError(f"{n_unstable} imaginary modes exceed zero_cutoff. Check the structure and modes.")
    keep = used & ~zero & ~unstable
    eps = np.asarray(values.real[keep], dtype=float)
    raised = int((eps < floor).sum())
    if raised:
        np.maximum(eps, floor, out=eps)
    return eps, weights[keep], int(zero.sum()), n_unstable, raised


def _sum_modes(eps, weights, temperatures, *, free_only=False):
    """Sum thermal U, log partition term and Cv in units of kBT, kBT and kB."""
    # A broadcast temperature and pressure grid may repeat each thermal
    # sum many times. Gather equal temperatures without quantisation.
    if temperatures.size >= 16 and len(eps) * temperatures.size > _BLOCK:
        distinct, inverse = np.unique(temperatures, return_inverse=True)
        if distinct.size < temperatures.size:
            sums = _mode_blocks(eps, weights, distinct, free_only)
            return sums[:, inverse.ravel()]
    return _mode_blocks(eps, weights, temperatures, free_only)


def _mode_blocks(eps, weights, temperatures, free_only):
    result = np.zeros((3, temperatures.size))
    positive = np.flatnonzero(temperatures > 0)
    if not len(eps) or not len(positive):
        return result
    step = max(1, _BLOCK // len(eps))
    for i in range(0, len(positive), step):
        rows = positive[i:i + step]
        kt = (units.kB * temperatures[rows])[:, None]
        for j in range(0, len(eps), _BLOCK):
            modes = eps[None, j:j + _BLOCK]
            w = weights[j:j + _BLOCK]
            # exp(-x) vanishes beyond 746 in double precision. Avoid
            # forming exp(+x) and the indeterminate product infinity * 0.
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                x = modes / kt
                np.minimum(x, 750., out=x)
                q = -x
                den = np.expm1(q)
                np.negative(den, out=den)
                np.exp(q, out=q)
                # q can round to 1 for soft modes. For frozen modes
                # den can round to 1 instead. Keep the small argument.
                large = x >= _LOG_TWO
                logden = -q
                np.log1p(logden, out=logden, where=large)
                np.log(den, out=logden, where=~large)
                if x.min() == 0.:
                    zero = x == 0.
                    np.copyto(logden, np.log(modes) - np.log(kt), where=zero)
                    x[zero] = den[zero] = 1.  # x / (1 - exp(-x)) tends to one
                result[1, rows] += np.einsum("ij,j->i", logden, w)
                del logden, large
                if free_only:
                    continue
                b = np.divide(x, den, out=x)
                u = np.multiply(b, q, out=q)
                result[0, rows] += np.einsum("ij,j->i", u, w)
                result[2, rows] += np.einsum("ij,ij,j->i", u, b, w)
                del b, u  # Release the aliases before allocating the next block.
    return result


def _value(a):
    return float(a) if np.ndim(a) == 0 else a


def _harmonic(energies, weights, temperature, potentialenergy, imaginary, zero_cutoff, raise_to):
    t = _array("temperature", temperature)
    if not t.size or np.any(t < 0):
        raise ValueError("temperature must contain nonnegative values in K")
    e0 = number("potentialenergy", potentialenergy, positive=False)
    eps, weights, zero, unstable, raised = _spectrum(energies, weights, imaginary, zero_cutoff, raise_to)
    if t.size >= 8 and len(eps) >= 128:
        # Repeated q-points and symmetry-related branches can give
        # exactly equal frequencies. Never round a soft mode to group it.
        unique, inverse = np.unique(eps, return_inverse=True)
        if len(unique) < len(eps):
            weights = np.bincount(inverse.ravel(), weights=weights)
            eps = unique
    zpe = float(.5 * np.einsum("i,i->", eps, weights))
    u, f, cv = _sum_modes(eps, weights, t.ravel()).reshape((3,) + t.shape)
    kt = units.kB * t
    return ThermoResult(_value(t.copy()), _value(e0 + zpe + kt * u), _value(units.kB * (u - f)),
                        _value(e0 + zpe + kt * f), _value(units.kB * cv), zpe, float(weights.sum()),
                        zero, unstable, raised)


def harmonic_thermo(energies, temperature, *, potentialenergy=0., imaginary="raise", zero_cutoff=0., raise_to=0.):
    """Sum independent harmonic oscillators at one temperature or across a grid.

    Parameters
    ----------
    energies : array-like
        One-dimensional mode energies in eV. Either negative real energies
        or imaginary frequencies indicate unstable modes.
    temperature : float or array-like
        Nonnegative temperature in K. At zero only the potential and
        zero-point energies remain.
    potentialenergy : float
        Static energy in eV.
    imaginary : {"raise", "ignore"}
        Reject instabilities by default. Explicitly ignoring them removes
        their contribution and records the count.
    zero_cutoff : float
        Omit all modes of absolute energy at or below this tolerance in eV.
        The default omits only exact zeros.
    raise_to : float
        Positive retained energies below this floor in eV are replaced by
        it for every property, including zero-point energy. Default zero.

    Returns
    -------
    ThermoResult
        Internal and Helmholtz energies, entropy, heat capacity and mode counts.
    """
    return _harmonic(energies, None, temperature, potentialenergy, imaginary, zero_cutoff, raise_to)


@dataclass(frozen=True)
class IdealGasResult(ThermoResult):
    """Ideal-gas properties per molecule with translation, rotation and spin.

    ``pressure`` is in Pa. Enthalpy and Gibbs energy are in eV and the
    heat capacity at constant pressure ``cp`` is in eV/K. The inherited
    quantities include all contributions. Mode counts refer to vibrations
    after rigid motions have been removed.
    """

    pressure: _Value
    geometry: str
    enthalpy: _Value
    gibbs_energy: _Value
    cp: _Value


def _external(atoms):
    from ._rigid import external_modes

    masses = atoms.get_masses()
    field = atoms.info.get("external_field")
    if (not len(atoms) or atoms.pbc.any() or atoms.constraints or not np.isfinite(atoms.positions).all()
            or not np.isfinite(masses).all() or np.any(masses <= 0)
            or (field is not None and np.any(np.asarray(field)))):
        raise ValueError("ideal gas needs an isolated, field-free, unconstrained molecule with positive masses")
    # At kBT = 1 eV this gives the temperature-independent part of
    # log(q_trans / volume * q_rot) in Angstrom and eV, for labelled atoms.
    positions = atoms.positions - atoms.positions[0]
    rigid, log_z = external_modes(positions[None], masses, [np.arange(len(atoms))], 1.)
    rank = rigid.shape[1] - 3
    if rank == 0 and len(atoms) > 1:
        raise ValueError("cannot resolve molecular rotation axes")
    return rigid, log_z, {0: "monatomic", 2: "linear", 3: "nonlinear"}[rank]


def _internal_energies(atoms, data):
    """Project the mass-weighted Hessian before diagonalising it."""
    if atoms.constraints:
        raise ValueError("internal modes require an unconstrained molecule")
    indices = data.get_indices()
    if len(indices) != len(atoms) or not np.array_equal(np.sort(indices), np.arange(len(atoms))):
        raise ValueError("internal modes require displacements of all atoms")
    ordered = atoms[indices]
    rigid, _, _ = _external(ordered)
    hessian = data.get_hessian_2d()
    masses = np.repeat(np.sqrt(ordered.get_masses()), 3)
    basis = np.linalg.qr(rigid, mode="complete")[0][:, rigid.shape[1]:] / masses[:, None]
    eigenvalues = np.linalg.eigvalsh(basis.T @ hessian @ basis)
    return units.hbar * np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues))


def ideal_gas_thermo(atoms, energies, temperature, *, pressure=1.e5, geometry="auto", symmetrynumber=1, spin=0.,
                     potentialenergy=0., imaginary="raise", zero_cutoff=0., raise_to=0.):
    """Ideal-gas thermochemistry using the rigid rotor and harmonic oscillator model.

    Parameters
    ----------
    atoms : ase.Atoms
        Isolated unconstrained molecule. Isotope masses enter both translation
        and rotation. No electronic excitations or nuclear spin statistics.
    energies : array-like
        Internal vibrational mode energies in eV. Supply exactly 3N - 6 for
        a nonlinear molecule, 3N - 5 for a linear one or none for an atom.
        A vibration result can project these from the full Hessian.
    temperature, pressure : float or array-like
        Positive temperatures in K and pressures in Pa. Inputs broadcast
        together. The pressure default is 1 bar.
    geometry : {"auto", "monatomic", "linear", "nonlinear"}
        Check against the rank of the mass-weighted rotation generators.
        The default determines the geometry from the molecule.
    symmetrynumber : int
        Positive rotational symmetry number. Default one.
    spin : float
        Electronic spin S, giving multiplicity 2S + 1. Default zero.
    potentialenergy, imaginary, zero_cutoff, raise_to
        As in :func:`harmonic_thermo`.

    Returns
    -------
    IdealGasResult
        Energies, entropy and heat capacities on the broadcast grid.
    """
    rigid, log_z, kind = _external(atoms)
    if geometry not in ("auto", kind):
        raise ValueError(f"geometry must match the {kind} structure")
    n = 3 * len(atoms) - rigid.shape[1]
    if np.shape(energies) != (n,):
        raise ValueError(f"expected {n} internal mode energies for this {kind} structure")
    sigma = number("symmetrynumber", symmetrynumber, integer=True)
    if kind == "monatomic" and sigma != 1:
        raise ValueError("a monatomic gas has symmetrynumber=1")
    s = number("spin", spin, positive=False, minimum=0.)
    if not (2 * s).is_integer():
        raise ValueError("spin must be integral or half-integral")
    t = _array("temperature", temperature)
    p = _array("pressure", pressure)
    if not p.size or not t.size or np.any(t <= 0) or np.any(p <= 0):
        raise ValueError("ideal gas needs positive temperature (K) and pressure (Pa)")
    temp, pres = np.broadcast_arrays(t.copy(), p.copy())
    # Pressure changes only the translation term. Sum vibrations on
    # the original temperature grid, without broadcasting over pressure.
    vib = _harmonic(energies, None, t, potentialenergy, imaginary, zero_cutoff, raise_to)
    external = .5 * rigid.shape[1]
    kt = units.kB * t
    standard = (log_z + np.log((2 * s + 1) / sigma) + (external + 1) * (np.log(units.kB) + np.log(t))
                - np.log(units.GPa * 1.e-9))
    log_q = standard - np.log(p)
    entropy = vib.entropy + units.kB * (log_q + external + 1)
    u = vib.internal_energy + external * kt
    h = u + kt
    cv = vib.cv + external * units.kB
    g = vib.helmholtz_energy - kt * log_q

    def grid(a):
        return _value(np.broadcast_to(a, temp.shape))

    return IdealGasResult(grid(temp), grid(u), grid(entropy), grid(g - kt), grid(cv),
                          vib.zero_point_energy, vib.mode_weight, vib.zero_modes, vib.imaginary_modes,
                          vib.raised_modes, grid(pres), kind, grid(h), grid(g), grid(cv + units.kB))


def _weights(weights, n):
    w = np.ones(n) if weights is None else _array("weights", weights)
    if w.shape != (n,) or np.any(w < 0) or not np.any(w > 0):
        raise ValueError(f"expected {n} nonnegative weights with positive total weight")
    return w


def _trapezoid(energies, dos, cutoff):
    x, y = _array("energies", energies), _array("dos", dos)
    if (x.ndim != 1 or y.shape != x.shape or np.any(x < 0) or np.any(np.diff(x) <= 0)
            or np.any(y < 0)):
        raise ValueError("a sampled DOS needs increasing nonnegative energies and nonnegative densities")
    # The acoustic origin is singular for the oscillator entropy. As for
    # ASE CrystalThermo, integrate from the first retained positive sample.
    start = int(np.searchsorted(x, cutoff, side="right"))
    if len(x) - start < 2:
        raise ValueError("the sampled DOS must retain at least two positive energy samples")
    dx = .5 * np.diff(x[start:])
    widths = np.zeros_like(x)
    widths[start:-1] = dx
    widths[start + 1:] += dx
    return _weights(y * widths, len(x))


def crystal_thermo(energies, temperature, *, weights=None, dos=None, potentialenergy=0., formula_units=1,
                   imaginary="raise", zero_cutoff=1.e-7):
    """Harmonic crystal properties from a weighted mesh, raw modes or sampled DOS.

    Parameters
    ----------
    energies : array-like
        Signed phonon energies in eV. For a two-dimensional array each row
        is one q-point, with one column per branch. A one-dimensional array
        contains individual modes or the energy grid of a sampled DOS.
    temperature : float or array-like
        Temperature in K, including zero.
    weights : array-like, optional
        For a mesh, relative weights of the q-points (normalised here).
        For a flat spectrum, absolute weights per mode, such as the weights
        of a raw DOS. Defaults to equal q-point weights or unit mode weights.
    dos : array-like, optional
        Density of states in modes per eV per cell at strictly increasing
        nonnegative energies. Trapezoidal integration starts at the first
        retained energy. Omit weights when supplying a density.
    potentialenergy : float
        Static energy of the input cell in eV.
    formula_units : int
        Formula units per input cell. All extensive values are divided
        by this number, including static energy and mode weight.
    imaginary : {"raise", "ignore"}
        Reject or omit unstable modes. Remaining weights are unchanged.
    zero_cutoff : float
        Omit energies of magnitude at most this tolerance in eV.

    Returns
    -------
    ThermoResult
        Harmonic results per formula unit, or per cell with the default divisor.
    """
    e = np.asarray(energies)
    if e.ndim not in (1, 2) or not e.size:
        raise ValueError("expected a nonempty flat spectrum or (q-points, branches) array")
    units_per_cell = number("formula_units", formula_units, integer=True)
    energy = number("potentialenergy", potentialenergy, positive=False)
    cutoff = number("zero_cutoff", zero_cutoff, positive=False, minimum=0.)
    if dos is not None:
        if weights is not None:
            raise ValueError("supply either weights or a sampled dos")
        w = _trapezoid(e, dos, cutoff)
    elif e.ndim == 2:
        w = _weights(weights, len(e))
        w = w / w.max()
        w = np.repeat(w / w.sum(), e.shape[1])
    else:
        w = _weights(weights, len(e))
    return _harmonic(e.ravel(), w / units_per_cell, temperature, energy / units_per_cell,
                     imaginary, cutoff, 0.)


@dataclass(frozen=True)
class QuasiHarmonicResult:
    """Equilibrium properties from a sequence of fixed-volume spectra.

    Units are K, GPa for input pressure, Angstrom³ for volume, eV for
    energies, eV/K for entropy and heat capacities, eV/Angstrom³ for the
    isothermal bulk modulus and inverse K for volumetric expansion. Each
    property has the broadcast shape of temperature and pressure.
    """

    temperature: _Value
    pressure_gpa: _Value
    volume: _Value
    bulk_modulus: _Value
    thermal_expansion: _Value
    gibbs_energy: _Value
    helmholtz_energy: _Value
    internal_energy: _Value
    enthalpy: _Value
    entropy: _Value
    cv: _Value
    cp: _Value


def fit_quasiharmonic(volumes, curves, *, pressure_gpa=0., eos="birchmurnaghan"):
    """Fit a common volume series across a temperature and pressure grid.

    Parameters
    ----------
    volumes : array-like
        At least four distinct positive cell volumes in Angstrom³. For
        energies per formula unit, supply volumes per formula unit too.
    curves : iterable of ThermoResult
        One harmonic result per volume on the same temperature grid,
        including static energies. Use the same stable phase, composition,
        mesh and mode policy for each volume.
    pressure_gpa : float or array-like
        External pressure in GPa, positive in compression. Broadcasts
        against the temperature grid.
    eos : {"sj", "birchmurnaghan"}
        As for :func:`turbomace.scans.fit_eos`. Fit F(V,T) once, then
        minimise with the exact PV term. A minimum outside the interval raises an
        error identifying the first failing flat grid index.

    Returns
    -------
    QuasiHarmonicResult
        Equilibrium thermal properties. The entropy slope gives the
        expansion coefficient analytically at each grid point.
    """
    from .scans import _pressure_minimum, _volume_fit

    v = _array("volumes", volumes)
    curves = list(curves)
    if (v.shape != (len(curves),) or not curves
            or not all(isinstance(c, ThermoResult) and not isinstance(c, IdealGasResult) for c in curves)):
        raise ValueError("supply one fixed-volume harmonic result per volume")
    t = _array("temperature", curves[0].temperature)
    if any(not np.array_equal(t, c.temperature) for c in curves):
        raise ValueError("every volume must use the same temperature grid")
    pressure = _array("pressure_gpa", pressure_gpa)
    if not pressure.size:
        raise ValueError("empty pressure grid")
    temp, p = np.broadcast_arrays(t.copy(), pressure.copy())
    # Fit F, S and Cv with one volume matrix, independent of pressure.
    data = np.stack([[c.helmholtz_energy, c.entropy, c.cv] for c in curves]).reshape(len(v), -1)
    coeff, centre, scale, power = _volume_fit(v, data, eos)
    f, s, cv = coeff.reshape((4, 3, *t.shape)).swapaxes(0, 1)
    z, u, volume, bulk = _pressure_minimum(f, centre, scale, power, p * units.GPa)

    def evaluate(a):
        return ((a[3] * z + a[2]) * z + a[1]) * z + a[0]

    helmholtz, entropy, heat = evaluate(f), evaluate(s), evaluate(cv)
    gibbs = helmholtz + p * units.GPa * volume
    ds_dz = (3 * s[3] * z + 2 * s[2]) * z + s[1]
    # Differentiating the stationarity condition gives B alpha = dS/dV.
    expansion = -ds_dz * power * u / (volume * scale * bulk)
    cp = heat + temp * volume * bulk * expansion**2
    return QuasiHarmonicResult(*map(_value, (temp, p, volume, bulk, expansion, gibbs, helmholtz,
                                            helmholtz + temp * entropy, gibbs + temp * entropy,
                                            entropy, heat, cp)))


def quasiharmonic_thermo(phonons, temperature, *, kpts=(10, 10, 10), pressure_gpa=0., formula_units=1,
                         eos="birchmurnaghan", zero_cutoff=1.e-7, method="auto"):
    """Fit equilibrium properties from complete phonon results at different volumes.

    Parameters
    ----------
    phonons : iterable of PhononResult
        One result per volume of the same crystal with the same species
        and masses. Each static input-cell energy is included once.
    temperature : float or array-like
        Nonnegative temperatures in K.
    kpts, formula_units, zero_cutoff, method
        Mesh, extensive units and mode options as for
        :meth:`turbomace.phonons.PhononResult.thermochemistry`.
    pressure_gpa, eos
        Pressure grid and equation of state as for :func:`fit_quasiharmonic`.

    Returns
    -------
    QuasiHarmonicResult
        Equilibrium properties per formula unit or per cell with the default divisor.
    """
    results = list(phonons)
    if len(results) < 4:
        raise ValueError("at least four phonon results are required")
    n = number("formula_units", formula_units, integer=True)
    ref = results[0].atoms
    for r in results:
        if (not np.array_equal(r.atoms.numbers, ref.numbers)
                or not np.array_equal(r.atoms.get_masses(), ref.get_masses())):
            raise ValueError("quasiharmonic cells must have matching species and masses")
    volumes = np.array([r.atoms.get_volume() for r in results]) / n
    curves = []
    for i, r in enumerate(results):
        try:
            curves.append(r.thermochemistry(temperature, kpts=kpts, formula_units=n,
                                            zero_cutoff=zero_cutoff, method=method))
        except ValueError as exc:
            msg = f"phonon result {i} at volume {volumes[i]:.8g} Angstrom³ per formula unit"
            raise ValueError(f"{msg}: {exc}") from exc
    return fit_quasiharmonic(volumes, curves, pressure_gpa=pressure_gpa, eos=eos)


@dataclass(frozen=True)
class HarmonicRateResult:
    """Harmonic transition-state rates for a fixed set of vibrational coordinates.

    The static, zero-point corrected and free-energy barriers are in eV.
    ``rate`` includes quantised stable oscillators. ``classical_rate`` is
    the Vineyard rate with the temperature-independent ``prefactor``.
    Both rates and the prefactor include the path multiplicity and use
    inverse seconds. The logarithms refer to the same units and remain
    useful for rare events when exponentiation underflows. ``zero_modes``
    counts the modes omitted at each of the two stationary points.
    """

    temperature: _Value
    barrier: float
    zero_point_barrier: float
    free_energy_barrier: _Value
    prefactor: float
    classical_rate: _Value
    rate: _Value
    log_classical_rate: _Value
    log_rate: _Value
    zero_modes: int


def harmonic_tst(minimum_modes, saddle_modes, temperature, *, barrier, zero_cutoff=0., multiplicity=1):
    """Compute classical and quantised harmonic transition-state rates in log space.

    Parameters
    ----------
    minimum_modes, saddle_modes : array-like
        Mode energies (eV) on the same fixed degrees of freedom. Include the
        single unstable mode of the saddle as a negative or imaginary energy.
        The minimum must have no instability. These spectra may come from
        :meth:`turbomace.vibrations.VibrationResult.get_energies`.
    temperature : float or array-like
        Positive temperature in K.
    barrier : float
        Saddle energy minus minimum energy in eV, before zero-point corrections.
    zero_cutoff : float
        Omit modes up to this absolute energy in eV at both structures. The
        same number must be omitted. Default zero. Check the eigenvectors to
        ensure the omitted modes represent the same motions.
    multiplicity : int
        Number of equivalent escape paths from the minimum. Default one.

    Returns
    -------
    HarmonicRateResult
        Rates assuming unit transmission without tunnelling or recrossing.
        The active coordinates should be bound. No free-molecule rotation,
        translation, electronic degeneracy or gas standard-state factors
        are included.
    """
    t = _array("temperature", temperature)
    kt = units.kB * t
    if not t.size or not np.all(kt > 0):
        raise ValueError("temperature must contain positive values in K")
    barrier = number("barrier", barrier, positive=False, minimum=0.)
    paths = count("multiplicity", multiplicity)
    reactant, _, zeros, unstable, _ = _spectrum(minimum_modes, None, "ignore", zero_cutoff, 0.)
    saddle, _, ts_zeros, ts_unstable, _ = _spectrum(saddle_modes, None, "ignore", zero_cutoff, 0.)
    if unstable:
        raise ValueError("minimum has an imaginary mode above zero_cutoff")
    if ts_unstable != 1:
        raise ValueError("saddle must have exactly one imaginary mode above zero_cutoff")
    if zeros != ts_zeros or len(reactant) != len(saddle) + 1:
        raise ValueError("minimum and saddle need matching mode counts and zero modes")

    # One signed spectrum cancels common modes before summation. The
    # remaining multiplicities sum to -1, leaving one frequency in the
    # prefactor. No product of many small mode energies is formed.
    eps, inverse = np.unique(np.concatenate((reactant, saddle)), return_inverse=True)
    indices = inverse.ravel()
    diff = (np.bincount(indices[len(reactant):], minlength=len(eps))
            - np.bincount(indices[:len(reactant)], minlength=len(eps)))
    keep = diff != 0
    eps, diff = eps[keep], diff[keep].astype(float)
    corrected = barrier + .5 * (diff @ eps)
    thermal = _sum_modes(eps, diff, t.ravel(), free_only=True)[1].reshape(t.shape)
    free = corrected + kt * thermal
    h = 2 * np.pi * units.hbar / units.second
    scale = np.log(paths) - np.log(h)
    log_prefactor = scale - diff @ np.log(eps)
    log_classical = log_prefactor - barrier / kt
    log_rate = scale + np.log(kt) - free / kt
    with np.errstate(under="ignore", over="ignore"):
        return HarmonicRateResult(_value(t.copy()), barrier, float(corrected), _value(free),
                                  float(np.exp(log_prefactor)), _value(np.exp(log_classical)),
                                  _value(np.exp(log_rate)), _value(log_classical), _value(log_rate), zeros)
