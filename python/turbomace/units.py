"""Physical constants and unit conversions in the convention of :mod:`ase.units` (#58).

Lengths are in Angstrom, energies in eV and masses in atomic mass units; time is ASE's internal unit
``Angstrom * sqrt(amu / eV)`` (about 10.18 fs), in which a force in eV/Angstrom divided by a mass in amu is an
acceleration. User-facing timesteps and relaxation times are femtoseconds and are converted with :data:`fs`.
The values follow from the CODATA 2014 constants, ASE's default, so they agree with ``ase.units`` without
importing ASE.

The path-integral code (:mod:`turbomace.pimd`) takes every conversion from here: ``hbar`` in eV times internal
time for the ring-polymer spring frequency ``omega_P = P kB T / hbar``, ``kB`` for temperatures and ``fs`` for
timesteps. ``eV_to_kJmol`` is ASE's kJ/mol per eV, for users; the PLUMED interface uses PLUMED's own eV instead
(:data:`turbomace.pimd.plumed.PLUMED_EV_KJMOL`).

The molecular dynamics (:mod:`turbomace.md`, and its domain-decomposed driver) takes its units from
:mod:`ase.units` on purpose (only :mod:`turbomace.md.swap` takes ``kB`` from here): these values agree with
ASE's only to about 1e-15 relative, and MD trajectories and their golden fixtures were recorded with ASE's, to
the last bit.
"""

from math import pi, sqrt

__all__ = ["Angstrom", "GPa", "J", "amu", "eV", "eV_to_kJmol", "fs", "hbar", "kB", "kJ_per_mol", "nm", "ps",
           "second"]

# CODATA 2014 (SI)
_hplanck = 6.626070040e-34  # J s
_e = 1.6021766208e-19  # C
_k = 1.38064852e-23  # J/K
_Nav = 6.022140857e23  # 1/mol
_amu = 1.660539040e-27  # kg
_hbar = _hplanck / (2 * pi)

Angstrom = 1.0  #: one angstrom in internal length units
nm = 10.0  #: one nanometre in angstroms
eV = 1.0  #: one electronvolt in internal energy units
amu = 1.0  #: one atomic mass unit in internal mass units
J = 1.0 / _e  #: one joule in eV
second = 1e10 * sqrt(_e / _amu)  #: one second in internal time units
fs = 1e-15 * second  #: one femtosecond in internal time units
ps = 1e-12 * second  #: one picosecond in internal time units
kB = _k / _e  #: Boltzmann constant, eV/K
hbar = _hbar * J * second  #: reduced Planck constant, eV x internal time
kJ_per_mol = 1000.0 * J / _Nav  #: one kJ/mol in eV
eV_to_kJmol = 1.0 / kJ_per_mol  #: kJ/mol per eV (about 96.4853)
GPa = 1e9 * J / 1e30  #: one GPa in eV/Angstrom^3
