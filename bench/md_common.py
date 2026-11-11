"""Ensemble and unit translation shared by the MD comparison benchmarks.

Trajectory initialisation, centre-of-mass treatment, timing and result collection
stay in each benchmark because their protocols differ.
"""

TS_INTEGRATORS = {"nve": "nve", "nvt_langevin": "nvt_langevin", "nvt_bussi": "nvt_vrescale"}


def turbomace_ensemble(name, friction=0.01, tau=100.0):
    """The turbomace.md ensemble object of a benchmark label (``nve``, ``nvt_langevin``, ``nvt_bussi``)."""
    from turbomace.md import NVE, NVT, Bussi, Langevin

    if name == "nve":
        return NVE()
    if name == "nvt_langevin":
        return NVT(Langevin(friction=friction))
    if name == "nvt_bussi":
        return NVT(Bussi(tau=tau))
    raise ValueError(f"unknown ensemble label {name!r}")


def torchsim_md_options(name, timestep, friction, tau):
    """Translate femtoseconds and inverse femtoseconds to torch-sim's ps units."""
    import torch_sim as ts

    options = {"integrator": getattr(ts.Integrator, TS_INTEGRATORS[name]), "timestep": timestep * 1e-3}
    if name == "nvt_langevin":
        options["gamma"] = friction * 1e3
    elif name == "nvt_bussi":
        options["tau"] = tau * 1e-3
    return options


def ase_dynamics(atoms, name, *, timestep, temperature, friction, tau, rng):
    """Construct the ASE integrator; velocities and RNG ownership remain with the caller."""
    from ase import units
    from ase.md.bussi import Bussi
    from ase.md.langevin import Langevin
    from ase.md.verlet import VelocityVerlet

    dt = timestep * units.fs
    if name == "nve":
        return VelocityVerlet(atoms, timestep=dt)
    if name == "nvt_langevin":
        return Langevin(atoms, timestep=dt, temperature_K=temperature, friction=friction / units.fs, rng=rng)
    return Bussi(atoms, timestep=dt, temperature_K=temperature, taut=tau * units.fs, rng=rng)
