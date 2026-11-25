"""Statistical agreement with i-PI for the same potential (#59, NPT #65).

i-PI is a black-box reference: we write its documented XML input, run its ``i-pi`` executable and serve its force
requests with ASE's socket client and an ASE calculator of the same potential. Set ``TM_IPI`` to the ``i-pi``
executable (e.g. ``.conda/ref/bin/i-pi``, a venv with ``pip install ipi``); ``TM_PIMD_MODEL`` to a ``.tmace`` model
adds the molecular comparison (MACE-OFF23 small on a water molecule).
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, trap_calculator
from support.relax_helpers import LJCalculator, LJModel, thermal_argon
from turbomace.pimd import PILE, CentroidBarostat, mean_and_error, pimd

pytestmark = pytest.mark.slow
IPI = os.environ.get("TM_IPI")
needs_ipi = pytest.mark.skipif(not IPI or not Path(IPI).exists(), reason="set TM_IPI to an i-pi executable")

_INPUT = """<simulation verbosity='low'>
  <output prefix='sim'>
    <properties stride='{stride}' filename='out'> [ step, potential{{electronvolt}}, kinetic_cv{{electronvolt}},
      temperature{{kelvin}} ] </properties>
  </output>
  <total_steps>{steps}</total_steps>
  <prng><seed>{seed}</seed></prng>
  <ffsocket name='tm' mode='unix' pbc='false'><address>{address}</address></ffsocket>
  <system>
    <initialize nbeads='{beads}'>
      <file mode='xyz' units='angstrom'> init.xyz </file>
      <velocities mode='thermal' units='kelvin'> {temperature} </velocities>
    </initialize>
    <forces><force forcefield='tm'/></forces>
    <ensemble><temperature units='kelvin'> {temperature} </temperature></ensemble>
    <motion mode='dynamics'>
      <fixcom> False </fixcom>
      <dynamics mode='nvt'>
        <timestep units='femtosecond'> {timestep} </timestep>
        <thermostat mode='pile_l'><tau units='femtosecond'> {tau} </tau><pile_lambda> 1.0 </pile_lambda></thermostat>
      </dynamics>
    </motion>
  </system>
</simulation>
"""


_NPT_INPUT = """<simulation verbosity='low'>
  <output prefix='sim'>
    <properties stride='{stride}' filename='out'> [ step, potential{{electronvolt}}, volume{{angstrom3}},
      pressure_cv{{gigapascal}} ] </properties>
  </output>
  <total_steps>{steps}</total_steps>
  <prng><seed>{seed}</seed></prng>
  <ffsocket name='tm' mode='unix' pbc='true'><address>{address}</address></ffsocket>
  <system>
    <initialize nbeads='{beads}'>
      <file mode='xyz' units='angstrom'> init.xyz </file>
      <velocities mode='thermal' units='kelvin'> {temperature} </velocities>
    </initialize>
    <forces><force forcefield='tm'/></forces>
    <ensemble>
      <temperature units='kelvin'> {temperature} </temperature>
      <pressure units='gigapascal'> {pressure} </pressure>
    </ensemble>
    <motion mode='dynamics'>
      <fixcom> False </fixcom>
      <dynamics mode='npt'>
        <barostat mode='isotropic'>
          <tau units='femtosecond'> {tau_p} </tau>
          <thermostat mode='langevin'><tau units='femtosecond'> {tau} </tau></thermostat>
        </barostat>
        <timestep units='femtosecond'> {timestep} </timestep>
        <thermostat mode='pile_l'><tau units='femtosecond'> {tau} </tau><pile_lambda> 1.0 </pile_lambda></thermostat>
      </dynamics>
    </motion>
  </system>
</simulation>
"""


def run_ipi(tmp_path, atoms, calc, beads, temperature, timestep, steps, tau, stride, seed=31415, clients=None,
            pressure=None, tau_p=None):
    """Run i-PI on ``atoms`` with forces from ``calc``, or from ``clients`` ``turbomace-ipi`` processes for the model
    ``calc`` (a path) instead; ``(potential, kinetic_cv)`` series (eV). With ``pressure`` (GPa), an isotropic NPT run
    (i-PI's Bussi-Zykova-Parrinello barostat with time constant ``tau_p`` fs) in ``atoms``' cubic cell instead:
    ``(potential, volume, pressure_cv)`` series (eV, A^3, GPa)."""
    from ase.calculators.socketio import SocketClient

    address = f"tm_pimd_{os.getpid()}_{beads}"
    box = "50.0 50.0 50.0" if pressure is None else " ".join(f"{x:.12f}" for x in atoms.cell.lengths())
    lines = [str(len(atoms)), f"# CELL(abcABC): {box} 90.0 90.0 90.0 positions{{angstrom}} cell{{angstrom}}"]
    lines += [f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions)]
    (tmp_path / "init.xyz").write_text("\n".join(lines) + "\n")
    template = _INPUT if pressure is None else _NPT_INPUT
    (tmp_path / "input.xml").write_text(template.format(stride=stride, steps=steps, seed=seed, address=address,
                                                        beads=beads, temperature=temperature, timestep=timestep,
                                                        tau=tau, pressure=pressure, tau_p=tau_p))
    sock = Path(f"/tmp/ipi_{address}")
    if sock.exists():
        sock.unlink()
    with open(tmp_path / "ipi.log", "w") as log:
        proc = subprocess.Popen([IPI, "input.xml"], cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if sock.exists():
                    break
                if proc.poll() is not None:
                    raise RuntimeError((tmp_path / "ipi.log").read_text())
                time.sleep(0.1)
            if clients:
                from ase.io import write

                write(tmp_path / "species.xyz", atoms)
                env = dict(os.environ, OMP_NUM_THREADS="1")
                procs = [subprocess.Popen([sys.executable, "-m", "turbomace.ipi", "--model", str(calc), "--structure",
                                           str(tmp_path / "species.xyz"), "--unix", address], env=env,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                         for _ in range(clients)]
                proc.wait(timeout=3600)
                for c in procs:
                    out = c.communicate(timeout=60)[0]
                    assert c.returncode == 0 and "requests" in out, out
            else:
                client_atoms = atoms.copy()
                client_atoms.calc = calc
                SocketClient(unixsocket=address).run(client_atoms, use_stress=pressure is not None)  # virial
                proc.wait(timeout=1200)
        finally:
            if proc.poll() is None:
                proc.kill()
    data = np.loadtxt(tmp_path / "sim.out")
    if pressure is not None:
        return data[:, 1], data[:, 2], data[:, 3]
    return data[:, 1], data[:, 2]


def agree(ours, theirs, discard, rel):
    a, ea, _ = mean_and_error(ours, discard)
    b, eb, _ = mean_and_error(theirs, discard)
    print(f"ours {a:.6f} +- {ea:.6f}  i-PI {b:.6f} +- {eb:.6f}")
    assert abs(a - b) < 4 * np.hypot(ea, eb) + rel * abs(b), (a, ea, b, eb)


@needs_ipi
def test_harmonic_trap_agrees_with_ipi(tmp_path):
    """Hydrogens in a harmonic trap at P = 8: potential and centroid-virial kinetic energy agree with i-PI."""
    k, T, P, dt, tau, steps = 1.0, 300.0, 8, 0.5, 20.0, 8000
    atoms = Atoms("H4", positions=[[0, 0, 0], [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]])
    v_ipi, k_ipi = run_ipi(tmp_path, atoms, trap_calculator(k), P, T, dt, steps, tau, stride=5)
    res = pimd([atoms] * 8, HarmonicTrap(k), beads=P, temperature=T, timestep=dt, steps=steps, thermostat=PILE(tau),
               log_interval=5, seed=2)
    ours_v = np.mean([r.log["potential"] for r in res], axis=0)
    ours_k = np.mean([r.log["kinetic_cv"] for r in res], axis=0)
    agree(ours_v, v_ipi, 200, 0.01)
    agree(ours_k, k_ipi, 200, 0.01)


@needs_ipi
@pytest.mark.skipif(not os.environ.get("TM_PIMD_MODEL"), reason="set TM_PIMD_MODEL to a .tmace model")
def test_turbomace_ipi_client_serves_the_model_energy(tmp_path):
    """``turbomace-ipi`` answers i-PI with the model (#145): i-PI starts every bead on the input geometry, so its
    potential at step 0 is the model's energy there (to the unit conversions and i-PI's printed digits)."""
    from ase.build import molecule

    import turbomace

    atoms = molecule("H2O")
    v_ipi, _ = run_ipi(tmp_path, atoms, os.environ["TM_PIMD_MODEL"], 4, 300.0, 0.25, 2, 20.0, stride=1, clients=2)
    e = turbomace.load(os.environ["TM_PIMD_MODEL"]).compute([atoms])["energy"][0]
    # 1e-6 relative: the socket protocol is in atomic units, and ASE's and i-PI's Hartree differ at about 1e-7
    assert v_ipi[0] == pytest.approx(e, rel=1e-6)


@needs_ipi
@pytest.mark.skipif(not os.environ.get("TM_PIMD_MODEL"), reason="set TM_PIMD_MODEL to a .tmace model")
def test_water_agrees_with_ipi(tmp_path):
    """A water molecule with a MACE model at P = 32 and 300 K: i-PI served by four ``turbomace-ipi`` clients (#145)
    and ``turbomace.pimd`` agree on the potential and the centroid-virial kinetic energy."""
    from ase.build import molecule

    import turbomace

    model = turbomace.load(os.environ["TM_PIMD_MODEL"])
    T, P, dt, tau, steps = 300.0, 32, 0.25, 20.0, 8000
    atoms = molecule("H2O")
    v_ipi, k_ipi = run_ipi(tmp_path, atoms, os.environ["TM_PIMD_MODEL"], P, T, dt, steps, tau, stride=5, clients=4)
    res = pimd([atoms] * 8, model, beads=P, temperature=T, timestep=dt, steps=steps, thermostat=PILE(tau),
               log_interval=5, seed=3)
    agree(np.mean([r.log["potential"] for r in res], axis=0), v_ipi, 400, 0.01)
    agree(np.mean([r.log["kinetic_cv"] for r in res], axis=0), k_ipi, 400, 0.01)


@needs_ipi
def test_npt_argon_agrees_with_ipi(tmp_path):
    """LJ argon (32 atoms, 60 K, 0.2 GPa) at P = 4 (#65): ``CentroidBarostat`` (stochastic cell rescaling of the
    centroids) and i-PI's Bussi-Zykova-Parrinello path-integral barostat sample the same isothermal-isobaric
    ensemble, so the mean volume, potential and centroid-virial pressure agree."""
    T, P, dt, tau, p0 = 60.0, 4, 4.0, 100.0, 0.2
    ipi_steps, steps, walkers, stride = 40000, 10000, 8, 5
    atoms = thermal_argon((2, 2, 2), T, seed=0)
    v_ipi, vol_ipi, p_ipi = run_ipi(tmp_path, atoms, LJCalculator(), P, T, dt, ipi_steps, tau, stride=stride,
                                    pressure=p0, tau_p=400.0)
    res = pimd([thermal_argon((2, 2, 2), T, seed=i) for i in range(walkers)], LJModel(), beads=P, temperature=T,
               timestep=dt, steps=steps, thermostat=PILE(tau), log_interval=stride, seed=4,
               barostat=CentroidBarostat(pressure=p0, compressibility=0.3, tau=400.0))
    discard = 400  # 10 ps of equilibration in each series
    agree(np.concatenate([r.log["volume"][discard:] for r in res]), vol_ipi[discard:], 0, 0.002)
    agree(np.concatenate([r.log["potential"][discard:] for r in res]), v_ipi[discard:], 0, 0.002)
    agree(np.concatenate([r.log["pressure_cv"][discard:] for r in res]), p_ipi[discard:], 0, 0.0)
