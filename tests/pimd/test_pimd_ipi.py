"""Statistical agreement with i-PI for the same potential (NPT).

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
            pressure=None, tau_p=None, properties=None, bead_positions=False, fixed_atoms=(), serve_model=False):
    """Run i-PI on ``atoms`` with forces from ``calc``, or from ``clients`` ``turbomace-ipi`` processes for the model
    ``calc`` (a path) instead; ``(potential, kinetic_cv)`` series (eV). With ``pressure`` (GPa), an isotropic NPT run
    (i-PI's Bussi-Zykova-Parrinello barostat with time constant ``tau_p`` fs) in ``atoms``' cubic cell instead:
    ``(potential, volume, pressure_cv)`` series (eV, A^3, GPa)."""
    from ase.calculators.socketio import SocketClient

    address = f"tm_pimd_{os.getpid()}_{beads}"
    box = "50.0 50.0 50.0" if not atoms.pbc.all() else " ".join(f"{x:.12f}" for x in atoms.cell.lengths())
    lines = [str(len(atoms)), f"# CELL(abcABC): {box} 90.0 90.0 90.0 positions{{angstrom}} cell{{angstrom}}"]
    lines += [f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions)]
    (tmp_path / "init.xyz").write_text("\n".join(lines) + "\n")
    template = _INPUT if pressure is None else _NPT_INPUT
    import xml.etree.ElementTree as ET

    xml = ET.fromstring(template.format(stride=stride, steps=steps, seed=seed, address=address,
                                        beads=beads, temperature=temperature, timestep=timestep, tau=tau,
                                        pressure=pressure, tau_p=tau_p))
    if properties:
        xml.find("output/properties").text = "[" + ", ".join(properties) + "]"
    if bead_positions:
        ET.SubElement(xml.find("output"), "trajectory", filename="positions", stride=str(stride),
                      format="xyz").text = "positions{angstrom}"
    if fixed_atoms:
        ET.SubElement(xml.find("system/motion"), "fixatoms").text = str(list(fixed_atoms))
    ET.ElementTree(xml).write(tmp_path / "input.xml")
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
            elif serve_model:
                from turbomace.ipi import serve

                stats = serve(calc, atoms, unixsocket=address, timeout=60)
                assert stats.requests > 0
                proc.wait(timeout=60)
            else:
                client_atoms = atoms.copy()
                client_atoms.calc = calc
                SocketClient(unixsocket=address).run(client_atoms, use_stress=bool(atoms.pbc.all()))  # virial
                proc.wait(timeout=1200)
        finally:
            if proc.poll() is None:
                proc.kill()
    data = np.loadtxt(tmp_path / "sim.out")
    if properties:
        return np.atleast_2d(data)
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
@pytest.mark.parametrize("client", ["cli", "cpu", pytest.param("hip:0", marks=pytest.mark.hip)])
def test_turbomace_ipi_client_serves_the_model_energy(tmp_path, client):
    """``turbomace-ipi`` answers i-PI with the model: i-PI starts every bead on the input geometry, so its
    potential at step 0 is the model's energy there (to the unit conversions and i-PI's printed digits)."""
    from ase.build import molecule

    import turbomace

    atoms = molecule("H2O")
    model = os.environ["TM_PIMD_MODEL"]
    if client == "cli":
        v_ipi, _ = run_ipi(tmp_path, atoms, model, 4, 300.0, 0.25, 2, 20.0, stride=1, clients=2)
    else:
        tm = turbomace.load(model, device=client)
        v_ipi, _ = run_ipi(tmp_path, atoms, tm, 4, 300.0, 0.25, 2, 20.0, stride=1, serve_model=True)
    e = turbomace.load(os.environ["TM_PIMD_MODEL"]).compute([atoms])["energy"][0]
    # 1e-6 relative: the socket protocol is in atomic units, and ASE's and i-PI's Hartree differ at about 1e-7
    assert v_ipi[0] == pytest.approx(e, rel=1e-6)


@needs_ipi
@pytest.mark.skipif(not os.environ.get("TM_PIMD_MODEL"), reason="set TM_PIMD_MODEL to a .tmace model")
def test_water_agrees_with_ipi(tmp_path):
    """A water molecule with a MACE model at P = 32 and 300 K: i-PI served by four ``turbomace-ipi`` clients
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
    """LJ argon (32 atoms, 60 K, 0.2 GPa) at P = 4: ``CentroidBarostat`` (stochastic cell rescaling of the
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


@needs_ipi
@pytest.mark.skipif(not os.environ.get("TM_PIMD_MODEL"), reason="set TM_PIMD_MODEL to a water .tmace model")
@pytest.mark.parametrize("fix_oxygen", [False, True])
def test_water_estimators_on_ipi_paths(tmp_path, fix_oxygen):
    """Compare the instantaneous estimators on identical noncollapsed P=32 water paths."""
    from ase.build import molecule
    from ase.constraints import FixAtoms
    from ase.io import read

    import turbomace
    from turbomace import units
    from turbomace.ase import TurboMACECalculator
    from turbomace.pimd.isotopes import _td_delta_v_atoms

    model = turbomace.load(os.environ["TM_PIMD_MODEL"], device="cpu")
    atoms = molecule("H2O")
    atoms.set_cell(np.eye(3) * 6.5)
    atoms.center()
    atoms.pbc = True
    beads, T = 32, 300.
    alpha, atom = 1.1, 1
    properties = ["step", "pressure_cv{gigapascal}", "kinetic_tens{electronvolt}(atom=1)",
                  "isotope_tdfep(alpha=1.1;atom=1)", "isotope_zetatd(alpha=1.1;atom=1)",
                  "kinetic_md{electronvolt}(nm=0)"]
    data = run_ipi(tmp_path, atoms, TurboMACECalculator(model), beads, T, .25, 8, 10., stride=4,
                   properties=properties, bead_positions=True, fixed_atoms=[0] if fix_oxygen else [])
    files = sorted(tmp_path.glob("sim.positions_*.xyz"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    paths = np.stack([[a.positions for a in read(p, ":", format="xyz")] for p in files], axis=1)
    assert paths.shape == (len(data), beads, len(atoms), 3)
    if fix_oxygen:
        np.testing.assert_allclose(paths[:, :, 0] - paths[0, 0, 0], 0., atol=1e-12)
        atoms.positions[0] = paths[0, 0, 0]  # i-PI XYZ output precision
        atoms.set_constraint(FixAtoms(indices=[0]))
    # Ignore the collapsed initial condition; compare pressure, the six kinetic tensor entries of H,
    # and the log and exponential weights of that same site's thermodynamic isotope perturbation.
    assert paths[-1].std(axis=0).max() > .01
    for q, row in zip(paths[1:], data[1:]):
        r = pimd(atoms, model, initial_beads=[q], steps=0, beads=beads, temperature=T, log_stress=not fix_oxygen,
                 kinetic_cv_tensors=True, trajectory_interval=1)
        tensor = r.kinetic_cv_tensors[0, atom]
        # i-PI retains the instantaneous centroid kinetic energy in pressure_cv.
        # Integrating out the centroid momenta gives the ideal term in TurboMACE.
        centroid_kinetic = row[-1] / beads
        thermal = 1.5 * len(atoms) * units.kB * T
        ipi_pressure = row[1] + 2 * (thermal - centroid_kinetic) / (3 * atoms.get_volume() * units.GPa)
        if not fix_oxygen:
            np.testing.assert_allclose(r.log["pressure_cv"][0], ipi_pressure, atol=3e-4)
        np.testing.assert_allclose(tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]], row[2:8], atol=4e-6)
        # i-PI uses its own atomic masses/constants and writes coordinates to text.
        m0 = atoms.get_masses()
        m1 = m0.copy()
        m1[atom] *= alpha
        h = _td_delta_v_atoms(q[None], m0, m1, T, r.config)[0, atom] / (units.kB * T)
        np.testing.assert_allclose(h, row[8], rtol=.001)
        # i-PI's direct ratio includes the internal modes' mass normalization.
        np.testing.assert_allclose(alpha ** (1.5 * (beads - 1)) * np.exp(-h), row[-2], rtol=.001)


@needs_ipi
@pytest.mark.skipif(not os.environ.get("TM_PIMD_MODEL"), reason="set TM_PIMD_MODEL to a water .tmace model")
def test_periodic_water_pressure_in_independent_ensembles(tmp_path):
    """Short 32-bead fixed-volume pressure comparison for four periodic waters at 1 g/cm³."""
    from ase.build import molecule

    import turbomace
    from turbomace import units
    from turbomace.ase import TurboMACECalculator

    model = turbomace.load(os.environ["TM_PIMD_MODEL"], device="cpu")
    water = molecule("H2O")
    length = (4 * water.get_masses().sum() / .602214076)**(1/3)
    centres = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) + .25
    atoms = Atoms(cell=[length] * 3, pbc=True)
    for i, centre in enumerate(centres):
        copy = water.copy()
        copy.positions -= copy.positions[0]
        copy.rotate(109.5 * i, [1., 1., 0.])
        copy.translate(length * centre)
        atoms += copy
    steps, beads, stride, T = 384, 32, 2, 300.
    ipi = run_ipi(tmp_path, atoms, TurboMACECalculator(model), beads, T, .4, steps, 10., stride, seed=24678,
                  properties=["step", "pressure_cv{gigapascal}", "kinetic_md{electronvolt}(nm=0)"])
    # Integrate out the i-PI centroid momentum, matching the fixed-cell estimator in TurboMACE.
    ideal = 1.5 * len(atoms) * units.kB * T
    pressure = ipi[:, 1] + 2 * (ideal - ipi[:, 2] / beads) / (3 * atoms.get_volume() * units.GPa)
    result = pimd(atoms, model, steps=steps, beads=beads, temperature=T, timestep=.4, thermostat=PILE(10.),
                  log_interval=stride, init="classical", log_stress=True, seed=1243)
    agree(result.log["pressure_cv"], pressure, discard=steps // (3 * stride), rel=0.)


@needs_ipi
@pytest.mark.skipif(not os.environ.get("TM_PIMD_MODEL"), reason="set TM_PIMD_MODEL to a water .tmace model")
def test_water_tensor_in_independent_ensembles(tmp_path):
    """Independent finite-P water ensembles, compared in the rotating H-O-H frame."""
    from ase.build import molecule
    from ase.io import read

    import turbomace
    from turbomace.ase import TurboMACECalculator
    from turbomace.pimd.estimators import bond_frame

    model = turbomace.load(os.environ["TM_PIMD_MODEL"], device="cpu")
    atoms = molecule("H2O")
    steps, beads, stride = 1200, 4, 4
    data = run_ipi(tmp_path, atoms, TurboMACECalculator(model), beads, 300., .4, steps, 10., stride,
                   seed=31415, properties=["step", "kinetic_tens{electronvolt}(atom=1)"], bead_positions=True)
    paths = sorted(tmp_path.glob("sim.positions_*.xyz"))
    assert len(paths) == beads
    centroid = np.mean([[a.positions for a in read(path, ":", format="xyz")] for path in paths], axis=0)
    # The i-PI output order is xx, yy, zz, xy, xz, yz. Keep the same atom order as the centroid.
    row, col = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
    tensor = np.zeros((len(data), len(atoms), 3, 3))
    tensor[:, 1, row, col] = tensor[:, 1, col, row] = data[:, 1:]
    reference = bond_frame(tensor, centroid, atom=1, bonded=0, plane=2)
    result = pimd(atoms, model, beads=beads, temperature=300., timestep=.4, steps=steps, thermostat=PILE(10.),
                  trajectory_interval=stride, kinetic_cv_tensors=True, seed=215)
    actual = bond_frame(result.kinetic_cv_tensors, result.trajectory, atom=1, bonded=0, plane=2)
    for i, j in zip(row, col):
        agree(actual[:, i, j], reference[:, i, j], discard=steps // (4 * stride), rel=0.)


@needs_ipi
def test_fixed_atoms_in_independent_ensembles(tmp_path):
    """The mobile H in a fixed H + mobile H harmonic system agrees with i-PI fixatoms."""
    from ase.constraints import FixAtoms

    atoms = Atoms("H2", positions=[[0.3, 0., 0.], [0., 0., 0.]])
    k, steps, beads, stride = 2.0, 6400, 4, 4
    reference = run_ipi(tmp_path, atoms, trap_calculator(k), beads, 300., .5, steps, 12., stride,
                        seed=2701, properties=["step", "potential{electronvolt}", "kinetic_tens{electronvolt}(atom=1)"],
                        fixed_atoms=[0])
    atoms.set_constraint(FixAtoms(indices=[0]))
    result = pimd(atoms, HarmonicTrap(k), beads=beads, steps=steps, timestep=.5, temperature=300.,
                  thermostat=PILE(12.), log_interval=stride, trajectory_interval=stride, init="free",
                  kinetic_cv_tensors=True, seed=413)
    discard = steps // (4 * stride)
    site_energy = 0.5 * k * np.sum(atoms.positions[0]**2)
    agree(result.log["potential"] - site_energy, reference[:, 1] - site_energy, discard, 0.)
    mobile_kinetic = result.kinetic_cv_tensors[:, 1].trace(axis1=1, axis2=2)
    agree(mobile_kinetic, reference[:, 2:5].sum(axis=1), discard, 0.)


def _trap_delta_f(P, k, T, m0, m1):
    """Exact finite-P free energy of moving one atom in an isotropic 3D trap ``k`` from mass ``m0`` to ``m1`` (eV)."""
    from turbomace import units

    beta = 1.0 / (units.kB * T)
    wk2 = (2 * P / (beta * units.hbar) * np.sin(np.pi * np.arange(P) / P)) ** 2
    return 1.5 / beta * np.sum(np.log((k / m1 + wk2) / (k / m0 + wk2)))


@needs_ipi
def test_isotope_td_fep_agrees_with_ipi(tmp_path):
    """#528: i-PI's thermodynamic direct estimator of an isotope substitution, ``isotope_zetatd(alpha;atom)``, and
    ``isotope_fep(..., method="td")`` from TurboMACE's own run give the H -> D free energy of a hydrogen in a
    harmonic trap (P = 8, 300 K). Each agrees with the exact finite-P value for its hydrogen mass (i-PI's 1.00794,
    ASE's 1.008) within four standard errors, and the two agree with each other within four combined errors.

    i-PI's third column is the ratio of the internal-mode partition functions: at its first frame (no excess spring
    energy) it is ``alpha^(3 (P - 1)/2)`` exactly, so the free energy is ``-(3/2) kT ln(alpha) - kT ln <column>``,
    the centroid's classical term added."""
    from turbomace import units
    from turbomace.pimd import isotope_fep

    P, T, k, md = 8, 300.0, 1.0, 2.01410178
    kt = units.kB * T
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    m_ipi = 1.00794
    alpha = md / m_ipi
    data = run_ipi(tmp_path, atoms, trap_calculator(k), P, T, timestep=0.25, steps=80000, tau=50.0, stride=4,
                   properties=["step", f"isotope_zetatd(alpha={alpha!r};atom=0)"])
    assert data[0, 1] == 0.0 and data[0, 3] == pytest.approx(alpha ** (1.5 * (P - 1)), rel=1e-6)
    z = data[1000:, 3]  # after 1 ps (stride 4 x 0.25 fs)
    mean, err, _ = mean_and_error(z)
    ipi = -1.5 * kt * np.log(alpha) - kt * np.log(mean)
    ipi_err = kt * err / mean
    exact_ipi = _trap_delta_f(P, k, T, m_ipi, md)
    ours = isotope_fep(atoms, HarmonicTrap(k), {"H": md}, beads=P, temperature=T, replicas=16, steps=4000,
                       discard=200.0, trajectory_interval=5, timestep=0.5, seed=1, method="td")
    exact_ours = _trap_delta_f(P, k, T, atoms.get_masses()[0], md)
    print(f"i-PI {ipi:.6f} +- {ipi_err:.6f} (exact {exact_ipi:.6f}); TurboMACE {ours.delta_f:.6f} +- "
          f"{ours.error:.6f} (exact {exact_ours:.6f})")
    assert abs(ipi - exact_ipi) < 4 * ipi_err
    assert abs(ours.delta_f - exact_ours) < 4 * ours.error
    assert abs(ours.delta_f - ipi) < 4 * np.hypot(ours.error, ipi_err) + abs(exact_ours - exact_ipi)
    assert 4 * max(ipi_err, ours.error) < abs(exact_ours - ours.delta_f_classical)  # the quantum part is resolved
