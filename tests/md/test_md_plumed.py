"""External PLUMED forces, output and retry boundaries in the classical driver."""

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, NaNLater
from turbomace.md import MD, NPT, NVE, NVT, CRescale, Langevin, MonteCarloBarostat, PlumedBias
from turbomace.pimd import pimd, read_colvar
from turbomace.pimd.plumed import plumed_kernel

pytest.importorskip("plumed")
pytestmark = pytest.mark.skipif(not plumed_kernel(), reason="needs PLUMED_KERNEL")


@pytest.fixture(params=["python", "native"])
def backend(request):
    if request.param == "native":
        pytest.importorskip("turbomace._plumed_native")
    return request.param


def pair():
    return Atoms("H2", positions=[[0., 0., 0.], [1.1, 0., 0.]])


def inputs(folder, i=0, extra=""):
    dat = folder / f"walker{i}.dat"
    dat.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d: DISTANCE ATOMS=1,2 NOPBC
r: RESTRAINT ARG=d AT=1 KAPPA=2
{extra}
PRINT ARG=d,r.bias FILE={folder}/col{i}
""")
    return dat


def test_classical_forces_logs_and_strain(tmp_path, backend):
    atoms = pair()
    atoms.set_cell([[5., 0, 0], [.7, 5., 0], [.3, .1, 6.]])
    atoms.pbc = True
    path = inputs(tmp_path)
    frames = []
    md = MD(HarmonicTrap(.3), ensemble=NVE(), log_stress=True)
    result = md.run(atoms, bias=PlumedBias(path, backend=backend), steps=0, callback=frames.append)
    assert result.bias == pytest.approx(.01)
    assert result.model_energy == pytest.approx(.15 * 1.1**2)
    assert result.energy == pytest.approx(result.model_energy + result.bias)
    np.testing.assert_allclose(result.atoms.get_forces()[:, 0], [.2, -.53], atol=1e-14)
    assert result.atoms.get_stress()[0] * atoms.get_volume() == pytest.approx(.53 * 1.1)
    assert result.log["bias"][0] == frames[0].bias[0] == result.bias
    one = pimd(atoms, HarmonicTrap(.3), beads=1, steps=1, bias=PlumedBias(path, backend=backend))
    assert result.bias == pytest.approx(one.log["bias"][0])


def test_metad_history_survives_failed_structure(tmp_path, backend):
    other = pair()
    other.numbers[1] = 2
    files = [inputs(tmp_path, i, f"m: METAD ARG=d SIGMA=.1 HEIGHT=.005 PACE=2 BIASFACTOR=8 FILE={tmp_path}/h{i}")
             for i in range(2)]
    result = MD(NaNLater(4), ensemble=NVE(), timestep=.2, skin=0).run(
        [pair(), other], steps=8, bias=PlumedBias(files, backend=backend))
    assert not result[0].failed and result[1].failed
    assert [len(read_colvar(tmp_path / f"col{i}")) for i in range(2)] == [9, 4]
    assert [len(read_colvar(tmp_path / f"h{i}")) for i in range(2)] == [4, 1]
    ref = MD(HarmonicTrap(1.), ensemble=NVE(), timestep=.2, skin=0).run(
        pair(), steps=8, bias=PlumedBias(files[0], backend=backend))
    np.testing.assert_allclose(result[0].atoms.positions, ref.atoms.positions, rtol=0, atol=1e-12)


def test_md_constraints_cell_and_guards(tmp_path, backend):
    from ase.constraints import FixBondLength

    p = inputs(tmp_path)
    atoms = pair()
    atoms.set_constraint(FixBondLength(0, 1))
    bias = PlumedBias(p, backend=backend)
    md = MD(HarmonicTrap(.3), ensemble=NVT(Langevin()), timestep=.2)
    result = md.run(atoms, steps=5, bias=bias)
    assert result.atoms.get_distance(0, 1) == pytest.approx(1.1)
    with pytest.raises(ValueError, match="first_step"):
        md.run(atoms, steps=2, bias=bias, first_step=5)
    atoms.set_constraint()
    atoms.set_cell(5. * np.eye(3))
    atoms.pbc = True
    npt = MD(HarmonicTrap(.3), ensemble=NPT(Langevin(), CRescale()), timestep=.2, log_interval=1)
    result = npt.run(atoms, steps=10, bias=bias)
    assert np.isfinite(result.log["pressure"]).all() and np.ptp(result.log["volume"]) > 0.
    assert len(read_colvar(tmp_path / "col0")) == 11
    with pytest.raises(ValueError, match="Monte Carlo"):
        MD(HarmonicTrap(.3), ensemble=NPT(Langevin(), MonteCarloBarostat())).run(atoms, bias=bias)


def test_model_energy_derivatives(tmp_path, backend):
    dat = tmp_path / "energy.dat"
    dat.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
e: ENERGY
d: DISTANCE ATOMS=1,2 NOPBC
r: RESTRAINT ARG=e AT=0.1 KAPPA=3
s: RESTRAINT ARG=d AT=1 KAPPA=2
PRINT ARG=e,r.bias,s.bias FILE={tmp_path}/energies FMT=%20.15f
""")
    bias = PlumedBias(dat, mode="passthrough", backend=backend)
    atoms = pair()
    atoms.set_cell(5 * np.eye(3))
    atoms.pbc = True
    model = HarmonicTrap(.3)
    md = MD(model, ensemble=NVE())
    result = md.run(atoms, bias=bias, steps=0)
    u = .15 * 1.1**2
    assert model.calls == 1
    assert read_colvar(tmp_path / "energies")["e"][0] == pytest.approx(u)
    assert result.model_energy == pytest.approx(u)
    assert result.bias == pytest.approx(1.5 * (u - .1)**2 + .01)
    f = -.33 * (1 + 3 * (u - .1)) - .2
    assert result.atoms.get_forces()[1, 0] == pytest.approx(f)
    assert result.atoms.get_stress()[0] * atoms.get_volume() == pytest.approx(-1.1*f)

    def deformed(x):
        a = atoms.copy()
        a.set_cell(atoms.cell * (1 + x), scale_atoms=True)
        return md.run(a, steps=0, bias=bias).energy

    assert (deformed(1e-6) - deformed(-1e-6)) / 2e-6 == pytest.approx(-1.1*f, abs=1e-8)
    one = pimd(atoms, model, beads=1, steps=1, bias=bias, log_stress=True)
    assert one.log["bias"][0] == pytest.approx(result.bias)
    with pytest.raises(ValueError, match="one-bead"):
        pimd(atoms, model, beads=2, steps=1, bias=bias)


def test_fixed_charges_and_energy_on_stride(tmp_path, backend):
    path = tmp_path / "q.dat"
    path.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
p: DIPOLE GROUP=1,2 NOPBC
e: ENERGY
PRINT ARG=p,e STRIDE=2 FILE={tmp_path}/charges FMT=%20.15f
""")
    md = MD(HarmonicTrap(.3), ensemble=NVE(), log_interval=1)
    bias = PlumedBias(path, mode="passthrough", charges=[-1., 1.], backend=backend)
    result = md.run(pair(), steps=4, bias=bias)
    rows = read_colvar(tmp_path / "charges")
    assert rows["p"][0] == pytest.approx(1.1)
    np.testing.assert_allclose(rows["e"], result.log["energy"][::2])
    assert np.all(result.log["bias"] == 0)
    with pytest.raises(ValueError, match="atom count"):
        md.run(pair(), steps=1, bias=PlumedBias(path, mode="passthrough", charges=[1.], backend=backend))
    with pytest.raises((ValueError, RuntimeError), match="(?i)charge"):
        md.run(pair(), steps=1, bias=PlumedBias(path, mode="passthrough", backend=backend))


def test_md_honours_plumed_stop_before_the_first_kick(tmp_path, backend):
    path = inputs(tmp_path, extra=f"COMMITTOR ARG=d BASIN_LL1=.9 BASIN_UL1=1.2 FILE={tmp_path}/basin")
    model = HarmonicTrap(.1)
    result = MD(model, ensemble=NVE(), timestep=.2, log_interval=10).run(
        pair(), steps=30, bias=PlumedBias(path, mode="passthrough", backend=backend))
    assert result.steps == 0 and model.calls == 1 and not result.failed
    np.testing.assert_array_equal(result.atoms.positions, pair().positions)
    np.testing.assert_array_equal(result.log["step"], [0])
    np.testing.assert_array_equal(read_colvar(tmp_path / "col0")["time"], [0.])
