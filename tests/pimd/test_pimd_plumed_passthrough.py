"""Passthrough PLUMED inputs (#850): unchanged files outside the managed subset, given to PLUMED as they are.

The reference is analytic: a torsion restraint (in an INCLUDEd file) plus an upper wall on a distance, neither of
which the managed subset accepts. PLUMED's bias must equal it at every logged centroid, its forces must be minus
its centroid gradient, and the walkers' COLVAR files must hold the same values.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, state_from
from turbomace.pimd import PlumedBias, pimd, read_colvar
from turbomace.pimd.plumed import plumed_kernel

torch.set_default_dtype(torch.float64)


def _has_plumed():
    try:
        import plumed  # noqa: F401
    except ImportError:
        return False
    from pathlib import Path

    k = plumed_kernel()
    return bool(k) and Path(k).exists()


pytestmark = pytest.mark.skipif(not _has_plumed(), reason="needs PLUMED's binding and kernel (PLUMED_KERNEL)")

T_AT, T_K, W_AT, W_K = 1.0, 0.05, 2.6, 0.8  # torsion restraint (rad, eV/rad^2) and upper wall (A, eV/A^2)


def chain(shift=0.0):
    return Atoms("H4", positions=[[0, 0, 0], [1.0, 0, 0], [1.4, 0.9 + shift, 0.0], [2.3, 1.0, 0.8 - shift]])


def write_input(d, extra=""):
    """A main file that INCLUDEs the torsion restraint and adds an upper wall, written to ``d``."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "torsion.dat").write_text(f"t: TORSION ATOMS=1,2,3,4\nr: RESTRAINT ARG=t AT={T_AT} KAPPA={T_K}\n")
    p = d / "plumed.dat"
    p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
INCLUDE FILE={d}/torsion.dat
d: DISTANCE ATOMS=1,4 NOPBC
uw: UPPER_WALLS ARG=d AT={W_AT} KAPPA={W_K} EXP=2 EPS=1 OFFSET=0
PRINT ARG=t,d,r.bias,uw.bias STRIDE=1 FILE={d}/COLVAR FMT=%.17g
{extra}""")
    return p


def dihedral(x):
    b0, b1, b2 = x[0] - x[1], x[2] - x[1], x[3] - x[2]
    n1, n2 = np.cross(-b0, b1), np.cross(b1, b2)
    m = np.cross(n1, b1 / np.linalg.norm(b1))
    return -np.arctan2(np.dot(m, n2), np.dot(n1, n2))  # the sign of PLUMED's TORSION


def analytic(x):
    dt = (dihedral(x) - T_AT + np.pi) % (2 * np.pi) - np.pi
    d = np.linalg.norm(x[3] - x[0])
    return 0.5 * T_K * dt ** 2 + (W_K * (d - W_AT) ** 2 if d > W_AT else 0.0)


def test_managed_policy_still_refuses_the_input(tmp_path):
    with pytest.raises(ValueError, match="INCLUDE"):
        pimd([chain()], HarmonicTrap(0.2), beads=2, steps=1, bias=PlumedBias(write_input(tmp_path)))
    with pytest.raises(ValueError, match="policy"):
        PlumedBias(write_input(tmp_path), policy="raw")
    with pytest.raises(ValueError, match="continuation is for passthrough"):
        PlumedBias(write_input(tmp_path), continuation=True)


def test_passthrough_runs_an_include_a_torsion_and_a_wall(tmp_path):
    """Two walkers, 12 steps: the logged bias is the analytic one at the logged centroids, and each COLVAR row
    holds the same values."""
    inputs = [write_input(tmp_path / f"w{w}") for w in range(2)]
    frames = []
    res = pimd([chain(), chain(0.4)], HarmonicTrap(0.2), beads=4, steps=12, temperature=300.0, timestep=0.5, seed=5,
               log_interval=1, init="free", callback=frames.append,
               bias=PlumedBias(inputs, policy="passthrough"))
    assert res[0].config["bias"]["policy"] == "passthrough" and res[0].config["bias"]["metad"] is None
    walls = 0
    for f in frames:
        for i, c in zip(f.indices, f.centroids):
            row = np.flatnonzero(res[i].log["step"] == f.step)[0]
            assert res[i].log["bias"][row] == pytest.approx(analytic(c), rel=1e-10, abs=1e-14)
            walls += np.linalg.norm(c[3] - c[0]) > W_AT
    assert walls > 0  # the wall acted on some frames
    for w in range(2):
        col = read_colvar(tmp_path / f"w{w}" / "COLVAR")
        np.testing.assert_allclose(col["r.bias"] + col["uw.bias"], res[w].log["bias"], rtol=1e-12, atol=1e-15)


def test_passthrough_forces_are_minus_the_centroid_gradient(tmp_path):
    state = state_from([chain(0.6), chain(0.1)], P=3)
    state.q += 0.05 * torch.randn(state.q.shape, generator=torch.Generator().manual_seed(1))
    bias = PlumedBias([write_input(tmp_path / f"w{w}") for w in range(2)], policy="passthrough")
    bias.setup(state, 0.5)
    try:
        E, F, _ = bias.evaluate(0, state)
        bias.pending = None
        cent = state.centroid().numpy()
        for w in range(2):
            assert float(E[w]) == pytest.approx(analytic(cent[4 * w:4 * w + 4]), rel=1e-12)
        h = 1e-6
        for a in range(state.A):
            for c in range(3):
                dq = torch.zeros_like(state.q)
                dq[:, a, c] = h
                state.q += dq
                ep = bias.evaluate(0, state)[0].sum()
                bias.pending = None
                state.q -= 2 * dq
                em = bias.evaluate(0, state)[0].sum()
                bias.pending = None
                state.q += dq
                assert float(F[a, c]) == pytest.approx(-float(ep - em) / (2 * h), abs=1e-7)
    finally:
        bias.close()


@pytest.mark.parametrize("body, match", [("FOOBAR ARG=d\n", "FOOBAR"),
                                         ("LOAD FILE=/nonexistent/libcustom.so\n", "LOAD|libcustom|nonexistent")])
def test_passthrough_errors_name_the_walker_and_the_input(tmp_path, body, match):
    """An unknown action or a module that does not load: PLUMED's error, with the walker and its input."""
    good, bad = write_input(tmp_path / "w0"), write_input(tmp_path / "w1", extra=body)
    with pytest.raises(RuntimeError, match=rf"walker 1's input {bad}") as e:
        pimd([chain(), chain()], HarmonicTrap(0.2), beads=2, steps=1, bias=PlumedBias([good, bad],
                                                                                     policy="passthrough"))
    import re

    assert re.search(match, str(e.value)), str(e.value)


def test_passthrough_checks_the_files_it_can_see(tmp_path):
    a, b = write_input(tmp_path / "a"), write_input(tmp_path / "b")
    run = dict(beads=2, steps=1)
    with pytest.raises(FileNotFoundError, match="walker 1"):
        pimd([chain(), chain()], HarmonicTrap(0.2), bias=PlumedBias([a, tmp_path / "none.dat"],
                                                                     policy="passthrough"), **run)
    with pytest.raises(ValueError, match="also walker 0's input"):
        pimd([chain(), chain()], HarmonicTrap(0.2), bias=PlumedBias([a, a], policy="passthrough"), **run)
    b.write_text(a.read_text())  # same COLVAR path as walker 0
    with pytest.raises(ValueError, match="would both write"):
        pimd([chain(), chain()], HarmonicTrap(0.2), bias=PlumedBias([a, b], policy="passthrough"), **run)
    b.write_text(a.read_text().replace(f"FILE={tmp_path}/a/COLVAR", "FILE=COLVAR"))
    with pytest.raises(ValueError, match="relative FILE=COLVAR"):
        pimd([chain(), chain()], HarmonicTrap(0.2), bias=PlumedBias([a, b], policy="passthrough"), **run)
    # a file the walkers only read (one INCLUDE for both) is allowed; written state files are checked too
    shared = tmp_path / "a" / "torsion.dat"
    b.write_text(a.read_text().replace(f"{tmp_path}/a/", f"{tmp_path}/b/").replace(f"FILE={tmp_path}/b/torsion.dat",
                                                                                  f"FILE={shared}"))
    pimd([chain(), chain()], HarmonicTrap(0.2), bias=PlumedBias([a, b], policy="passthrough"), **run)
    opes = "o: OPES_METAD ARG=d PACE=5 BARRIER=0.1 FILE={k} STATE_WFILE={s} STATE_WSTRIDE=5\n"
    for w, d in ((0, a), (1, b)):
        d.write_text(write_input(d.parent, extra=opes.format(k=d.parent / "KERNELS", s=tmp_path / "STATE")).read_text())
    with pytest.raises(ValueError, match=f"would both write {tmp_path}/STATE"):
        pimd([chain(), chain()], HarmonicTrap(0.2), bias=PlumedBias([a, b], policy="passthrough"), **run)
    b.write_text(write_input(b.parent, extra=opes.format(k=b.parent / "KERNELS", s="STATE")).read_text())
    with pytest.raises(ValueError, match="relative STATE_WFILE=STATE"):
        pimd([chain(), chain()], HarmonicTrap(0.2), bias=PlumedBias([a, b], policy="passthrough"), **run)


def test_passthrough_resumes_only_when_asked(tmp_path):
    """A checkpointed passthrough run refuses to resume without ``continuation=True``; with it, a stateless input
    resumes onto the trajectory of the uninterrupted run (the checkpoint's forces are used, no bootstrap step)."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, seed=9, log_interval=1, init="free")
    ref = pimd([chain()], HarmonicTrap(0.2), steps=10, bias=PlumedBias(write_input(tmp_path / "ref"),
                                                                         policy="passthrough"), **kw)
    inp, ck = write_input(tmp_path / "run"), tmp_path / "ck"
    pimd([chain()], HarmonicTrap(0.2), steps=5, checkpoint_dir=ck, bias=PlumedBias(inp, policy="passthrough"), **kw)
    with pytest.raises(ValueError, match="continuation=True"):
        pimd([chain()], HarmonicTrap(0.2), steps=10, checkpoint_dir=ck, bias=PlumedBias(inp, policy="passthrough"),
             **kw)
    again = pimd([chain()], HarmonicTrap(0.2), steps=10, checkpoint_dir=ck,
                 bias=PlumedBias(inp, policy="passthrough", continuation=True), **kw)
    np.testing.assert_allclose(again[0].beads, ref[0].beads, rtol=0, atol=1e-12)
    np.testing.assert_allclose(again[0].log["bias"], ref[0].log["bias"][-len(again[0].log["bias"]):], rtol=1e-12)
    # PLUMED restarted (setRestart): it appended to COLVAR instead of backing it up, and the rows of steps 0-5 and
    # of the resumed steps 5-10 are all there (TurboMACE cut nothing back and added no bootstrap row)
    assert not list((tmp_path / "run").glob("bck.*.COLVAR"))  # (PLUMED backs its log up even on a restart)
    rows = np.loadtxt(tmp_path / "run" / "COLVAR", comments="#")
    np.testing.assert_allclose(rows[:, 0], 0.5 * np.r_[np.arange(6), np.arange(6, 11)])


def test_passthrough_runs_gridded_metad(tmp_path):
    """Gridded well-tempered METAD (GRID_MIN/MAX/BIN, which the managed subset rejects) deposits one hill per PACE
    after the first update, and its bias is what each step logged."""
    d = tmp_path / "w0"
    d.mkdir()
    p = d / "plumed.dat"
    p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d: DISTANCE ATOMS=1,4 NOPBC
m: METAD ARG=d SIGMA=0.05 HEIGHT=0.01 PACE=3 BIASFACTOR=8 GRID_MIN=0 GRID_MAX=8 GRID_BIN=800 FILE={d}/HILLS
PRINT ARG=d,m.bias STRIDE=1 FILE={d}/COLVAR FMT=%.17g
""")
    with pytest.raises(ValueError, match="GRID_MIN"):
        pimd([chain()], HarmonicTrap(0.2), beads=2, steps=1, bias=PlumedBias(p))
    res = pimd([chain()], HarmonicTrap(0.2), beads=4, steps=15, temperature=300.0, timestep=0.5, seed=2,
               log_interval=1, init="free", bias=PlumedBias(p, policy="passthrough"))
    hills = [line for line in (d / "HILLS").read_text().splitlines() if line and not line.startswith("#")]
    assert len(hills) == 5  # steps 3, 6, ..., 15
    col = read_colvar(d / "COLVAR")
    np.testing.assert_allclose(col["m.bias"], res[0].log["bias"], rtol=1e-12, atol=1e-15)
    assert col["m.bias"][-1] > 0


def test_passthrough_runs_file_based_multiple_walkers(tmp_path):
    """METAD's file-based multiple walkers name one FILE= and write WALKERS_DIR/FILE.WALKERS_ID: allowed, and every
    walker's hills land in the shared directory. Two walkers with one ID, or two METADs writing the default HILLS in
    the process directory, are refused."""
    shared = tmp_path / "hills"
    shared.mkdir()
    metad = ("m: METAD ARG=d SIGMA=0.05 HEIGHT=0.01 PACE=3 GRID_MIN=0 GRID_MAX=8 GRID_BIN=800 FILE=HILLS "
             "WALKERS_N=2 WALKERS_ID={w} WALKERS_DIR={d} WALKERS_RSTRIDE=3\n")
    inputs = []
    for w in (0, 1):
        d = tmp_path / f"w{w}"
        d.mkdir()
        p = d / "plumed.dat"
        p.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,4 NOPBC\n{metad.format(w=w, d=shared)}"
                     f"PRINT ARG=d,m.bias STRIDE=1 FILE={d}/COLVAR\n")
        inputs.append(p)
    pimd([chain(), chain(0.1)], HarmonicTrap(0.2), beads=2, steps=9, temperature=300.0, timestep=0.5, seed=3,
         init="free", bias=PlumedBias(inputs, policy="passthrough"))
    for w in (0, 1):
        hills = [line for line in (shared / f"HILLS.{w}").read_text().splitlines() if line and line[0] != "#"]
        assert len(hills) == 3, w  # steps 3, 6, 9
    inputs[1].write_text(inputs[1].read_text().replace("WALKERS_ID=1", "WALKERS_ID=0"))
    with pytest.raises(ValueError, match="would both write .*HILLS.0"):
        pimd([chain(), chain(0.1)], HarmonicTrap(0.2), beads=2, steps=1,
             bias=PlumedBias(inputs, policy="passthrough"))
    for p in inputs:
        p.write_text(p.read_text().replace(" FILE=HILLS", "").replace("WALKERS_N=2 WALKERS_ID=0 ", "")
                     .replace("WALKERS_N=2 WALKERS_ID=1 ", "").replace(f" WALKERS_DIR={shared} WALKERS_RSTRIDE=3", ""))
    with pytest.raises(ValueError, match="relative FILE=HILLS"):
        pimd([chain(), chain(0.1)], HarmonicTrap(0.2), beads=2, steps=1,
             bias=PlumedBias(inputs, policy="passthrough"))


# ------------------------------------------------------------------------------- the potential energy (#854)

U0, U_K = 0.3, 2.0  # ENERGY restraint centre (eV) and stiffness (1/eV)


def energy_input(d, torsion=False):
    d.mkdir(parents=True, exist_ok=True)
    p = d / "plumed.dat"
    extra = f"t: TORSION ATOMS=1,2,3,4\nrt: RESTRAINT ARG=t AT={T_AT} KAPPA={T_K}\n" if torsion else ""
    p.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\ne: ENERGY\nre: RESTRAINT ARG=e AT={U0} KAPPA={U_K}\n{extra}"
                 f"PRINT ARG=e,re.bias STRIDE=1 FILE={d}/COLVAR FMT=%.17g\n")
    return p


@pytest.mark.parametrize("torsion", [False, True])
def test_passthrough_energy_bias_scales_the_model_force(tmp_path, torsion):
    """B(U) = k (U - U0)^2 / 2 on the model energy: the bias force is k (U - U0) F and its strain derivative
    k (U - U0) dU/dstrain (so the combined force is [1 + k (U - U0)] F), plus a torsion restraint's own force when
    present; without the model's virial the strain is NaN (not used unless a barostat runs, which passes it)."""
    state = state_from([chain(0.6), chain(0.1)], P=1)
    gen = torch.Generator().manual_seed(4)
    U = torch.tensor([[0.1, 0.9]])
    F = torch.randn((1, state.A, 3), generator=gen)
    V = torch.randn((1, state.W, 3, 3), generator=gen)
    bias = PlumedBias([energy_input(tmp_path / f"w{w}", torsion) for w in range(2)], policy="passthrough")
    ref = None
    if torsion:  # the torsion's own part, from a position-only input
        tin = []
        for w in range(2):
            (tmp_path / f"t{w}").mkdir()
            tin.append(tmp_path / f"t{w}" / "plumed.dat")
            tin[-1].write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nt: TORSION ATOMS=1,2,3,4\n"
                               f"rt: RESTRAINT ARG=t AT={T_AT} KAPPA={T_K}\n")
        tb = PlumedBias(tin, policy="passthrough")
        tb.setup(state, 0.5)
        try:
            ref = tb.evaluate(0, state)
        finally:
            tb.close()
    bias.setup(state, 0.5)
    try:
        for virial in (V, None):
            B, Fb, Sb = bias.evaluate_with_model(0, state, U, F, virial=virial)
            bias.commit(0) if virial is None else setattr(bias, "pending", None)
            for w in range(2):
                a0, a1 = state.offsets[w], state.offsets[w + 1]
                s = U_K * (float(U[0, w]) - U0)
                b, fb = 0.5 * U_K * (float(U[0, w]) - U0) ** 2, s * F[0, a0:a1]
                if torsion:
                    cent = state.centroid().numpy()[a0:a1]
                    dt = (dihedral(cent) - T_AT + np.pi) % (2 * np.pi) - np.pi
                    b += 0.5 * T_K * dt ** 2
                    fb = fb + ref[1][a0:a1]
                assert float(B[w]) == pytest.approx(b, rel=1e-12)
                torch.testing.assert_close(Fb[a0:a1], fb, rtol=1e-12, atol=1e-14)
                if virial is None:
                    assert torch.isnan(Sb[w]).all()
                elif not torsion:  # open chains: the torsion adds no strain derivative
                    torch.testing.assert_close(Sb[w], s * V[0, w], rtol=1e-12, atol=1e-14)
        with pytest.raises(NotImplementedError, match="ENERGY.*evaluate_with_model"):
            bias.evaluate(1, state)
        bias.pending = None
    finally:
        bias.close()
    state3 = state_from([chain(0.6), chain(0.1)], P=3)
    bias = PlumedBias([energy_input(tmp_path / f"p{w}", torsion) for w in range(2)], policy="passthrough")
    bias.setup(state3, 0.5)
    try:
        with pytest.raises(NotImplementedError, match="only with one bead, not 3"):
            bias.evaluate_with_model(0, state3, torch.zeros((3, 2)), torch.zeros((3, state3.A, 3)))
    finally:
        bias.close()


def test_passthrough_energy_bias_in_a_one_bead_run(tmp_path):
    """Through the driver (one bead, a harmonic trap): PLUMED's printed energy is the model's potential at every
    step, its restraint is k (e - U0)^2 / 2, and the logged bias is that restraint."""
    p = energy_input(tmp_path / "w0")
    res, = pimd([chain(0.3)], HarmonicTrap(0.2), beads=1, steps=6, temperature=300.0, timestep=0.5, seed=5,
               log_interval=1, init="free", bias=PlumedBias(p, policy="passthrough"))
    col = read_colvar(tmp_path / "w0" / "COLVAR")
    assert len(col["e"]) == 7 and np.all(col["e"] > 0)
    np.testing.assert_allclose(col["re.bias"], 0.5 * U_K * (col["e"] - U0) ** 2, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(col["re.bias"], res.log["bias"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(col["e"], res.log["potential"], rtol=1e-12, atol=1e-15)


class _EnergyBiasedTrap(HarmonicTrap):
    """The trap with ``k (U - U0)^2 / 2`` added to each system's energy: forces and dE/dstrain scaled by
    ``1 + k (U - U0)`` (the reference for an ENERGY restraint applied by PLUMED)."""

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        out = super().compute_torch(positions, species, system, sender, receiver, shifts, n_systems, version,
                                    forces=forces, virial=virial, **kw)
        u = out["energy"]
        s = 1.0 + U_K * (u - U0)
        out = dict(out, energy=u + 0.5 * U_K * (u - U0) ** 2, forces=out["forces"] * s[system.long()][:, None])
        if "dE_dstrain" in out:
            out["dE_dstrain"] = out["dE_dstrain"] * s[:, None, None]
        return out


def test_passthrough_energy_bias_under_a_barostat_follows_the_biased_potential(tmp_path):
    """One bead, a barostat and a periodic cell: PLUMED's ENERGY restraint gives the trajectory, cells and energies
    of an unbiased run on the potential U + k (U - U0)^2 / 2, so the bias's force and its strain derivative (from
    the model's, which the driver passes under a barostat) are both right."""
    from turbomace.pimd import PILE, CentroidBarostat

    pos = 3.0 + 0.3 * np.arange(3)[:, None] * np.ones(3)
    box = [Atoms("H3", positions=pos, cell=np.eye(3) * 6.0, pbc=True)]
    kw = dict(beads=1, temperature=300.0, timestep=0.5, seed=5, thermostat=PILE(tau=20.0), log_interval=1,
              init="free", steps=40, barostat=CentroidBarostat(pressure=0.5, compressibility=1.0, tau=100.0))
    ref, = pimd(box, _EnergyBiasedTrap(1.0, centre=(3.0, 3.0, 3.0)), **kw)
    run, = pimd(box, HarmonicTrap(1.0, centre=(3.0, 3.0, 3.0)),
                bias=PlumedBias(energy_input(tmp_path / "w0"), policy="passthrough"), **kw)
    assert np.ptp(ref.log["volume"]) > 1e-3 and np.ptp(run.log["bias"]) > 1e-3
    np.testing.assert_allclose(run.beads, ref.beads, rtol=0, atol=1e-10)
    np.testing.assert_allclose(run.log["volume"], ref.log["volume"], rtol=1e-10)
    np.testing.assert_allclose(run.log["potential"] + run.log["bias"], ref.log["potential"], rtol=1e-10)


# ------------------------------------------------------------------------------- fixed atomic charges (#854)
Q = [np.array([0.4, -0.4, 0.3, -0.3]), np.array([0.25, 0.25, -0.1, -0.4])]  # e, neutral walkers
D_K = 0.6  # eV/(e A)^2


def dipole_input(d):
    """A restraint on the dipole of all four atoms (PLUMED's DIPOLE reads the charges)."""
    d.mkdir(parents=True, exist_ok=True)
    p = d / "plumed.dat"
    p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
mu: DIPOLE GROUP=1-4
r: RESTRAINT ARG=mu AT=0 KAPPA={D_K}
PRINT ARG=mu,r.bias STRIDE=1 FILE={d}/COLVAR FMT=%.17g
""")
    return p


def test_passthrough_passes_fixed_atomic_charges(tmp_path):
    """Two walkers with their own charges: PLUMED's dipole is |sum_i q_i x_i| of the logged centroids (e A) and the
    restraint on it is the logged bias, every step."""
    inputs = [dipole_input(tmp_path / f"w{w}") for w in range(2)]
    frames = []
    res = pimd([chain(), chain(0.4)], HarmonicTrap(0.2), beads=4, steps=8, temperature=300.0, timestep=0.5, seed=3,
               log_interval=1, init="free", callback=frames.append,
               bias=PlumedBias(inputs, policy="passthrough", charges=Q))
    assert len(res[0].config["bias"]["charges_sha256"]) == 2
    for f in frames:
        for i, c in zip(f.indices, f.centroids):
            mu = np.linalg.norm(Q[i] @ c)
            row = np.flatnonzero(res[i].log["step"] == f.step)[0]
            assert res[i].log["bias"][row] == pytest.approx(0.5 * D_K * mu ** 2, rel=1e-10, abs=1e-14)
            col = read_colvar(tmp_path / f"w{i}" / "COLVAR")
            assert col["mu"][np.flatnonzero(np.isclose(col["time"], 0.5 * f.step))[0]] == pytest.approx(mu, rel=1e-10)


def test_passthrough_charge_forces_are_analytic(tmp_path):
    """The dipole restraint's centroid forces are ``-k q_i mu`` with each walker's own charges."""
    state = state_from([chain(0.6), chain(0.1)], P=3)
    state.q += 0.05 * torch.randn(state.q.shape, generator=torch.Generator().manual_seed(2))
    bias = PlumedBias([dipole_input(tmp_path / f"w{w}") for w in range(2)], policy="passthrough", charges=Q)
    bias.setup(state, 0.5)
    try:
        E, F, _ = bias.evaluate(0, state)
    finally:
        bias.close()
    cent = state.centroid().numpy()
    for w in range(2):
        mu = Q[w] @ cent[4 * w:4 * w + 4]
        assert float(E[w]) == pytest.approx(0.5 * D_K * mu @ mu, rel=1e-12)
        np.testing.assert_allclose(F[4 * w:4 * w + 4].numpy(), -D_K * np.outer(Q[w], mu), rtol=1e-10, atol=1e-14)


def test_passthrough_without_charges_points_to_them(tmp_path):
    """An input that reads charges fails at its first step with PLUMED's error and the pointer to ``charges=``."""
    with pytest.raises(RuntimeError, match=r"walker 0 .*charges=") as e:
        pimd([chain()], HarmonicTrap(0.2), beads=2, steps=1,
             bias=PlumedBias(dipole_input(tmp_path), policy="passthrough"))
    assert "plumed.log" in str(e.value)


def test_charges_are_checked(tmp_path):
    """Charges are fixed per-atom values, one array per input, matching the walker's atom count."""
    p = dipole_input(tmp_path)
    two = [p, dipole_input(tmp_path / "b")]
    for charges, err, match in [
            (0.0, ValueError, "net system charge"),
            (np.zeros((1, 4)), ValueError, "per atom"),  # a 2-D array for one input
            ([0.1, np.nan, 0.0, -0.1], ValueError, "finite"),
            (torch.zeros(4, requires_grad=True), TypeError, "depend on the model"),
            (lambda: np.zeros(4), TypeError, "depend on the model")]:
        with pytest.raises(err, match=match):
            PlumedBias(p, policy="passthrough", charges=charges)
    with pytest.raises(ValueError, match="one array per input"):
        PlumedBias(two, policy="passthrough", charges=Q[0])
    with pytest.raises(ValueError, match="one array per input"):
        PlumedBias(two, policy="passthrough", charges=Q[:1])
    with pytest.raises(ValueError, match="have 3 values for its 4 atoms"):
        pimd([chain()], HarmonicTrap(0.2), beads=2, steps=1,
             bias=PlumedBias(p, policy="passthrough", charges=[0.1, -0.1, 0.0]))
    b = PlumedBias(p, policy="passthrough", charges=torch.tensor(Q[0]))  # a detached tensor is a fixed input
    np.testing.assert_array_equal(b.charges[0], Q[0])


def test_restart_refuses_other_charges(tmp_path):
    """The charges are part of the bias record: a checkpoint resumes with the same charges and not with others."""
    kw = dict(beads=2, temperature=300.0, timestep=0.5, seed=4, init="free")
    p, ck = dipole_input(tmp_path / "run"), tmp_path / "ck"
    pimd([chain()], HarmonicTrap(0.2), steps=3, checkpoint_dir=ck, bias=PlumedBias(p, policy="passthrough",
                                                                                     charges=Q[0]), **kw)
    with pytest.raises(ValueError, match="different"):
        pimd([chain()], HarmonicTrap(0.2), steps=6, checkpoint_dir=ck,
             bias=PlumedBias(p, policy="passthrough", continuation=True, charges=Q[1]), **kw)
    res = pimd([chain()], HarmonicTrap(0.2), steps=6, checkpoint_dir=ck,
               bias=PlumedBias(p, policy="passthrough", continuation=True, charges=Q[0]), **kw)
    assert res[0].steps == 6


def test_passthrough_energy_print_alone_changes_nothing(tmp_path, monkeypatch):
    """PRINT of ENERGY every third step and no bias on it (one bead): PLUMED asks for the model's energy on those
    steps only, the trajectory is bit for bit the unbiased one, the model is evaluated as often as without PLUMED
    (the energy it gets is the step's own), and the printed energies are the logged potentials (#854)."""
    from turbomace.pimd import plumed as plumed_module

    d = tmp_path / "w0"
    d.mkdir()
    p = d / "plumed.dat"
    p.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\ne: ENERGY\nPRINT ARG=e STRIDE=3 FILE={d}/COLVAR FMT=%.17g\n")
    handed = []
    model_of = plumed_module.PlumedBias._model_of

    def counted(self, state, w, a0, a1):
        model = model_of(self, state, w, a0, a1)
        if model is None:
            return None

        def wrapped():
            handed.append(int(self._step))
            return model()
        return wrapped

    evaluate = plumed_module.PlumedBias.evaluate

    def evaluate_at(self, step, *args, **kw):
        self._step = step
        return evaluate(self, step, *args, **kw)

    monkeypatch.setattr(plumed_module.PlumedBias, "_model_of", counted)
    monkeypatch.setattr(plumed_module.PlumedBias, "evaluate", evaluate_at)
    kw = dict(beads=1, temperature=300.0, timestep=0.5, seed=5, log_interval=1, init="free", steps=10)
    plain, plumed_trap = HarmonicTrap(0.2), HarmonicTrap(0.2)
    ref, = pimd([chain(0.3)], plain, **kw)
    run, = pimd([chain(0.3)], plumed_trap, bias=PlumedBias(p, policy="passthrough"), **kw)
    np.testing.assert_array_equal(run.beads, ref.beads)
    np.testing.assert_array_equal(run.log["potential"], ref.log["potential"])
    assert np.all(run.log["bias"] == 0)
    assert plumed_trap.calls == plain.calls
    assert handed == [0, 3, 6, 9]
    col = read_colvar(d / "COLVAR")
    np.testing.assert_allclose(col["time"], 0.5 * np.array([0, 3, 6, 9]))
    rows = [np.flatnonzero(run.log["step"] == s)[0] for s in (0, 3, 6, 9)]
    np.testing.assert_allclose(col["e"], run.log["potential"][rows], rtol=1e-12, atol=1e-15)


def _needs_driver():
    if not _has_plumed():
        return True
    from support.plumed_replay import plumed_binary

    return plumed_binary() is None


@pytest.mark.skipif(_needs_driver(), reason="needs PLUMED's driver")
def test_passthrough_gridded_metad_replays_through_the_plumed_driver(tmp_path):
    """Direct PLUMED as the reference (#850): two independent walkers run gridded well-tempered METAD under the
    passthrough policy, stop at a checkpoint and resume with ``continuation=True``. ``plumed driver``, fed each
    walker's COLVAR, rebuilds the same hills (times exactly) and the same bias at every step to 1e-10."""
    from support.plumed_replay import assert_replays
    from turbomace import units

    def gridded(d):
        d.mkdir(parents=True)
        p = d / "plumed.dat"
        p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d: DISTANCE ATOMS=1,4 NOPBC
m: METAD ARG=d SIGMA=0.05 HEIGHT=0.01 PACE=3 BIASFACTOR=8 GRID_MIN=0 GRID_MAX=8 GRID_BIN=800 GRID_WFILE={d}/grid GRID_WSTRIDE=3 FILE={d}/HILLS FMT=%24.17g
PRINT ARG=d,m.bias STRIDE=1 FILE={d}/COLVAR FMT=%24.17g
""")
        return p

    inputs = [gridded(tmp_path / f"w{w}") for w in range(2)]
    kw = dict(beads=4, temperature=300.0, timestep=0.5, seed=3, log_interval=1, init="free",
              checkpoint_dir=tmp_path / "ck")
    systems = [chain(), chain(0.3)]
    pimd(systems, HarmonicTrap(0.2), steps=13, bias=PlumedBias(inputs, policy="passthrough"), **kw)
    pimd(systems, HarmonicTrap(0.2), steps=27, bias=PlumedBias(inputs, policy="passthrough", continuation=True),
         **kw)
    for w, p in enumerate(inputs):
        hills = np.loadtxt(tmp_path / f"w{w}" / "HILLS", comments="#")
        np.testing.assert_allclose(hills[:, 0], 0.5 * np.arange(3, 28, 3))  # one hill per PACE, none repeated
        grid = p.parent / "grid"
        saved = grid.read_bytes()
        before = set(p.parent.iterdir())
        assert_replays(p, units.kB * kw["temperature"], kw["timestep"], tmp_path / f"replay{w}")
        assert grid.read_bytes() == saved
        assert set(p.parent.iterdir()) == before


CELL = np.array([[6.0, 0.0, 0.0], [1.2, 6.5, 0.0], [-0.8, 0.9, 7.0]])  # A, triclinic


def frames_input(d, policy):
    """CVs under periodic boundaries, written to ``d`` for one reader (TurboMACE or the driver). Managed: distances
    and a combination of them. Passthrough adds a torsion, a wall and a dipole restraint, which reads the charges."""
    d.mkdir(parents=True, exist_ok=True)
    if policy == "managed":
        body = ("d: DISTANCE ATOMS=1,4\ne: DISTANCE ATOMS=2,3\nc: COMBINE ARG=d,e COEFFICIENTS=1,-0.5 PERIODIC=NO\n"
                "r: RESTRAINT ARG=d,c AT=2.0,0.5 KAPPA=0.3,0.2\nPRINT ARG=d,c,r.bias STRIDE=1 FILE=@/COLVAR FMT=%.17g\n")
    else:
        body = ("d: DISTANCE ATOMS=1,4\nt: TORSION ATOMS=1,2,3,4\nmu: DIPOLE GROUP=1-4\n"
                "r: RESTRAINT ARG=d,t,mu AT=2.0,1.0,0.0 KAPPA=0.3,0.05,%K\nuw: UPPER_WALLS ARG=d AT=2.5 KAPPA=0.4 EXP=2\n"
                "PRINT ARG=d,t,mu,r.bias,uw.bias STRIDE=1 FILE=@/COLVAR FMT=%.17g\n").replace("%K", repr(D_K))
    p = d / "plumed.dat"
    p.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\n" + body.replace("@", str(d)))
    return p


@pytest.mark.skipif(_needs_driver(), reason="needs PLUMED's driver")
@pytest.mark.parametrize("policy", ["managed", "passthrough"])
def test_bias_matches_the_plumed_driver_on_identical_frames(tmp_path, policy):
    """Direct PLUMED as the reference on identical frames (#854): two walkers in a triclinic periodic cell, each with
    its own charges (read by the passthrough input's dipole restraint), go through the same six frames in
    ``PlumedBias`` and in ``plumed driver``. The CVs, the bias energy, every atom's force and the virial (the strain
    derivative) agree at every step."""
    from support.plumed_replay import drive_frames

    rng = np.random.default_rng(5)
    frames = [np.array([a.positions + rng.normal(0, 0.15, (4, 3)) for _ in range(6)]) for a in (chain(), chain(0.4))]
    systems = [Atoms("H4", positions=f[0], cell=CELL, pbc=True) for f in frames]
    state = state_from(systems, P=1)
    charges = Q if policy == "passthrough" else None
    bias = PlumedBias([frames_input(tmp_path / f"tm{w}", policy) for w in range(2)], policy=policy, charges=charges)
    bias.setup(state, 0.5)
    got = []
    try:
        for step in range(6):
            state.q[0] = torch.as_tensor(np.concatenate([f[step] for f in frames]))
            E, F, S = bias.evaluate(step, state)
            bias.commit(step)
            got.append((E.numpy().copy(), F.numpy().copy(), S.numpy().copy()))
    finally:
        bias.close()
    for w in range(2):
        forces, virials = drive_frames(frames_input(tmp_path / f"drv{w}", policy), frames[w], CELL,
                                       systems[w].get_masses(), None if charges is None else charges[w],
                                       tmp_path / f"run{w}")
        ours, theirs = read_colvar(tmp_path / f"tm{w}" / "COLVAR"), read_colvar(tmp_path / f"drv{w}" / "COLVAR")
        names = theirs.dtype.names
        cvs = [k for k in names if k != "time" and not k.endswith(".bias")]
        for k in cvs:
            np.testing.assert_allclose(ours[k], theirs[k], rtol=1e-12, atol=1e-14, err_msg=k)
        drv_bias = sum(theirs[k] for k in names if k.endswith(".bias"))
        assert drv_bias.min() > 1e-3  # every frame is biased
        for step, (E, F, S) in enumerate(got):
            assert E[w] == pytest.approx(drv_bias[step], rel=1e-12)
            scale = np.abs(forces[step]).max()
            np.testing.assert_allclose(F[4 * w:4 * w + 4], forces[step], rtol=0, atol=1e-12 * scale)
            np.testing.assert_allclose(S[w], virials[step], rtol=0, atol=1e-12 * np.abs(virials[step]).max())


def test_opes_metad_passthrough_in_pimd(tmp_path):
    """OPES (#856) on the centroids through a passthrough input: the logged bias is the one OPES printed at each
    logged step, it grows from zero, and OPES writes its kernels. Skips without the OPES module
    (``PLUMED_OPES=1 bash build_tools/install_plumed.sh``)."""
    from turbomace.pimd.plumed import _Context

    p = tmp_path / "plumed.dat"
    p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d1: DISTANCE ATOMS=1,2
opes: OPES_METAD ARG=d1 PACE=2 BARRIER=0.05 SIGMA=0.05 FILE={tmp_path}/KERNELS
PRINT ARG=d1,opes.bias STRIDE=1 FILE={tmp_path}/COLVAR FMT=%.17g
""")
    try:
        _Context(2, np.ones(2), None, 0.01, 1.0, p, tmp_path / "probe.log", False, plumed_kernel()).close()
    except Exception:
        pytest.skip("needs a PLUMED kernel with the OPES module")
    for f in tmp_path.glob("*"):
        if f.name not in ("plumed.dat",):
            f.unlink()
    run, = pimd([chain()], HarmonicTrap(0.2), beads=4, temperature=300.0, timestep=0.5, steps=40, seed=2,
                log_interval=1, bias=PlumedBias(p, policy="passthrough"))
    col = np.loadtxt(tmp_path / "COLVAR")
    for step, b in zip(run.log["step"], run.log["bias"]):
        np.testing.assert_allclose(b, col[np.isclose(col[:, 0], step * 0.5)][-1, 2], rtol=1e-12, atol=1e-15)
    assert np.ptp(run.log["bias"]) > 0 and (tmp_path / "KERNELS").stat().st_size > 0
