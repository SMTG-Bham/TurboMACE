"""Gaudi2 backend (turbomace.gaudi): energy and forces against the CPU engine's references.

Needs a Gaudi2 card, the runtime built by ``bench/gaudi/build.sh`` and the fixtures written by
``python -m bench.gaudi_fixtures`` (MACE-MP-0 medium exported to build/gaudi/fixtures/mp0_medium.tmace);
see docs/guide/gaudi.md. Skipped otherwise.
"""

import os

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
FIX = os.environ.get("TM_GAUDI_FIXTURES", os.path.join(ROOT, "build", "gaudi", "fixtures"))
from turbomace.gaudi.runtime import lib_dir  # noqa: E402

LIB = lib_dir()

pytestmark = [
    pytest.mark.gaudi,
    pytest.mark.skipif(not (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("HABANA_VISIBLE_MODULES")),
                       reason="no Gaudi card assigned"),
    pytest.mark.skipif(not os.path.exists(os.path.join(LIB, "libtm_gaudi_rt.so")),
                       reason="Gaudi runtime not built (bench/gaudi/build.sh)"),
    pytest.mark.skipif(not os.path.exists(os.path.join(FIX, "mp0_ops_108.npz")),
                       reason="fixtures missing (python -m bench.gaudi_fixtures)"),
]

# G2 accuracy targets (Gaudi report linked from docs/guide/gaudi.md): fp32 on the card against the fp64 CPU engine
TOL_E, TOL_F = 2e-5, 2e-4


@pytest.fixture(scope="module")
def model():
    from turbomace.gaudi import GaudiModel

    return GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))


def atoms_of(case):
    from ase import Atoms

    z = np.load(os.path.join(FIX, case + ".npz"))
    return Atoms(numbers=z["numbers"], positions=z["positions"], cell=z["cells"][0], pbc=z["pbcs"][0]), z


@pytest.mark.parametrize("case", ["mp0_ops_108", "mp0_864"])
def test_energy_forces_against_cpu(model, case):
    atoms, z = atoms_of(case)
    r = model.compute(atoms)
    n = len(atoms)
    for ref in ("cpu_fp64_exact", "cpu_fp32_spline"):
        assert abs(r["energy"] - z[f"ref/{ref}/energy"].sum()) / n < TOL_E, ref
        assert np.abs(r["forces"] - z[f"ref/{ref}/forces"]).max() < TOL_F, ref


def test_stress_against_cpu(model):
    atoms, z = atoms_of("mp0_864")
    r = model.compute(atoms)
    for ref in ("cpu_fp64_exact", "cpu_fp32_spline"):
        assert np.abs(r["stress"] - z[f"ref/{ref}/stress"].reshape(3, 3)).max() < 2e-5, ref


def test_atom_order_does_not_matter(model):
    atoms, _ = atoms_of("mp0_ops_108")
    perm = np.random.default_rng(1).permutation(len(atoms))
    a, b = model.compute(atoms), model.compute(atoms[perm])
    assert abs(a["energy"] - b["energy"]) < 1e-6
    assert np.abs(a["forces"][perm] - b["forces"]).max() < 1e-5


def test_repeated_calls_are_identical(model):
    atoms, _ = atoms_of("mp0_ops_108")
    a, b = model.compute(atoms), model.compute(atoms)
    assert a["energy"] == b["energy"]
    assert np.array_equal(a["forces"], b["forces"])


def test_atomic_energies_sum_to_energy(model):
    atoms, z = atoms_of("mp0_864")
    r = model.compute(atoms, node_energy=True)
    assert abs(r["node_energy"].sum() - r["energy"]) < 1e-9 * len(atoms)
    ref = z["ref/cpu_fp64_spline/node_energy"]
    assert np.abs(r["node_energy"] - ref).max() < 1e-5


def _structures():
    from ase.build import bulk, molecule

    out = [bulk("Cu", "fcc", a=3.6, cubic=True), bulk("Cu", "fcc", a=3.6), bulk("Mg", "hcp", a=3.2, c=5.2) * (2, 2, 2)]
    si = bulk("Si", "diamond", a=5.43) * (3, 3, 3)
    si.rattle(0.1, seed=1)
    slab = bulk("Al", "fcc", a=4.05, cubic=True) * (3, 3, 2)
    slab.pbc = [True, True, False]
    slab.positions[:, 2] += 1.0
    return out + [si, molecule("C60"), slab, atoms_of("mp0_864")[0]]


@pytest.mark.parametrize("k", range(7))
def test_neighbour_list_matches_native(k):
    """tmg_neighbors + tmg_graph_prep_last give the native list's edge set (receiver = its i)."""
    from turbomace import _core
    from turbomace.gaudi.runtime import runtime

    at = _structures()[k]
    pos, cell = np.ascontiguousarray(at.positions), np.ascontiguousarray(at.cell.array)
    i, j, S = (np.asarray(a) for a in _core.neighbor_list(pos, cell, [bool(b) for b in at.pbc], 6.0))
    rt = runtime()
    E, N = rt.neighbors(pos, cell, at.pbc, 6.0), len(at)
    assert E == len(i)
    o = {"vec": np.empty((3, E), np.float32), "erow": np.empty(E, np.int32), "et": np.empty(E, np.float32),
         "snd": np.empty(E, np.int32), "rptr": np.empty(N + 1, np.int32), "sedge": np.empty(E, np.int32),
         "sptr": np.empty(N + 1, np.int32)}
    rt.graph_prep_last(pos, cell, 6.0 / 4096, 4096, o)
    rcv = np.repeat(np.arange(N), np.diff(o["rptr"]))
    v_n = pos[i] - pos[j] - S.reshape(-1, 3) @ cell
    v_o = o["vec"].T.astype(np.float64)
    kn = np.lexsort((*np.round(v_n.T[::-1], 4), j, i))
    ko = np.lexsort((*np.round(v_o.T[::-1], 4), o["snd"], rcv))
    assert (rcv[ko] == i[kn]).all() and (o["snd"][ko] == j[kn]).all()
    assert np.abs(v_o[ko] - v_n[kn]).max() < 1e-5
    assert (o["sedge"] == np.argsort(o["snd"], kind="stable")).all()


def test_thread_pool_matches_new_threads():
    """par_for's persistent workers (#168) give the arrays that new threads per call give, also with two
    Python threads in the runtime at once (each has its own workers and list) and from short-lived threads."""
    import threading

    from ase.build import bulk
    from turbomace.gaudi.runtime import runtime

    rt = runtime()
    rng = np.random.default_rng(168)
    cases = []
    for rep in ((5, 5, 5), (6, 6, 4)):
        a = bulk("Cu", "fcc", a=3.6, cubic=True) * rep
        a.positions += rng.normal(0, 0.05, a.positions.shape)
        cases.append((np.ascontiguousarray(a.positions), np.ascontiguousarray(a.cell.array)))

    def prep(k, threads):
        pos, cell = cases[k]
        E, N = rt.neighbors(pos, cell, (True,) * 3, 5.0, threads=threads), len(pos)
        o = {"vec": np.empty((3, E), np.float32), "erow": np.empty(E, np.int32), "et": np.empty(E, np.float32),
             "snd": np.empty(E, np.int32), "rptr": np.empty(N + 1, np.int32), "sedge": np.empty(E, np.int32),
             "sptr": np.empty(N + 1, np.int32)}
        rt.graph_prep_last(pos, cell, 5.0 / 4096, 4096, o, threads=threads)
        return o

    def same(o, r):
        return all(np.array_equal(o[q], r[q]) for q in r)

    prev = rt.thread_pool(False)
    try:
        ref = [prep(k, 7) for k in range(2)]
        assert rt.thread_pool(True) is False
        assert all(same(prep(k, t), ref[k]) for k in range(2) for t in (7, 3, 12, 2))
        bad = []

        def worker(k, n):
            for i in range(n):
                if not same(prep(k, (7, 3, 12, 2)[i % 4]), ref[k]):
                    bad.append(k)

        th = [threading.Thread(target=worker, args=(k, 12)) for k in range(2)]
        th += [threading.Thread(target=worker, args=(k % 2, 1)) for k in range(6)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        assert not bad
    finally:
        rt.thread_pool(prev)


def test_coincident_atoms_raise():
    from ase import Atoms
    from turbomace.gaudi.runtime import GaudiError, runtime

    bad = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 0]], cell=[10, 10, 10], pbc=True)
    with pytest.raises(GaudiError, match="coincident"):
        runtime().neighbors(bad.positions, bad.cell.array, bad.pbc, 6.0)


def test_batch_matches_single_structures(model):
    a, _ = atoms_of("mp0_ops_108")
    b = a.copy()
    b.rattle(0.05, seed=3)
    c = atoms_of("mp0_864")[0]
    batch = model.compute([a, b, c], node_energy=True)
    n = 0
    for k, at in enumerate((a, b, c)):
        r = model.compute(at, node_energy=True)
        # edge order within a receiver differs (native list + counting sort): float32 rounding only
        assert abs(batch["energy"][k] - r["energy"]) < 1e-7 * len(at)
        assert np.abs(batch["forces"][n: n + len(at)] - r["forces"]).max() < 1e-5
        assert np.abs(batch["stress"][k] - r["stress"]).max() < 1e-7
        assert np.abs(batch["node_energy"][n: n + len(at)] - r["node_energy"]).max() < 1e-5
        n += len(at)
    assert batch["energy"].shape == (3,) and batch["stress"].shape == (3, 3, 3)


def test_ase_calculator_with_skin_list(model):
    """The ASE calculator's skin list holds edges beyond r_max; they must contribute nothing."""
    from turbomace.ase import TurboMACECalculator

    atoms, z = atoms_of("mp0_864")
    calc = TurboMACECalculator(model, skin=1.0)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    s = atoms.get_stress(voigt=False)
    r = model.compute(atoms)
    n = len(atoms)
    assert abs(e - r["energy"]) < 1e-7 * n  # float32 rounding: edge order and skin edges differ
    assert np.abs(f - r["forces"]).max() < 1e-5
    assert np.abs(s - r["stress"]).max() < 1e-7
    assert abs(e - z["ref/cpu_fp64_spline/energy"].sum()) < TOL_E * n
    atoms.positions += 0.01  # within the skin: the list is reused
    assert abs(atoms.get_potential_energy() - model.compute(atoms)["energy"]) < 1e-7 * n


def test_load_hpu():
    import turbomace

    with pytest.raises(ValueError, match="fp32"):
        turbomace.load(os.path.join(FIX, "mp0_medium.tmace"), device="hpu")
    m = turbomace.load(os.path.join(FIX, "mp0_medium.tmace"), device="hpu", precision="fp32")
    atoms, z = atoms_of("mp0_ops_108")
    r = m.compute(atoms)
    assert abs(r["energy"] - z["ref/cpu_fp64_exact/energy"].sum()) / len(atoms) < TOL_E


def test_r1_path_matches_r0():
    from turbomace.gaudi import GaudiModel

    m1 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), radial_path="R1")
    atoms, z = atoms_of("mp0_864")
    r = m1.compute(atoms)
    assert all(c.r1 for c in m1.conv_list)
    n = len(atoms)
    for ref in ("cpu_fp64_exact", "cpu_fp32_spline"):
        assert abs(r["energy"] - z[f"ref/{ref}/energy"].sum()) / n < TOL_E, ref
        assert np.abs(r["forces"] - z[f"ref/{ref}/forces"]).max() < TOL_F, ref
        assert np.abs(r["stress"] - z[f"ref/{ref}/stress"].reshape(3, 3)).max() < 2e-5, ref


def test_padded_edges_do_not_leak_between_calls():
    """Edge counts are padded to buckets; pad edges must stay out of every sum even when the buffers
    hold another structure's data (a fresh model, a batch first, then a single structure)."""
    from turbomace.gaudi import GaudiModel

    m = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    a, z = atoms_of("mp0_ops_108")
    c = atoms_of("mp0_864")[0]
    m.compute([c, a])
    r = m.compute(a)
    assert m.g["E"] > m.g["E_real"]
    assert np.abs(r["forces"] - z["ref/cpu_fp64_exact/forces"]).max() < TOL_F
    b = a.copy()
    b.rattle(0.01, seed=5)  # a different edge count in the same bucket reuses the recipes
    n = len(m.rt._nodes)
    m.compute(b)
    assert len(m.rt._nodes) == n


def test_r1_tiled_backward_matches_reference():
    """R1 with a tiny budget: dE/dR in tiles of receivers (offsets read from a tensor)."""
    from turbomace.gaudi import GaudiModel

    m = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), radial_path="R1", r1_budget=1)
    atoms, z = atoms_of("mp0_864")
    r = m.compute(atoms)
    n = len(atoms)
    assert all(c.r1 for c in m.conv_list) and len(m.g["r1_tiles"]) > 1
    for ref in ("cpu_fp64_exact", "cpu_fp32_spline"):
        assert abs(r["energy"] - z[f"ref/{ref}/energy"].sum()) / n < TOL_E, ref
        assert np.abs(r["forces"] - z[f"ref/{ref}/forces"]).max() < TOL_F, ref
        assert np.abs(r["stress"] - z[f"ref/{ref}/stress"].reshape(3, 3)).max() < 2e-5, ref


def test_other_structures_against_cpu_engine(model):
    """Beyond the fcc-metal fixtures: a non-periodic cluster and two rattled ionic crystals, against
    the fp64 CPU engine on the same program."""
    from ase.build import bulk, molecule

    import turbomace as tm

    cpu = tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu")
    nacl = bulk("NaCl", "rocksalt", a=5.64) * (3, 3, 3)
    nacl.rattle(0.05, seed=2)
    zno = bulk("ZnO", "wurtzite", a=3.25, c=5.2) * (4, 4, 3)
    zno.rattle(0.05, seed=3)
    for at in (molecule("C60"), nacl, zno):
        periodic = bool(at.pbc.all())
        rc, rg = cpu.compute(at, stress=periodic), model.compute(at, stress=periodic)
        assert abs(rc["energy"] - rg["energy"]) / len(at) < TOL_E
        assert np.abs(rc["forces"] - rg["forces"]).max() < TOL_F
        if periodic:
            assert np.abs(rc["stress"] - rg["stress"]).max() < 2e-5


def test_element_factorised_conv_matches_r0(model):
    """The first conv through its radial MLP's hidden layer (gen_conv's Z path) against the full tensor
    product (R0): one element (register accumulators) and three (accumulators by sender element)."""
    from ase.build import bulk

    from turbomace.gaudi import GaudiModel

    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), factorise=False)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
    cu.rattle(0.05, seed=4)
    for at in (cu, atoms_of("mp0_864")[0]):
        r, r0 = model.compute(at), m0.compute(at)
        assert model.conv_list[0].z and not m0.conv_list[0].z
        n = len(at)
        assert abs(r["energy"] - r0["energy"]) / n < 2e-7
        assert np.abs(r["forces"] - r0["forces"]).max() < 5e-6
        assert np.abs(r["stress"] - r0["stress"]).max() < 1e-7


def test_weights_first_symcon_matches_per_term(model):
    """Symmetric contractions with the weights folded into the coefficients per element (the default)
    against the per-term kernels, on one element and on three."""
    from ase.build import bulk

    from turbomace.gaudi import GaudiModel

    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), symcon_wf=False)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
    cu.rattle(0.05, seed=5)
    for at in (cu, atoms_of("mp0_864")[0]):
        r, r0 = model.compute(at), m0.compute(at)
        n = len(at)
        assert abs(r["energy"] - r0["energy"]) / n < 2e-7
        assert np.abs(r["forces"] - r0["forces"]).max() < 5e-6
        assert np.abs(r["stress"] - r0["stress"]).max() < 1e-7


def test_launch_plans_bitwise(model):
    """Steps replayed from launch plans give bitwise the results of the normal path: rattled geometries
    within one plan, element-set and size changes between plans, and the ASE calculator's skin list."""
    from ase.build import bulk

    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi import GaudiModel

    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), plans=False)
    assert model.plans
    cu = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
    rng = np.random.default_rng(7)
    seq = []
    for at in (atoms_of("mp0_ops_108")[0], cu, atoms_of("mp0_864")[0]):
        for _ in range(3):
            a = at.copy()
            a.positions += rng.normal(0, 0.02, a.positions.shape)
            seq.append(a)
    seq.append(atoms_of("mp0_ops_108")[0])
    for a in seq:
        r, r0 = model.compute(a), m0.compute(a)
        assert r["energy"] == r0["energy"]
        assert np.array_equal(r["forces"], r0["forces"]) and np.array_equal(r["stress"], r0["stress"])
    assert model._plans  # replays happened
    fs = []
    for m in (model, m0):
        a = atoms_of("mp0_864")[0]
        a.calc = TurboMACECalculator(m)
        f = []
        for _ in range(3):
            a.positions += 0.01
            f.append(a.get_forces().copy())
        fs.append(f)
    assert all(np.array_equal(x, y) for x, y in zip(*fs))


def test_skin_topology_reuse_bitwise(model):
    """A Verlet-skin list reused between rebuilds keeps its receiver and sender grouping (only edge
    vectors and spline locations are recomputed): MD gives bitwise the trajectory of a full graph prep
    every step, across a list rebuild (live-edge compaction off in both)."""
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet

    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi import GaudiModel

    m1 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    m1.live_edges = False
    m1.device_geometry = False  # the host geometry path (test_skin_device_geometry checks the card's)
    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    m0.reuse_topology = False
    traj = []
    for m in (m1, m0):
        at = atoms_of("mp0_ops_108")[0]
        MaxwellBoltzmannDistribution(at, temperature_K=1500, rng=np.random.default_rng(3))
        at.calc = TurboMACECalculator(m, skin=0.3)
        dyn = VelocityVerlet(at, 2.0 * units.fs)
        dyn.run(30)
        assert at.calc.neighbors.n_builds >= 2  # the list was rebuilt at least once
        traj.append((at.positions.copy(), at.get_forces().copy()))
    assert m1._topo is not None and m0._topo is None
    assert np.array_equal(traj[0][0], traj[1][0]) and np.array_equal(traj[0][1], traj[1][1])


def test_skin_live_edges():
    """Live-edge compaction of a reused skin list on the host path (the default above DGEO_MAX_EDGES): only
    edges inside r_max reach the card, which matches keeping every listed edge to float32 rounding, on reused
    and rebuilt lists."""
    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi import GaudiModel

    model = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    model.device_geometry = False
    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    m0.live_edges = False
    m0.device_geometry = False
    assert model.live_edges
    base = atoms_of("mp0_864")[0]
    a, b = base.copy(), base.copy()
    a.calc, b.calc = TurboMACECalculator(model, skin=0.5), TurboMACECalculator(m0, skin=0.5)
    rng = np.random.default_rng(11)
    n = len(base)
    for step in range(6):
        d = rng.normal(0, 0.03 if step < 5 else 0.3, (n, 3))  # the last step forces a rebuild
        a.positions += d
        b.positions += d
        fa, fb = a.get_forces(), b.get_forces()
        assert np.abs(fa - fb).max() < 5e-6
        assert abs(a.get_potential_energy() - b.get_potential_energy()) / n < 1e-7
        assert np.abs(a.get_stress() - b.get_stress()).max() < 1e-7
    assert model.g["E_real"] < len(model._topo["order"])  # skin edges were dropped


@pytest.mark.parametrize("case", ["mp0_ops_108", "mp0_864"])
def test_skin_device_geometry(model, case):
    """Skin lists below DGEO_MAX_EDGES form their edge geometry on the card from the atoms' displacements (#167):
    every listed edge stays in the graph. MD at 1500 K across list rebuilds, then cell changes, match the host
    geometry path (live compaction) to float32 rounding. 108 atoms run the R0 radial path, 864 atoms R1 with the
    Z path."""
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet

    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi import GaudiModel

    host = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    host.device_geometry = False
    assert model.device_geometry
    a = atoms_of(case)[0]
    n = len(a)
    MaxwellBoltzmannDistribution(a, temperature_K=1500, rng=np.random.default_rng(5))
    a.calc = TurboMACECalculator(model, skin=0.3)
    b = a.copy()
    b.calc = TurboMACECalculator(host, skin=0.3)
    dyn = VelocityVerlet(a, 2.0 * units.fs)

    def same():
        b.positions, b.cell = a.positions, a.cell
        assert abs(a.get_potential_energy() - b.get_potential_energy()) / n < 1e-7
        assert np.abs(a.get_forces() - b.get_forces()).max() < 2e-5
        assert np.abs(a.get_stress() - b.get_stress()).max() < 1e-7

    for _ in range(25):
        dyn.run(1)
        same()
    assert a.calc.neighbors.n_builds >= 2  # rebuilt at least once
    assert "dg" in model._topo and model.g["E_real"] == len(model._topo["order"])  # every listed edge, on the card
    for k in range(3):  # cell changes keep the list (new image shifts): the card's reference vectors follow
        a.set_cell(a.cell.array * (1.0 + 0.004 * (k + 1)), scale_atoms=True)
        same()


def test_md_nve_on_card(model):
    """GaudiModel.md_nve (#168): velocity Verlet with the displacements and velocities on the card follows ASE's
    VelocityVerlet with the same model across skin-list rebuilds (1500 K, 2 fs, skin 0.3), and conserves energy as
    well."""
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet

    from turbomace.ase import TurboMACECalculator

    a = atoms_of("mp0_ops_108")[0]
    MaxwellBoltzmannDistribution(a, temperature_K=1500, rng=np.random.default_rng(1))
    b = a.copy()
    log = model.md_nve(a, 40, timestep=2.0, skin=0.3, log_interval=10)
    b.calc = TurboMACECalculator(model, skin=0.3)
    VelocityVerlet(b, 2.0 * units.fs).run(40)
    assert np.abs(a.positions - b.positions).max() < 1e-4
    assert np.abs(a.get_velocities() - b.get_velocities()).max() < 1e-4
    e_tot = [ep + ek for _, ep, ek in log]
    assert len(log) == 4 and max(e_tot) - min(e_tot) < 2e-3 * len(a)
    assert abs(e_tot[-1] - (b.get_potential_energy() + b.get_kinetic_energy())) < 1e-4 * len(a)
    import turbomace as tm
    from turbomace.gaudi import GaudiModel

    d3 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), dispersion=tm.Dispersion(model="d3", method="pbe"))
    with pytest.raises(ValueError, match="dispersion"):  # its forces would silently lack the correction
        d3.md_nve(a, 1)


def test_batch_atom_buckets(model):
    """Batched graphs padded to atom-count buckets (isolated pad nodes, dropped from the results) give
    the unpadded results; batches of different sizes in the same buckets reuse every recipe."""
    from ase.build import bulk

    from turbomace.gaudi import GaudiModel

    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    m0.node_buckets = False
    assert model.node_buckets == "batch"
    batch = []
    for k, (el, n) in enumerate((("Cu", 2), ("Ni", 3), ("Al", 2), ("Cu", 3))):
        a = bulk(el, "fcc", a=3.6, cubic=True) * (n, n, 2)
        if k % 2:
            a.numbers[:5] = 13
        a.rattle(0.03, seed=k)
        batch.append(a)
    r, r0 = model.compute(batch), m0.compute(batch)
    assert model._node_sel is not None and m0._node_sel is None
    assert np.array_equal(r["energy"], r0["energy"]) and np.array_equal(r["forces"], r0["forces"])
    assert np.abs(r["stress"] - r0["stress"]).max() < 1e-12
    smaller = [a.copy() for a in batch]
    del smaller[0][[0, 1]]  # two atoms fewer: the same atom buckets
    n0 = len(model.rt._nodes)
    model.compute(smaller)
    n1 = len(model.rt._nodes)
    m0.compute(smaller)
    assert n1 - n0 < len(model.rt._nodes) - n1  # fewer new recipes than the unpadded model needs


def test_compute_pipelined(model):
    """Batches evaluated by compute_pipelined (two model copies on two threads) give bitwise the results
    of compute, in order."""
    from ase.build import bulk

    rng = np.random.default_rng(9)
    batches = []
    for k in range(5):
        b = []
        for el in ("Cu", "Ni"):
            a = bulk(el, "fcc", a=3.6, cubic=True) * (2, 2, 2 + k % 2)
            a.positions += rng.normal(0, 0.03, a.positions.shape)
            b.append(a)
        batches.append(b)
    seq = [model.compute(b) for b in batches]
    pip = list(model.compute_pipelined(batches))
    assert len(pip) == len(seq)
    for r, r0 in zip(pip, seq):
        assert np.array_equal(r["energy"], r0["energy"]) and np.array_equal(r["forces"], r0["forces"])


def test_compute_pipelined_single_structures(model):
    """Single-structure chunks through compute_pipelined: both threads take the native neighbour list
    (tmg_neighbors, then tmg_graph_prep_last). With the list's state shared by the process, one thread's
    search resized the other's buffers mid-read and the process aborted (glibc double free, #405).
    Structures of the same size, so a mixed-up list would also pass the atom-count check."""
    from ase.build import bulk

    rng = np.random.default_rng(405)
    chunks = []
    for _ in range(8):
        a = bulk("Cu", "fcc", a=3.6, cubic=True) * (6, 6, 6)
        a.positions += rng.normal(0, 0.01, a.positions.shape)
        chunks.append([a])
    seq = [model.compute(c) for c in chunks]
    for _ in range(3):
        pip = list(model.compute_pipelined(chunks))
        assert len(pip) == len(seq)
        for r, r0 in zip(pip, seq):
            assert np.array_equal(r["energy"], r0["energy"]) and np.array_equal(r["forces"], r0["forces"])


def test_compute_torch_matches_compute(model):
    """compute_torch on host tensors (the batched drivers' entry point) gives compute()'s results."""
    import torch

    from turbomace.neighbors import build_graph

    at, _ = atoms_of("mp0_ops_108")
    ref = model.compute(at)
    g, _, _ = build_graph([at], model.r_max, model.species_of)
    t = lambda a, d: torch.from_numpy(np.ascontiguousarray(a, dtype=d))  # noqa: E731
    res = model.compute_torch(t(g.positions, np.float64), t(g.species, np.int32), t(g.system, np.int32),
                              t(g.sender, np.int32), t(g.receiver, np.int32), t(g.shifts, np.float64), 1,
                              node_energy=True)
    assert abs(float(res["energy"][0]) - ref["energy"]) < 1e-6 * len(at)
    assert np.abs(res["forces"].numpy() - ref["forces"]).max() < 1e-5
    vol = abs(np.linalg.det(at.cell.array))
    assert np.abs(res["dE_dstrain"][0].numpy() / vol - ref["stress"]).max() < 1e-7
    assert abs(float(res["node_energy"].sum()) - float(res["energy"][0])) < 1e-8 * len(at)


@pytest.mark.parametrize("dgeo", [False, True])
def test_skin_shifts_compared_by_value(model, dgeo):
    """compute_torch on a skin list (version >= 0): a new shift tensor with the same values keeps the stored
    permuted shifts (the drivers form a new one every step, #409), and changed values replace them."""
    import torch

    from turbomace.neighbors import build_graph

    at, _ = atoms_of("mp0_864")
    g, _, _ = build_graph([at], model.r_max, model.species_of)
    t = lambda a, d: torch.from_numpy(np.array(a, dtype=d))  # noqa: E731

    def call(shifts, version):
        return model.compute_torch(t(g.positions, np.float64), t(g.species, np.int32), t(g.system, np.int32),
                                   t(g.sender, np.int32), t(g.receiver, np.int32), t(shifts, np.float64), 1,
                                   version=version)

    old = model.device_geometry
    model.device_geometry = dgeo
    try:
        r0 = call(g.shifts, 7001)
        sh0 = model._topo["sh"]
        r1 = call(g.shifts, 7001)  # a new tensor, same values
        assert model._topo["sh"] is sh0
        assert torch.equal(r0["forces"], r1["forces"]) and torch.equal(r0["energy"], r1["energy"])
        moved = np.asarray(g.shifts) * 1.002
        r2 = call(moved, 7001)
        assert model._topo["sh"] is not sh0
        r3 = call(moved, -1)  # no stored grouping
        assert np.abs(r2["forces"].numpy() - r3["forces"].numpy()).max() < 1e-5
        assert abs(float(r2["energy"][0]) - float(r3["energy"][0])) < 1e-6 * len(at)
        assert abs(float(r2["energy"][0]) - float(r0["energy"][0])) > 1e-6
    finally:
        model.device_geometry = old


def test_plan_key_separates_geometry_paths(model):
    """A host-geometry step and a device-geometry step of the same sizes (#167) must not share a launch plan: the
    device-geometry step replayed the host plan, which re-uploaded the last host call's edge vectors."""
    import torch

    from turbomace.neighbors import build_graph

    assert model.device_geometry
    at, _ = atoms_of("mp0_864")
    g, _, _ = build_graph([at], model.r_max, model.species_of)
    t = lambda a, d: torch.from_numpy(np.array(a, dtype=d))  # noqa: E731

    def energy(shifts, version):
        r = model.compute_torch(t(g.positions, np.float64), t(g.species, np.int32), t(g.system, np.int32),
                                t(g.sender, np.int32), t(g.receiver, np.int32), t(shifts, np.float64), 1,
                                version=version)
        return float(r["energy"][0])

    moved = np.asarray(g.shifts) * 1.002
    ref = energy(g.shifts, -1)  # host geometry (no skin list), records the key's plan
    energy(moved, -1)
    energy(moved, -1)  # the host plan replays, its pinned edge vectors hold the moved geometry
    dev = energy(g.shifts, 7002)  # a skin list below DGEO_MAX_EDGES: device geometry, same sizes
    assert abs(dev - ref) < 1e-6 * len(at)
    assert abs(energy(moved, -1) - dev) > 1e-3


def test_plan_key_audit_mixed_call_modes(model):
    """Every way of calling one model at the same sizes, interleaved on new geometries, against a model without
    launch plans (#167): before the geometry path was in the plan key, 33 of 63 such calls returned an earlier
    call's results."""
    import torch

    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi import GaudiModel
    from turbomace.neighbors import build_graph

    base, _ = atoms_of("mp0_864")
    ref = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), plans=False)
    calc = TurboMACECalculator(model, skin=0.3)
    rng = np.random.default_rng(0)
    t = lambda a, d: torch.from_numpy(np.array(a, dtype=d))  # noqa: E731
    version = [6000]

    def skin_list(a):
        version[0] += 1
        g, _, _ = build_graph([a], model.r_max, model.species_of)
        return float(model.compute_torch(t(g.positions, np.float64), t(g.species, np.int32), t(g.system, np.int32),
                                         t(g.sender, np.int32), t(g.receiver, np.int32), t(g.shifts, np.float64), 1,
                                         version=version[0])["energy"][0])

    def ase(a):
        a = a.copy()
        a.calc = calc
        return float(a.get_potential_energy())

    modes = [lambda a: float(model.compute(a)["energy"]), lambda a: float(model.compute([a, a.copy()])["energy"][0]),
             skin_list, ase]
    for k in [0, 2, 1, 3, 3, 0, 2, 1, 2, 3, 0, 1]:
        a = base.copy()
        a.positions += rng.normal(0, 0.02, a.positions.shape)
        assert abs(modes[k](a) - float(ref.compute(a)["energy"])) / len(a) < 1e-6, k


def test_md_driver_nve_follows_cpu_engine(model):
    """turbomace.md (NVE) with the Gaudi model follows the fp64 CPU engine's trajectory."""
    import turbomace as tm
    from turbomace.md import MD, NVE

    at, _ = atoms_of("mp0_ops_108")
    cpu = tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu")
    runs = [MD(m, ensemble=NVE(), timestep=1.0, seed=3, log_interval=10).run([at.copy()], temperature=300, steps=40)[0]
            for m in (model, cpu)]
    assert not runs[0].failed and runs[0].steps == 40
    assert np.abs(runs[0].atoms.positions - runs[1].atoms.positions).max() < 1e-5
    assert abs(runs[0].energy - runs[1].energy) < TOL_E * len(at)


def test_relax_driver_matches_cpu_engine(model):
    """turbomace.relax with the Gaudi model reaches the CPU engine's energies."""
    import turbomace as tm
    from turbomace.relax import NoCell, Relaxation

    at, _ = atoms_of("mp0_ops_108")
    structs = []
    for i in range(2):
        s = at.copy()
        s.rattle(0.05, seed=i)
        structs.append(s)
    cpu = tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu")
    out = [Relaxation(m, cell=NoCell()).run([s.copy() for s in structs], fmax=0.02, steps=300) for m in (model, cpu)]
    for a, b in zip(*out):
        assert a.converged and b.converged
        assert abs(a.energy - b.energy) < 1e-4


def test_structures_without_edges(model):
    """Isolated atoms (no neighbour within r_max) get the element-only energies, zero forces and stress,
    alone and in a batch with a structure that has edges."""
    import turbomace as tm
    from ase import Atoms

    cpu = tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu")
    single = Atoms("Si", positions=[[0, 0, 0]], cell=[20, 20, 20], pbc=False)
    far = Atoms("SiO", positions=[[0, 0, 0], [8, 0, 0]], cell=[30, 30, 30], pbc=False)
    bulk, _ = atoms_of("mp0_ops_108")
    for structs in ([single], [far], [single, far, bulk]):
        r, c = model.compute(structs), cpu.compute(structs)
        assert np.abs(np.atleast_1d(r["energy"]) - np.atleast_1d(c["energy"])).max() < TOL_E * 108
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
    r = model.compute(far)
    assert np.all(r["forces"] == 0) and np.all(r["stress"] == 0)


def test_compute_graph_and_memory_report(model):
    from turbomace.neighbors import build_graph

    at, _ = atoms_of("mp0_ops_108")
    ref = model.compute(at, node_energy=True)
    g, _, _ = build_graph([at], model.r_max, model.species_of)
    res = model.compute_graph(g, node_energy=True)
    assert abs(res["energy"][0] - ref["energy"]) < 1e-6 * len(at)
    assert np.abs(res["forces"] - ref["forces"]).max() < 1e-5
    assert np.abs(res["node_energy"] - ref["node_energy"]).max() < 1e-6
    rep = model.memory_report()
    assert rep["total"] == sum(rep["buffers"].values()) == sum(rep["by_owner"].values()) > 0
    assert any(k.startswith("model/") for k in rep["buffers"])


def test_card_index(model):
    """device="hpu:N" picks the job's N-th card; a process serves one card."""
    import turbomace as tm

    from turbomace.gaudi.runtime import GaudiError

    assert model.card == 0 and model.rt.module == tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="hpu:0",
                                                            precision="fp32").rt.module
    with pytest.raises(GaudiError, match="one card per process"):
        tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="hpu:1", precision="fp32")


@pytest.fixture(scope="module")
def cpu_model():
    import turbomace as tm

    return tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu")


def _cluster():
    """A 30-atom non-periodic cluster cut from the 108-atom fixture."""
    at, _ = atoms_of("mp0_ops_108")
    c = at[np.argsort(np.linalg.norm(at.positions - at.positions.mean(0), axis=1))[:30]]
    c.pbc = False
    c.cell = [40, 40, 40]
    c.center()
    return c


def test_rotation_translation_invariance(model):
    from scipy.spatial.transform import Rotation

    c = _cluster()
    ref = model.compute(c)
    R = Rotation.from_euler("xyz", [0.3, -1.1, 2.0]).as_matrix()
    r = c.copy()
    r.positions = (c.positions - c.positions.mean(0)) @ R.T + c.positions.mean(0) + [1.7, -0.4, 2.2]
    out = model.compute(r)
    assert abs(out["energy"] - ref["energy"]) < 1e-6 * len(c)
    assert np.abs(out["forces"] - ref["forces"] @ R.T).max() < 2e-5


def test_periodic_translation_invariance(model):
    at, _ = atoms_of("mp0_ops_108")
    ref = model.compute(at)
    t = at.copy()
    t.positions += [3.3, -7.1, 0.9]
    t.wrap()
    out = model.compute(t)
    assert abs(out["energy"] - ref["energy"]) < 1e-6 * len(at)
    assert np.abs(out["forces"] - ref["forces"]).max() < 2e-5
    assert np.abs(out["stress"] - ref["stress"]).max() < 1e-7


def test_triclinic_cell_against_cpu(model, cpu_model):
    from ase.build import bulk

    at = bulk("Si", "diamond", a=5.43) * (3, 3, 3)  # fcc primitive cell: non-orthogonal
    at.rattle(0.05, seed=4)
    at.set_cell(at.cell.array @ np.array([[1, 0.04, 0], [0, 1, -0.03], [0.02, 0, 1]]), scale_atoms=True)
    r, c = model.compute(at), cpu_model.compute(at)
    assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
    assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
    assert np.abs(r["stress"] - c["stress"]).max() < 2e-5


def test_near_cutoff_dimer(model, cpu_model):
    """Pairs just inside and outside r_max: energies follow the CPU engine and are continuous at r_max."""
    from ase import Atoms

    rc = model.r_max
    es = []
    for d in (rc - 1e-3, rc - 1e-6, rc + 1e-6, rc + 1e-3):
        at = Atoms("SiO", positions=[[0, 0, 0], [d, 0, 0]], cell=[30, 30, 30], pbc=False)
        r, c = model.compute(at), cpu_model.compute(at)
        assert abs(r["energy"] - c["energy"]) < TOL_E * 2
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
        es.append(r["energy"])
    assert abs(es[1] - es[2]) < 1e-5  # no jump at the cutoff


def test_release_workspace_keeps_results(model):
    at, z = atoms_of("mp0_ops_108")
    before = model.compute(at)
    held = model.memory_report()["total"]
    freed = model.release_workspace()
    assert 0 < freed <= held and model.memory_report()["total"] == held - freed
    after = model.compute(at)
    assert after["energy"] == before["energy"] and np.array_equal(after["forces"], before["forces"])


@pytest.mark.slow
def test_out_of_memory_leaves_model_usable(model):
    """A structure too large for the card raises GaudiOutOfMemory (a MemoryError); the buffers grown for it are
    freed and later calls give the same results."""
    from turbomace.gaudi.runtime import GaudiOutOfMemory

    at, _ = atoms_of("mp0_ops_108")
    ref = model.compute(at)
    big, _ = atoms_of("mp0_97556")
    with pytest.raises(GaudiOutOfMemory) as err:
        model.compute(big.repeat((2, 2, 1)))
    assert isinstance(err.value, MemoryError) and err.value.device_oom
    out = model.compute(at)
    assert out["energy"] == ref["energy"] and np.array_equal(out["forces"], ref["forces"])
    model.release_workspace()


def _entry_call(model, at, entry):
    """One evaluation of ``at`` through ``entry``: ``compute`` (ASE atoms) or ``compute_graph`` (a prebuilt graph, the
    path compute_torch and the drivers share)."""
    if entry == "compute":
        return model.compute(at)
    from turbomace.neighbors import build_graph

    g, _, _ = build_graph([at], model.r_max, model.species_of)
    r = model.compute_graph(g, forces=True, virial=True)
    return {"energy": r["energy"], "forces": r["forces"], "stress": r["dE_dstrain"]}


def _workspace_case(model, entry="compute"):
    """(structure, its result on a fresh workspace, constant bytes held, workspace bytes it needs) for the #403 tests."""
    at, _ = atoms_of("mp0_ops_108")
    at = at.repeat((2, 1, 1))
    model.release_workspace()
    const = model.rt.held
    ref = _entry_call(model, at, entry)
    need = model.rt.held - const
    model.release_workspace()
    return at, ref, const, need


@pytest.mark.parametrize("entry", ["compute", "compute_graph", "compute_d3"])
def test_out_of_memory_with_kept_workspace_is_repeated(model, entry):
    """#403: a call that runs out of device memory only because of workspace kept from earlier calls (buffers never
    shrink; plan keys keep the buffers that grew while they recorded) releases it and is repeated once, with a
    notice; the result is that of a fresh workspace. Without the repeat (oom_retry False) it raises. The kept
    workspace is a ballast buffer of the size the call needs, and the runtime's cap (mem_limit) lets the call fit
    only without it. Through compute, compute_graph (the compute_torch/driver path) and a model with D3 on the card
    (its job is started before the step and joined after the release)."""
    import warnings

    import turbomace as tm
    from turbomace.gaudi.runtime import GaudiOutOfMemory

    m = model
    if entry == "compute_d3":
        if not getattr(__import__("turbomace._core", fromlist=["x"]), "has_host_dispersion", False):
            pytest.skip("turbomace built without host dispersion")
        from turbomace.gaudi import GaudiModel

        m = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), dispersion=tm.Dispersion(model="d3", method="pbe"))
        assert m._d3_card is not None
    call = "compute" if entry == "compute_d3" else entry
    at, ref, _, need = _workspace_case(m, call)
    rt = m.rt
    m.notices.clear()  # emitted once per model: an earlier test may have repeated a call
    try:
        for retry in (False, True):
            m.release_workspace()
            m.buf.get("test_kept_workspace", need)  # workspace an earlier call left behind
            rt.mem_limit = rt.held + need // 2  # the call fits only once the ballast is gone
            m.oom_retry = retry
            if not retry:
                with pytest.raises(GaudiOutOfMemory):
                    _entry_call(m, at, call)
                continue
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = _entry_call(m, at, call)
            assert any(issubclass(w.category, tm.TurboMACEWarning) and "out of device memory" in str(w.message)
                       for w in caught)
            assert "test_kept_workspace" not in m.buf.bufs
            assert np.array_equal(out["energy"], ref["energy"]) and np.array_equal(out["forces"], ref["forces"])
            assert np.array_equal(out["stress"], ref["stress"])
    finally:
        rt.mem_limit = None
        m.oom_retry = True
        m.release_workspace()


def test_out_of_memory_without_kept_workspace_fails_once(model):
    """#403: a call too large for the card with nothing kept from earlier calls raises at once (no repeat: the release
    frees nothing held before it), so the batched drivers' back-off takes over; the model stays usable."""
    from turbomace.gaudi.runtime import GaudiOutOfMemory

    at, ref, const, need = _workspace_case(model)
    rt = model.rt
    calls = []
    once = model._compute_once
    try:
        model._compute_once = lambda *a, **k: (calls.append(1), once(*a, **k))[1]
        rt.mem_limit = const + need // 2
        with pytest.raises(GaudiOutOfMemory):
            model.compute(at)
        assert len(calls) == 1
    finally:
        del model._compute_once
        rt.mem_limit = None
    out = model.compute(at)
    assert out["energy"] == ref["energy"] and np.array_equal(out["forces"], ref["forces"])
    model.release_workspace()


@pytest.mark.parametrize("kind,on_card", [("d3", True), ("d3", False), ("d4", True)])
def test_dispersion_matches_cpu_engine(kind, on_card):
    """D3(BJ) and D4 with device="hpu" (#191): D3(BJ) on the card (gaudi/d3.py), or with ``dispersion_on_card=False``
    and for D4 the host contexts, added to the card's results, matching the CPU engine with the same correction on a
    slab with a molecule, a bulk cell, a molecule and a batch; and the MD driver path (compute_torch with cells and
    pbc)."""
    import turbomace as tm
    from ase.build import bulk, graphene, molecule
    from turbomace.gaudi import GaudiModel
    from turbomace.md import MD, NVE

    if not getattr(__import__("turbomace._core", fromlist=["x"]), "has_host_dispersion", False):
        pytest.skip("turbomace built without host dispersion")
    disp = tm.Dispersion(model=kind, method="pbe")
    path = os.path.join(FIX, "mp0_medium.tmace")
    if on_card:
        g = tm.load(path, device="hpu", precision="fp32", dispersion=disp)
    else:
        g = GaudiModel(path, dispersion=disp, dispersion_on_card=False)
    cpu = tm.load(path, device="cpu", dispersion=disp)
    assert isinstance(g, GaudiModel) and g.dispersion is disp  # load() passes it through (#191)
    assert (g._d3_card is not None) == (on_card and kind == "d3")
    gr = graphene(a=2.46, vacuum=8.0) * (4, 4, 1)
    gr.pbc = True
    benz = molecule("C6H6")
    benz.translate(gr.get_center_of_mass() - benz.get_center_of_mass() + [0, 0, 3.4])
    si = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    si.rattle(0.05, seed=1)
    mol = molecule("CH3CH2OH")
    mol.center(6.0)
    cases = [gr + benz, si, mol]
    for at in cases:
        st = bool(at.pbc.all())
        r, c = g.compute(at, stress=st), cpu.compute(at, stress=st)
        assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
        if st:
            assert np.abs(r["stress"] - c["stress"]).max() < TOL_E
    r, c = g.compute(cases, stress=False), cpu.compute(cases, stress=False)
    assert np.abs(np.asarray(r["energy"]) - np.asarray(c["energy"])).max() < TOL_E * len(mol)
    runs = [MD(m, ensemble=NVE(), timestep=1.0, seed=3, log_interval=5).run(
        [(gr + benz).copy()], temperature=300, steps=10)[0] for m in (g, cpu)]
    assert not runs[0].failed and np.abs(runs[0].atoms.positions - runs[1].atoms.positions).max() < 1e-5
    if g._d3_card is not None:  # a slightly strained cell keeps the card's lists (the host engine's reuse rule)
        g.compute(si)
        n0 = g._d3_card.stats["rebuilds"]
        for k in (1, 2):
            st_ = si.copy()
            st_.set_cell(si.cell.array * (1 + 0.001 * k), scale_atoms=True)
            r, c = g.compute(st_), cpu.compute(st_)
            assert abs(r["energy"] - c["energy"]) < TOL_E * len(st_)
            assert np.abs(r["stress"] - c["stress"]).max() < TOL_E
        assert g._d3_card.stats["rebuilds"] == n0


def test_torch_op_energy_gradient(model):
    """turbomace.torch_op.energy with the Gaudi model (#155): per-system energies and dE/dpositions through autograd
    on CPU tensors match the fp64 CPU engine, for a batch of two structures; a torch optimiser step lowers the
    energy."""
    import torch
    import turbomace as tm
    from turbomace.neighbors import build_graph
    from turbomace.torch_op import energy

    at, _ = atoms_of("mp0_ops_108")
    second = at.copy()
    second.rattle(0.03, seed=5)
    cpu = tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu")
    g, cells, pbcs = build_graph([at, second], model.r_max, model.species_of)
    t = lambda v, dt: torch.as_tensor(np.ascontiguousarray(v), dtype=dt)  # noqa: E731
    idx = [t(v, torch.int32) for v in (g.species, g.system, g.sender, g.receiver)]
    grads = []
    for m in (model, cpu):
        pos = t(g.positions, torch.float64).requires_grad_(True)
        e = energy(m, pos, *idx, t(g.shifts, torch.float64), 2)
        grad, = torch.autograd.grad(e.sum(), pos)
        grads.append((e.detach().numpy(), grad.numpy()))
    (eg, gg), (ec, gc) = grads
    assert np.abs(eg - ec).max() < TOL_E * len(at)
    assert np.abs(gg - gc).max() < TOL_F
    pos = t(g.positions, torch.float64).requires_grad_(True)
    opt = torch.optim.SGD([pos], lr=1e-3)
    e0 = energy(model, pos, *idx, t(g.shifts, torch.float64), 2).sum()
    e0.backward()
    opt.step()
    e1 = energy(model, pos.detach(), *idx, t(g.shifts, torch.float64), 2).sum()
    assert float(e1) < float(e0)


def test_torchsim_model_matches_cpu_engine(model):
    """torch-sim with the Gaudi model (#155): TorchSimModel on host tensors gives the CPU engine's energies, forces
    and stress for a batch of two cells while the Verlet skin is reused, and a short torch-sim NVE run (seeded) follows
    the CPU engine's trajectory."""
    ts = pytest.importorskip("torch_sim")
    import torch
    import turbomace as tm
    from turbomace.torchsim import TorchSimModel

    at, _ = atoms_of("mp0_ops_108")
    second = at.copy()
    second.rattle(0.03, seed=5)
    cpu = tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu")
    ours, ref = TorchSimModel(model, skin=0.5), TorchSimModel(cpu, skin=0.5)
    state = ts.io.atoms_to_state([at, second], device=torch.device("cpu"), dtype=torch.float64)
    rng = np.random.default_rng(0)
    versions = set()
    for _ in range(4):
        a, b = ours(state), ref(state)
        assert torch.abs(a["energy"] - b["energy"]).max() < TOL_E * len(at)
        assert torch.abs(a["forces"] - b["forces"]).max() < TOL_F
        assert torch.abs(a["stress"] - b["stress"]).max() < TOL_E
        versions.add(ours._cache["version"])
        state.positions = state.positions + 0.01 * torch.from_numpy(rng.normal(size=(state.n_atoms, 3)))
    assert len(versions) < 4  # the skin list was reused
    finals = []
    for m in (ours, ref):
        torch.manual_seed(7)
        st = ts.io.atoms_to_state([at], device=torch.device("cpu"), dtype=torch.float64)
        finals.append(ts.integrate(st, m, integrator=ts.Integrator.nve, n_steps=20, temperature=300.0,
                                   timestep=0.001).positions)
    assert torch.abs(finals[0] - finals[1]).max() < 1e-5


def test_elem_linear_bias_matches_cpu_engine():
    """Element-dependent linears with a bias (#162): MP-0 medium with a random bias on the scalar block of both
    skip linears (sc0 is evaluated on the host from species, sc1 on the card) matches the CPU engine running the
    same program, for a bulk cell and a two-element batch. MACE checkpoints have no such bias; the program format and
    the CPU engine allow it."""
    import turbomace as tm
    from turbomace import Program
    from turbomace.gaudi import GaudiModel

    prog = Program.load(os.path.join(FIX, "mp0_medium.tmace"))
    rng = np.random.default_rng(11)
    n = 0
    for op in prog.ops:
        if op.op == "elem_linear":
            mo, lo, _ = op.attrs["irreps_out"][0]
            assert lo == 0
            op.params["b0"] = prog.add_tensor("elem_linear_b", rng.normal(0, 0.05, mo))
            op.attrs["bias_blocks"] = [0]
            n += 1
    assert n == 2
    from turbomace.gaudi.model import check_program

    assert not check_program(prog)
    g, cpu = GaudiModel(prog), tm.load(prog, device="cpu")
    at, _ = atoms_of("mp0_ops_108")
    second = at.copy()
    second.rattle(0.03, seed=2)
    plain = tm.load(os.path.join(FIX, "mp0_medium.tmace"), device="cpu").compute(at)["energy"]
    for k in range(5):  # past plan recording and fusion
        r, c = g.compute([at, second]), cpu.compute([at, second])
        assert np.abs(np.asarray(r["energy"]) - np.asarray(c["energy"])).max() < TOL_E * len(at)
        assert np.abs(np.asarray(r["forces"]) - np.asarray(c["forces"])).max() < TOL_F
    assert abs(c["energy"][0] - plain) > 1e-3  # the bias changes the energy


def test_first_call_recorded(model):
    """A fresh model records its launch plan in the first call (#166): the one-off constant uploads of that call
    (identity and selection matrices, element tables) do not spoil the recording, so the second call is already
    a replay, bitwise equal to the normal path."""
    from turbomace.gaudi import GaudiModel

    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), plans=False)
    at, _ = atoms_of("mp0_ops_108")
    rng = np.random.default_rng(11)
    frames = []
    for _ in range(3):
        a = at.copy()
        a.positions += rng.normal(0, 0.01, a.positions.shape)
        frames.append(a)
    refs = [m0.compute(a) for a in frames]  # first: allocations by another model invalidate recorded plans
    fresh = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    for k, (a, r0) in enumerate(zip(frames, refs)):
        r = fresh.compute(a)
        assert r["energy"] == r0["energy"] and np.array_equal(r["forces"], r0["forces"])
        assert np.array_equal(r["stress"], r0["stress"])
        assert [v[5] for v in fresh._plans.values()] == [k]  # recorded in call 1, replayed from call 2


def test_recording_constants_and_frees(model):
    """Constant uploads (``Buffers.put``) neither enter nor spoil a recording. A buffer that grows while recording
    keeps its old allocation (launches recorded before the growth hold its address) until the recording's owner
    frees it; any other free while recording makes the plan unusable."""
    from turbomace.gaudi.runtime import Buffers

    rt = model.rt
    b = Buffers(rt)
    try:
        rt.record_start()
        b.put("c", np.arange(64, dtype=np.float32))
        rt.record(0, 0)
        plan = rt.record_stop(strict=True)
        assert plan and rt.L.tmg_plan_size(plan) == 1
        rt.plan_free(plan)
        old = b.get("w", 256)
        rt.record_start()
        assert b.get("w", 4096) != old  # grows: the old buffer is kept, not freed
        rt.record(0, 0)
        plan = rt.record_stop(strict=True)
        assert plan
        rt.plan_free(plan)
        assert rt.take_deferred() == [old]
        rt.free_deferred([old])
        tmp = rt.malloc(256)
        rt.record_start()
        rt.free(tmp)
        rt.record(0, 0)
        assert rt.record_stop(strict=False) == 0
    finally:
        rt.sync()
        b.release()
        for a, _ in b.bufs.values():
            rt.free(a)


def test_host_tables_reproducible_across_processes():
    """The spline tables are built on the host with the reference executor; with several torch threads the first
    float64 torch.sin of a process was sometimes off by up to 7e-9 (a torch 2.8 CPU bug, more frequent with
    turbomace._core loaded), which made about one model in four give results that differ at float32 rounding
    level (#164). The first table of each fresh process must be bitwise the same."""
    import subprocess
    import sys

    code = ("import hashlib, turbomace._core; from turbomace.program import Program; "
            "from turbomace.gaudi.model import spline_table, split_wide_convs, pad_channels; "
            f"p = split_wide_convs(pad_channels(Program.load({os.path.join(FIX, 'mp0_medium.tmace')!r}))); "
            "print(hashlib.sha1(spline_table(p, 4096)[0].tobytes()).hexdigest())")
    # the process's own thread count (18 on a Sol Gaudi allocation shows it in most processes; 8 threads did not)
    hashes = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
              .stdout.split()[-1] for _ in range(6)}
    assert len(hashes) == 1


def test_background_fusion(model, monkeypatch):
    """Background fusion (#166): the key keeps replaying its unfused segments while a thread fuses them; the first
    call after the thread finishes swaps the fused plans in. Results stay bitwise those of the normal path."""
    from turbomace.gaudi import GaudiModel

    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), plans=False)
    at, _ = atoms_of("mp0_ops_108")
    rng = np.random.default_rng(5)
    frames = []
    for _ in range(8):
        a = at.copy()
        a.positions += rng.normal(0, 0.01, a.positions.shape)
        frames.append(a)
    refs = [m0.compute(a) for a in frames]
    model.release_workspace()  # no plans from earlier tests
    monkeypatch.setattr(model, "fuse_async", True)
    monkeypatch.setattr(model, "FUSE_WAIT_MAX", model.FUSE_AFTER)  # do not wait for the recipe prefetch
    started = None
    for k, (a, r0) in enumerate(zip(frames, refs)):
        r = model.compute(a)
        assert r["energy"] == r0["energy"] and np.array_equal(r["forces"], r0["forces"])
        if model._fusing and started is None:
            started = k
            (key, (thread, _)), = model._fusing.items()
            unfused = model._plans[key][:2]
            thread.join()
    assert started is not None and not model._fusing
    fused = model._plans[key][:2]
    assert fused != unfused
    assert any(model.rt.L.tmg_plan_kind(fused[0], i) == 6 for i in range(model.rt.L.tmg_plan_size(fused[0])))


def test_fusion_waits_for_recipe_prefetch(model, monkeypatch):
    """Fuse-on-ready (#166): while the key's recipe prefetch has not landed, the key keeps replaying its unfused
    plan; it is fused on the first call after the prefetch reports ready, or after FUSE_WAIT_MAX replays. Results
    stay bitwise those of the normal path throughout."""
    from turbomace.gaudi import GaudiModel

    m0 = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"), plans=False)
    at, _ = atoms_of("mp0_ops_108")
    rng = np.random.default_rng(3)
    model.release_workspace()  # no plans from earlier tests
    ready = [False]
    monkeypatch.setattr(model.rt, "prefetch_ready", lambda handle: ready[0])
    monkeypatch.setattr(model, "fuse_async", False)

    def call():
        a = at.copy()
        a.positions += rng.normal(0, 0.01, a.positions.shape)
        r, r0 = model.compute(a), m0.compute(a)
        assert r["energy"] == r0["energy"] and np.array_equal(r["forces"], r0["forces"])

    for _ in range(6):  # record, then replays past FUSE_AFTER: not fused while the prefetch is pending
        call()
    assert len(model._plans) == 1 and len(model._plan_pf) == 1
    ready[0] = True
    call()
    assert not model._plan_pf  # fused on the next call
    call()
    ready[0] = False
    monkeypatch.setattr(model, "FUSE_WAIT_MAX", 4)
    model.release_workspace()
    for _ in range(8):  # never ready: fused anyway after FUSE_WAIT_MAX replays
        call()
    assert not model._plan_pf


def test_other_models_allocations_keep_plans():
    """A model's plan key holds its own allocation generation (#179): another model on the same runtime allocating
    and freeing (a larger structure, release_workspace) leaves its plans valid, so it keeps replaying, bitwise equal
    to the normal path. Its own frees still drop them."""
    from turbomace.gaudi import GaudiModel

    path = os.path.join(FIX, "mp0_medium.tmace")
    a, b, m0 = GaudiModel(path), GaudiModel(path), GaudiModel(path, plans=False)
    small, big = atoms_of("mp0_ops_108")[0], atoms_of("mp0_864")[0]
    ref = m0.compute(small)
    for _ in range(2):
        a.compute(small)
    (key, rec), = a._plans.items()
    gen, rt_gen = a._alloc_gen(), a.rt.gen
    b.compute(big)
    b.release_workspace()
    b.compute(small)
    assert b.rt is a.rt and a.rt.gen != rt_gen  # the runtime-wide generation moved (it used to drop a's plans)
    r = a.compute(small)
    assert a._alloc_gen() == gen and list(a._plans) == [key] and a._plans[key][5] == rec[5] + 1
    assert r["energy"] == ref["energy"] and np.array_equal(r["forces"], ref["forces"])
    assert np.array_equal(r["stress"], ref["stress"])
    a.release_workspace()
    assert a._alloc_gen() != gen and not a._plans
    r = a.compute(small)
    assert r["energy"] == ref["energy"] and np.array_equal(r["forces"], ref["forces"])



def _mic_max(a, b):
    from ase.geometry import find_mic

    d, _ = find_mic(a.positions - b.positions, a.cell, a.pbc)
    return float(np.abs(d).max())


@pytest.mark.parametrize("kind", ["langevin", "bussi"])
def test_md_nvt_on_card_matches_driver(model, kind):
    """GaudiModel.md_nvt (#168): Langevin (BAOAB) and Bussi with the state on the card follow turbomace.md's MD with
    the same model, thermostat, seed and counter-based noise step for step (40 steps at 2 fs across skin-list
    rebuilds, 1000 K start, 600 K target)."""
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    from turbomace.md import MD, NVT, Bussi, Langevin

    th = Langevin(friction=0.02) if kind == "langevin" else Bussi(tau=20.0)
    a = atoms_of("mp0_ops_108")[0]
    MaxwellBoltzmannDistribution(a, temperature_K=1000, rng=np.random.default_rng(3))
    Stationary(a)
    b = a.copy()
    log = model.md_nvt(a, 40, th, temperature_K=600, timestep=2.0, skin=0.3, log_interval=10, seed=5)
    res = MD(model, ensemble=NVT(th), timestep=2.0, seed=5, noise="hash", skin=0.3).run(b, steps=40, temperature=600)
    ref = res.atoms
    assert _mic_max(a, ref) < 2e-5  # measured 1.3e-7 (Langevin), 1.5e-7 (Bussi); another seed: 1e-2 and more
    assert np.abs(a.get_velocities() - ref.get_velocities()).max() < 2e-5
    assert len(log) == 4 and abs(log[-1][2] - ref.get_kinetic_energy()) < 1e-4 * len(a)
    assert abs(np.sum(a.get_masses()[:, None] * a.get_velocities(), 0)).max() < 1e-4  # fix_com


@pytest.mark.parametrize("kind", ["langevin", "bussi"])
def test_md_nvt_on_card_samples_temperature(model, kind):
    """Both thermostats hold the target: the mean kinetic temperature over 600 steps (108 atoms, 400 K start, 300 K
    target, after 200 steps of equilibration) is within 4 % of 300 K, and the conserved-quantity-free run stays
    finite."""
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    from turbomace.md import Bussi, Langevin

    th = Langevin(friction=0.05) if kind == "langevin" else Bussi(tau=50.0)
    a = atoms_of("mp0_ops_108")[0]
    MaxwellBoltzmannDistribution(a, temperature_K=400, rng=np.random.default_rng(4))
    Stationary(a)
    model.md_nvt(a, 200, th, temperature_K=300, timestep=2.0, seed=1)
    log = model.md_nvt(a, 600, th, temperature_K=300, timestep=2.0, seed=1, step0=200, log_interval=2)
    dof = 3 * len(a) - 3
    T = np.array([2 * ek / (dof * units.kB) for _, _, ek in log])
    assert np.isfinite(T).all() and abs(T.mean() / 300.0 - 1) < 0.04, T.mean()
    with pytest.raises(TypeError, match="Langevin and Bussi"):
        from turbomace.md import Berendsen

        model.md_nvt(a, 1, Berendsen(), temperature_K=300)


def test_md_resident_fast_replay_bitwise(model):
    """md_nve/md_nvt replay an unchanged plan key without the dry host pass (#168, ``resident_fast_replay``): the
    trajectories are bitwise those of the full replay path, across skin-list rebuilds."""
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    from turbomace.md import Langevin

    a = atoms_of("mp0_ops_108")[0]
    MaxwellBoltzmannDistribution(a, temperature_K=1200, rng=np.random.default_rng(2))
    Stationary(a)
    out = []
    try:
        model.resident_async_rebuild = False  # (an asynchronous swap changes the list's reference: not bitwise)
        for fast in (True, False):
            model.resident_fast_replay = fast
            b, c = a.copy(), a.copy()
            lb = model.md_nve(b, 40, timestep=2.0, skin=0.3, log_interval=10)
            lc = model.md_nvt(c, 40, Langevin(0.02), 900, timestep=2.0, skin=0.3, log_interval=10)
            out.append((b.positions, b.get_velocities(), lb, c.positions, lc))
    finally:
        model.resident_fast_replay = model.resident_async_rebuild = True
    (p1, v1, l1, q1, m1), (p2, v2, l2, q2, m2) = out
    assert np.array_equal(p1, p2) and np.array_equal(v1, v2) and l1 == l2
    assert np.array_equal(q1, q2) and m1 == m2


def test_relax_fire_on_card_matches_driver(model):
    """GaudiModel.relax_fire (#168): FIRE with u on the card takes turbomace.relax's FIRE steps (fixed cell, the same
    forces from the card): same step count, final positions and energy as Relaxation(model, FIRE(), NoCell()),
    across skin-list rebuilds. Other optimisers raise TypeError."""
    from ase.geometry import find_mic

    from turbomace.relax import FIRE, LBFGS, NoCell, Relaxation

    a = atoms_of("mp0_ops_108")[0]
    a.rattle(0.1, seed=3)
    b = a.copy()
    r = model.relax_fire(b, fmax=0.02, steps=500, skin=0.3)
    ref = Relaxation(model, optimizer=FIRE(), cell=NoCell()).run(a.copy(), fmax=0.02, steps=500)
    assert r["converged"] and ref.converged and r["steps"] == ref.steps and r["rebuilds"] >= 1
    d, _ = find_mic(b.positions - ref.atoms.positions, b.cell, b.pbc)
    assert np.abs(d).max() < 1e-6  # 1e-14 with synchronous rebuilds; asynchronous swaps (other references) 1.5e-7
    assert abs(r["energy"] - ref.energy) < 1e-6 * len(a) and r["fmax"] < 0.02
    with pytest.raises(TypeError, match="FIRE"):
        model.relax_fire(a.copy(), optimizer=LBFGS())


def test_md_async_rebuild_follows_sync(model):
    """The asynchronous skin-list rebuild of the device-resident loops (#168: the next list prepared on a thread from
    0.6 of half the skin, swapped in at 0.8 of it) repeats bit for bit and follows the synchronous rebuild's trajectory to float32 rounding
    (200 steps, 864 atoms, 300 K; measured 2e-7 A), and most lists are swapped in from the thread."""
    from ase.geometry import find_mic
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    a = atoms_of("mp0_864")[0]
    MaxwellBoltzmannDistribution(a, temperature_K=300, rng=np.random.default_rng(1))
    Stationary(a)
    out, stats = [], []
    try:
        for asy in (True, True, False):
            model.resident_async_rebuild = asy
            b = a.copy()
            model.md_nve(b, 200, timestep=1.0)
            out.append(b)
            stats.append(dict(model.last_resident_stats))
    finally:
        model.resident_async_rebuild = True
    # the swap happens at a fixed displacement, not when the thread finishes: two runs are bitwise the same
    assert np.array_equal(out[0].positions, out[1].positions) and stats[0] == stats[1]
    d, _ = find_mic(out[0].positions - out[2].positions, a.cell, a.pbc)
    assert np.abs(d).max() < 1e-5 and np.abs(out[0].get_velocities() - out[2].get_velocities()).max() < 1e-5
    assert stats[0]["async_swaps"] >= stats[0]["rebuilds"] // 2 > 0 and stats[2]["async_swaps"] == 0


def test_md_host_geometry_path(model):
    """#168: skin lists that do not use the device geometry (above DGEO_MAX_EDGES, or ``device_geometry`` off) run
    the device-resident loops on the host-geometry path: u and v stay on the card, each force step forms the live edges
    on the host from x0 + u through the list's stored grouping. md_nve follows the device-geometry run across rebuilds;
    the asynchronous rebuild (the next grouping prepared on a thread, model state untouched) repeats bit for bit,
    follows the synchronous rebuild and swaps lists in from the thread."""
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    from turbomace.gaudi import GaudiModel

    m = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    m.device_geometry = False  # every list on the host-geometry path
    a = atoms_of("mp0_ops_108")[0]
    MaxwellBoltzmannDistribution(a, temperature_K=1500, rng=np.random.default_rng(1))
    ref = a.copy()
    model.md_nve(ref, 60, timestep=2.0, skin=0.3)  # the device geometry
    out, stats, logs = [], [], []
    try:
        for asy in (True, True, False):
            m.resident_async_rebuild = asy
            b = a.copy()
            logs.append(m.md_nve(b, 60, timestep=2.0, skin=0.3, log_interval=20))
            out.append(b)
            stats.append(dict(m.last_resident_stats))
    finally:
        m.resident_async_rebuild = True
    assert np.array_equal(out[0].positions, out[1].positions) and stats[0] == stats[1]
    assert stats[0]["rebuilds"] > 0 and stats[0]["async_swaps"] > 0 and stats[2]["async_swaps"] == 0
    for b in out:
        assert np.abs(b.positions - ref.positions).max() < 1e-4
        assert np.abs(b.get_velocities() - ref.get_velocities()).max() < 1e-4
    e_tot = [ep + ek for _, ep, ek in logs[0]]
    assert len(e_tot) == 3 and max(e_tot) - min(e_tot) < 2e-3 * len(a)


def test_md_nve_batch(model):
    """#168 step 4: md_nve over a list of structures (one block-diagonal skin list, each structure in its own cell:
    a 108-atom alloy cell, a 108-atom Cu cell and a 32-atom cluster without periodic boundaries) follows each
    structure run alone, on the device-geometry and the host-geometry paths, and logs each structure's energies."""
    from ase.build import bulk
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    from turbomace.gaudi import GaudiModel

    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    cluster = cu[:32].copy()
    cluster.pbc, cluster.cell = False, None
    structs = [atoms_of("mp0_ops_108")[0], cu, cluster]
    for k, s in enumerate(structs):
        MaxwellBoltzmannDistribution(s, temperature_K=1500, rng=np.random.default_rng(10 + k))
    host = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    host.device_geometry = False
    for m in (model, host):
        batch = [s.copy() for s in structs]
        logs = m.md_nve(batch, 30, timestep=2.0, skin=0.3, log_interval=10)
        assert m.last_resident_stats["rebuilds"] > 0 and len(logs) == len(structs)
        for s, out, log in zip(structs, batch, logs):
            alone = s.copy()
            ref = m.md_nve(alone, 30, timestep=2.0, skin=0.3, log_interval=10)
            assert np.abs(out.positions - alone.positions).max() < 1e-4
            assert np.abs(out.get_velocities() - alone.get_velocities()).max() < 1e-4
            assert [x[0] for x in log] == [x[0] for x in ref] == [10, 20, 30]
            assert np.allclose([x[1:] for x in log], [x[1:] for x in ref], rtol=0, atol=1e-4 * len(s))


@pytest.mark.parametrize("kind,count", [("langevin", 2), ("bussi", 1), ("bussi", 2)])
def test_md_nvt_batch(model, kind, count):
    """#168 step 4: md_nvt over a list of structures follows turbomace.md's MD on the same list with the same
    thermostat, seed and counter-based noise (each structure's atoms keyed by its index in the batch, the
    centre-of-mass motion removed per structure, Bussi's factor per structure), 40 steps at 2 fs across skin-list
    rebuilds."""
    from ase.build import bulk
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    from turbomace.md import MD, NVT, Bussi, Langevin

    th = Langevin(friction=0.02) if kind == "langevin" else Bussi(tau=20.0)
    structs = [atoms_of("mp0_ops_108")[0], bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))]
    structs = structs[:count]
    for k, s in enumerate(structs):
        MaxwellBoltzmannDistribution(s, temperature_K=1000, rng=np.random.default_rng(3 + k))
        Stationary(s)
    batch = [s.copy() for s in structs]
    logs = model.md_nvt(batch, 40, th, temperature_K=600, timestep=2.0, skin=0.3, log_interval=10, seed=5)
    res = MD(model, ensemble=NVT(th), timestep=2.0, seed=5, noise="hash", skin=0.3).run(
        [s.copy() for s in structs], steps=40, temperature=600)
    assert len(logs) == len(res) == count
    for out, r, log in zip(batch, res, logs):
        ref = r.atoms
        assert _mic_max(out, ref) < 2e-5
        assert np.abs(out.get_velocities() - ref.get_velocities()).max() < 2e-5
        assert len(log) == 4 and abs(log[-1][2] - ref.get_kinetic_energy()) < 1e-4 * len(out)
        assert abs(np.sum(out.get_masses()[:, None] * out.get_velocities(), 0)).max() < 1e-4  # fix_com per structure


@pytest.mark.parametrize("kind", ["nve", "langevin", "bussi"])
def test_md_driver_resident_batch(model, monkeypatch, kind):
    """#168: the ordinary MD driver using the card integrator, including logs, stress and absolute steps."""
    from ase.build import bulk

    from turbomace.md import MD, NVE, NVT, Bussi, Langevin

    structs = [atoms_of("mp0_ops_108")[0], bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))]
    ensemble = {"nve": NVE(), "langevin": NVT(Langevin(.02)), "bussi": NVT(Bussi(20.))}[kind]
    md = MD(model, ensemble=ensemble, noise="hash", seed=5, timestep=1., log_interval=5,
            trajectory_interval=3, log_stress=True, skin=.3)
    kw = dict(steps=20, first_step=14, structure_ids=[37, 5], temperature=600.)
    monkeypatch.setattr(model, "resident_md", False)
    expected = md.run(structs, **kw)
    monkeypatch.setattr(model, "last_resident_stats", {})
    model.resident_md = True
    actual = md.run(structs, **kw)
    assert "rebuilds" in model.last_resident_stats
    for r, ref in zip(actual, expected):
        assert not r.failed and r.steps == ref.steps == 34
        np.testing.assert_array_equal(r.trajectory_steps, ref.trajectory_steps)
        np.testing.assert_array_equal(r.log["step"], ref.log["step"])
        np.testing.assert_allclose(r.trajectory, ref.trajectory, atol=2.e-5, rtol=0)
        np.testing.assert_allclose(r.atoms.get_velocities(), ref.atoms.get_velocities(), atol=2.e-5, rtol=0)
        np.testing.assert_allclose(r.atoms.get_forces(), ref.atoms.get_forces(), atol=1.e-3, rtol=0)
        np.testing.assert_allclose(r.atoms.get_stress(), ref.atoms.get_stress(), atol=1.e-4, rtol=0)
        for name in ("kinetic", "energy"):
            np.testing.assert_allclose(r.log[name], ref.log[name], atol=1.e-4 * len(r.atoms), rtol=0)


def test_relax_fire_batch(model):
    """#168 step 4: relax_fire over a list of structures (one block-diagonal skin list) keeps FIRE's state per
    structure and stops each on its own (a live mask): every structure takes the steps of its run alone, to the same
    positions and energy, and one that starts converged takes none and does not move."""
    from ase.build import bulk

    a = atoms_of("mp0_ops_108")[0]
    a.rattle(0.1, seed=3)
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    cluster = cu[:32].copy()
    cluster.pbc, cluster.cell = False, None
    cluster.rattle(0.05, seed=5)
    rattled = cu.copy()
    rattled.rattle(0.05, seed=6)
    structs = [a, rattled, cluster, cu]  # cu: the perfect crystal, already converged
    batch = [s.copy() for s in structs]
    res = model.relax_fire(batch, fmax=0.05, steps=300, skin=0.3)
    assert len(res) == len(structs) and res[0]["rebuilds"] >= 1
    assert res[-1]["converged"] and res[-1]["steps"] == 0 and np.abs(batch[-1].positions - cu.positions).max() == 0
    assert len({r["steps"] for r in res}) > 2  # they stop at different steps
    for s, out, r in zip(structs, batch, res):
        alone = s.copy()
        ref = model.relax_fire(alone, fmax=0.05, steps=300, skin=0.3)
        assert r["converged"] and ref["converged"] and r["steps"] == ref["steps"]
        assert np.abs(out.positions - alone.positions).max() < 5e-5  # measured 6e-6 (the cluster, 100 steps)
        assert abs(r["energy"] - ref["energy"]) < 1e-5 * len(s) and r["fmax"] < 0.05
        assert np.abs(r["forces"] - ref["forces"]).max() < 2e-4


def test_relax_fire_host_geometry_path(model):
    """relax_fire on the host-geometry path (#168) takes the device-geometry run's FIRE steps."""
    from turbomace.gaudi import GaudiModel

    m = GaudiModel(os.path.join(FIX, "mp0_medium.tmace"))
    m.device_geometry = False
    a = atoms_of("mp0_ops_108")[0]
    a.rattle(0.08, seed=4)
    b = a.copy()
    r_dev = model.relax_fire(a, fmax=0.05, steps=80)
    r_host = m.relax_fire(b, fmax=0.05, steps=80)
    assert r_host["steps"] == r_dev["steps"] and r_host["converged"] == r_dev["converged"]
    assert np.abs(a.positions - b.positions).max() < 1e-5
    assert abs(r_host["energy"] - r_dev["energy"]) < 1e-4
