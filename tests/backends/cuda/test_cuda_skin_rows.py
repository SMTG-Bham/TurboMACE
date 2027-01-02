"""Active edges first (``TM_SKIN_ROWS``): on a neighbour list with a skin the geometry kernel moves each receiver's edges
inside the cutoff to the front of its row in every call, and the other kernels read only those. Results must match the
list order to rounding while pairs cross the cutoff in both directions, depend on the list and the positions only, and
take the ordinary path wherever the packed one does not apply.

TM_DETERMINISTIC=1, which tests/conftest.py sets, keeps the list order, and the engine reads it once: the checks marked
``default_path`` run in the child processes of :func:`test_default_path`."""

import os
import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import bulk

from support.devices import requires_cuda
from support.model_cases import variant_export
from support.process_helpers import ROOT, python_env
from turbomace import load

pytestmark = [pytest.mark.cuda, requires_cuda]
DEFAULT = os.environ.get("TM_DETERMINISTIC") == "0"
default_path = pytest.mark.skipif(not DEFAULT, reason="runs in a child process (test_default_path)")
suite_path = pytest.mark.skipif(DEFAULT, reason="needs TM_DETERMINISTIC=1")
TOL = {"fp64": 1e-11, "fp32": 3e-6, "mixed": 3e-6}  # of the largest value, and at least of 1 eV or 1 eV/A


def crystal(n=(3, 3, 3), species=(1, 6, 8), a=3.9, seed=0):
    """A rattled three-element cell whose rows cross the cutoffs of the test models often."""
    atoms = bulk("C", "diamond", a=a, cubic=True) * n
    atoms.numbers[:] = np.random.default_rng(seed).choice(species, size=len(atoms))
    atoms.rattle(0.06, seed=seed + 1)
    return atoms


def frames(atoms, skin, count=6, seed=3):
    """Structures around ``atoms`` that stay on its neighbour list (each atom within half the skin)."""
    rng = np.random.default_rng(seed)
    out = [atoms.copy()]
    for _ in range(count - 1):
        step = rng.normal(size=(len(atoms), 3))
        out.append(atoms.copy())
        out[-1].positions += step * (0.45 * skin / np.linalg.norm(step, axis=1).max())
    return out


def close(got, ref, precision, label):
    """Equal to rounding. Its size follows the largest value: some test models reach forces of 2000 eV/A here."""
    np.testing.assert_allclose(got, ref, rtol=0, atol=TOL[precision] * max(1.0, np.abs(ref).max()), err_msg=label)


def packed(model):
    """Whether the last call moved its active edges to the front of their rows."""
    return model.engine.memory_report()["graph_edges_active"] > 0


def default_gpu():
    """Whether unset ``TM_SKIN_ROWS`` packs on this GPU."""
    import torch

    return torch.cuda.get_device_capability() in ((8, 0), (10, 0))


@pytest.fixture(autouse=True)
def switch(monkeypatch):
    monkeypatch.setenv("TM_SKIN_ROWS", "1")  # on every GPU and at every size


@suite_path
@pytest.mark.parametrize("part", ["test_matches_the_list_order", "not test_matches_the_list_order"])
def test_default_path(part):
    command = [sys.executable, "-m", "pytest", "-q", "-W", "ignore", "-p", "no:cacheprovider", "-k", part, __file__]
    r = subprocess.run(command, cwd=ROOT, env=python_env({"TM_DETERMINISTIC": "0"}), capture_output=True, text=True,
                       timeout=1800)
    assert r.returncode == 0 and " passed" in r.stdout, r.stdout[-8000:] + r.stderr[-2000:]


@suite_path
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_identical_run_mode_keeps_the_list_order(precision, monkeypatch):
    m = load(variant_export("residual"), device="cuda", precision=precision)
    a = crystal()
    on = m.compute(a, skin=1.0)
    assert not packed(m)
    monkeypatch.setenv("TM_SKIN_ROWS", "0")
    off = m.compute(a, skin=1.0)
    for key in on:
        np.testing.assert_array_equal(on[key], off[key], err_msg=key)


@default_path
@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
@pytest.mark.parametrize("name", ["residual", "density", "agnesi_zbl", "no_apply_cutoff", "corr2_lmax2", "three_layers"])
def test_matches_the_list_order(name, precision, monkeypatch):
    m = load(variant_export(name), device="cuda", precision=precision)
    atoms, skin = crystal(), 2.0
    assert not m.engine.packs_rows(len(atoms))  # no element yet: nothing to prepare for
    assert m.engine.packs_rows(len(atoms), m.species_of(np.unique(atoms.numbers)).tolist())  # before the first call
    steps = frames(atoms, skin)
    inside = [a.get_all_distances(mic=True) < m.r_max for a in steps]
    for before, now in zip(inside, inside[1:]):  # pairs enter and leave the cutoff between calls
        assert (now & ~before).any() and (before & ~now).any()

    def run(on, width):
        monkeypatch.setenv("TM_SKIN_ROWS", on)
        out = [m.compute(a, skin=width, node_energy=True, atom_virial=True) for a in steps]
        assert packed(m) == (on == "1")
        return out

    old, got = run("0", skin), run("1", skin)
    no_stress = m.compute(atoms, skin=skin, stress=False)  # (other kernels end these two)
    no_forces = m.compute(atoms, skin=skin, forces=False, stress=False)
    assert packed(m) and m._skin_nl.n_builds == 1  # (one list served every call)
    close(no_stress["forces"], old[0]["forces"], precision, "forces without stress")
    close(no_forces["energy"] / len(atoms), old[0]["energy"] / len(atoms), precision, "energy alone")
    for k, (g, o, r) in enumerate(zip(got, old, run("0", 0.0))):
        for ref in (o, r):
            for key in ("forces", "node_energy", "atom_virial"):
                close(g[key], ref[key], precision, f"frame {k}: {key}")
            close(g["energy"] / len(atoms), ref["energy"] / len(atoms), precision, f"frame {k}: energy")
            volume = atoms.get_volume() / len(atoms)
            close(g["stress"] * volume, ref["stress"] * volume, precision, f"frame {k}: stress")


@default_path
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("n", [(1, 1, 2), (3, 3, 3), (7, 7, 8)])  # the last with a warp per receiver, not a block
def test_same_list_and_positions_same_bits(n, precision, monkeypatch):
    """The order of a row depends on the list and the positions, not on the calls before. The fixed-point sums of
    TM_DETERMINISTIC keep the list order, so compare the geometry through the energies: they take no atomic sum."""
    prog = variant_export("residual")
    atoms, skin = crystal(n), 1.5
    seen = {}
    for order in ((0, 1, 2, 3, 1, 0), (0, 3, 3, 2, 1, 0)):
        m = load(prog, device="cuda", precision=precision)
        m.compute(atoms, skin=skin)
        steps = frames(atoms, skin, 4)
        for k in order:
            e = m.compute(steps[k], skin=skin, node_energy=True)["node_energy"]
            np.testing.assert_array_equal(e, seen.setdefault(k, e), err_msg=f"frame {k}")
        assert m._skin_nl.n_builds == 1 and packed(m)
    on = m.compute(steps[2], skin=skin)
    monkeypatch.setenv("TM_SKIN_ROWS", "0")
    off = m.compute(steps[2], skin=skin)
    close(on["forces"], off["forces"], precision, "forces")
    volume = atoms.get_volume() / len(atoms)
    close(on["stress"] * volume, off["stress"] * volume, precision, "stress")


@default_path
def test_long_rows_and_isolated_atoms():
    """Rows of several hundred candidates, a row that empties and one without a neighbour in the list."""
    m = load(variant_export("residual"), device="cuda", precision="fp64")
    atoms = crystal((4, 4, 4), a=3.4)
    atoms.pbc = False
    corner = min(atoms.positions[2:], key=sum)
    atoms.positions[0] = corner - (m.r_max + 1.0) / np.sqrt(3)  # inside the list's radius, outside the cutoff
    atoms.positions[1] = corner - 40.0
    skin = 3.0
    d = atoms.get_all_distances() + 1e3 * np.eye(len(atoms))
    assert (d < m.r_max + skin).sum(1).max() > 256
    assert m.r_max < d[0].min() < m.r_max + skin < d[1].min()
    steps = frames(atoms, 0.4, 4)
    steps[2].positions[0] = atoms.positions[0] + 1.4 / np.sqrt(3)  # gains neighbours, then loses them again
    assert [s.get_all_distances()[0, 1:].min() < m.r_max for s in steps] == [False, False, True, False]
    got = [m.compute(a, skin=skin, node_energy=True, stress=False) for a in steps]
    assert packed(m)
    for a, g in zip(steps, got):
        ref = m.compute(a, node_energy=True, stress=False)
        for key in ref:
            np.testing.assert_allclose(g[key], ref[key], atol=1e-9, rtol=0, err_msg=key)
        np.testing.assert_array_equal(g["forces"][1], np.zeros(3))


@default_path
def test_other_calls_keep_the_list_order(monkeypatch):
    prog = variant_export("residual")
    m = load(prog, device="cuda", precision="fp32")
    a = crystal()
    m.compute(a)  # no skin: nothing to move
    assert not packed(m)
    m.compute(a, skin=1.0)
    assert packed(m)
    monkeypatch.setenv("TM_SKIN_ROWS", "0")
    m.compute(a, skin=1.0)
    assert not packed(m) and not m.engine.packs_rows(len(a))
    monkeypatch.setenv("TM_SKIN_ROWS", "1")
    att = load(variant_export("att"), device="cuda", precision="fp32")  # an edge MLP evaluates every stored edge
    assert not att.engine.packs_rows(len(a), att.species_of(np.unique(a.numbers)).tolist())
    att.compute(a, skin=1.0)
    assert not packed(att)
    exact = load(prog, device="cuda", precision="fp32", radial="exact")
    assert not exact.engine.packs_rows(len(a))
    exact.compute(a, skin=1.0)
    assert not packed(exact)


@default_path
def test_default_scope(monkeypatch):
    """Unset, the switch follows the GPU, the number of atoms and the thickness of the skin."""
    monkeypatch.delenv("TM_SKIN_ROWS")
    m = load(variant_export("residual"), device="cuda", precision="fp32")
    for atoms in (crystal(), crystal((2, 2, 2)), crystal((1, 1, 1)), crystal((1, 1, 1))[:7]):
        for skin, thick in ((1.5, True), (0.1, False)):
            m.compute(atoms, skin=skin)
            assert packed(m) == (default_gpu() and thick and len(atoms) >= 8), (len(atoms), skin)


@default_path
@pytest.mark.parametrize("lists", ["device", "host"])
def test_thin_lists_are_not_counted(lists, monkeypatch, capfd):
    """compute() names the radius of its list, so the engine counts the active edges of a wide one only."""
    monkeypatch.delenv("TM_SKIN_ROWS")
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1" if lists == "device" else "0")
    m = load(variant_export("residual"), device="cuda", precision="fp32")
    for atoms in (crystal(), crystal((2, 2, 2))):
        for skin, counted in ((0.1, False), (1.5, True), (0.1, False)):
            capfd.readouterr()
            for a in frames(atoms, skin, 3):
                m.compute(a, skin=skin)
            assert capfd.readouterr().err.count("edges active") == (counted and default_gpu()), (len(atoms), skin)
            assert packed(m) == (counted and default_gpu())


@default_path
def test_lists_without_a_skin_are_not_counted(monkeypatch, capfd):
    """A call that searches anew names the cutoff as its list's radius, also where PyTorch searches."""
    monkeypatch.delenv("TM_SKIN_ROWS")
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_NL_ENGINE", "0")  # the search of more than 4,096 atoms
    m = load(variant_export("residual"), device="cuda", precision="fp32")
    for a in frames(crystal((5, 5, 5)), 0.0, 3):
        m.compute(a, skin=0.0)
    assert "edges active" not in capfd.readouterr().err
    assert not packed(m)


@default_path
def test_projected_first_layer(monkeypatch, capfd):
    """The projected table of fp64 three-element graphs from 4,096 atoms is set up from packed rows as from the list,
    whose inactive slots count as edges at the cutoff."""
    import torch

    path = os.getenv("TM_REPEATED_MPA0")
    if not path or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100 and TM_REPEATED_MPA0")
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_GRAPH", "0")
    atoms = Atoms("BaTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                  cell=np.eye(3) * 4, pbc=True) * 10
    atoms.rattle(0.022, seed=2)  # (the table covers pairs this far below the shortest: TM_DEBUG prints the pad)
    out = {}
    for on in ("0", "1"):
        monkeypatch.setenv("TM_SKIN_ROWS", on)
        m = load(path, device="cuda", precision="fp64")
        capfd.readouterr()
        out[on] = [m.compute(a, skin=1.0) for a in frames(atoms, 0.05, 3)]
        messages = capfd.readouterr().err
        assert packed(m) == (on == "1")
        assert "conv basis: projection pad" in messages and "pass 1" in messages
        assert "restoring full projection" not in messages
    for g, r in zip(out["1"], out["0"]):
        assert abs(g["energy"] - r["energy"]) < 1e-10 * len(atoms)
        np.testing.assert_allclose(g["forces"], r["forces"], atol=1e-9, rtol=0)


@default_path
def test_no_memory_for_the_packed_order(monkeypatch):
    """When its arrays do not fit, a list keeps its own order, and the next list tries again."""
    from turbomace import _core

    m = load(variant_export("residual"), device="cuda", precision="fp64")
    atoms, skin = crystal(), 2.0
    steps = frames(atoms, skin, 3)
    m.compute(crystal((2, 2, 2)), skin=skin)  # (the arrays of this list are too small for the next)
    assert packed(m)
    monkeypatch.setenv("TM_SKIN_ROWS", "0")
    ref = [m.compute(a, skin=skin) for a in steps]  # (now every other buffer is in place)
    monkeypatch.setenv("TM_SKIN_ROWS", "1")
    asked = []
    _core._set_device_allocator(lambda n: asked.append(n) or 0, lambda p: None)
    try:
        got = [m.compute(a, skin=skin) for a in steps]
    finally:
        _core._set_device_allocator(None, None)
    assert len(asked) == 1 and not packed(m) and m._skin_nl.n_builds == 2
    for g, r in zip(got, ref):
        np.testing.assert_allclose(g["forces"], r["forces"], atol=1e-10, rtol=0)
    m.compute(crystal(seed=7), skin=skin)
    assert packed(m) and m._skin_nl.n_builds == 3


@default_path
@pytest.mark.parametrize("precision,atol", [("fp64", 1e-11), ("fp32", 1e-4)])
def test_md_follows_the_list_order(precision, atol, monkeypatch):
    """The same constant-energy trajectory over several list rebuilds."""
    from turbomace.md import MD, NVE

    m = load(variant_export("residual"), device="cuda", precision=precision)
    atoms = crystal()
    v = np.random.default_rng(5).normal(size=(len(atoms), 3)) * np.sqrt(units.kB * 1000 / atoms.get_masses())[:, None]
    atoms.set_velocities(v - v.mean(0))
    out = {}
    for on in ("0", "1"):
        monkeypatch.setenv("TM_SKIN_ROWS", on)
        md = MD(m, ensemble=NVE(), timestep=0.25, log_interval=10, skin=0.5)
        out[on] = md.run(atoms, steps=200, return_stats=True)
        assert packed(m) == (on == "1")
    (r, st), (ref, _) = out["1"], out["0"]
    assert not r.failed and st.rebuilds > 2
    np.testing.assert_allclose(r.atoms.positions, ref.atoms.positions, rtol=0, atol=atol)
    np.testing.assert_allclose(r.log["energy"], ref.log["energy"], rtol=0, atol=atol * len(atoms))


def batch():
    """Structures of different sizes, one of them open, one a dimer in a wide box and one a single atom."""
    a, b, c = crystal((2, 2, 2)), crystal((3, 2, 2), seed=4), crystal((2, 2, 2), seed=9)
    c.pbc = False
    pair = Atoms("OH", positions=[[0, 0, 0], [0, 0, 1.1]], cell=np.eye(3) * 12, pbc=True)
    return [a, pair, b, Atoms("O", cell=np.eye(3) * 9, pbc=True), c]


@default_path
@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
@pytest.mark.parametrize("name", ["residual", "density", "agnesi_zbl", "corr2_lmax2", "three_layers"])
def test_batch_matches_single_structures(name, precision, monkeypatch):
    """A batch packs the rows of all its structures. Their energies, forces and virials are those of separate calls while
    pairs cross the cutoff in both directions."""
    import torch
    from turbomace._driver_graph import build_graph, graph_inputs

    m, alone = (load(variant_export(name), device="cuda", precision=precision) for _ in range(2))
    skin, atoms = 2.0, batch()
    steps = list(zip(*(frames(a, skin, 4, seed=20 + k) for k, a in enumerate(atoms))))
    dev = lambda x, dt=torch.float64: torch.as_tensor(np.asarray(x), dtype=dt, device="cuda")  # noqa: E731
    counts = [len(a) for a in atoms]
    system = dev(np.repeat(np.arange(len(atoms)), counts), torch.int64)
    species = dev(m.species_of(np.concatenate([a.numbers for a in atoms])), torch.int32)
    cell, pbc = dev([a.cell.array for a in atoms]), dev([a.pbc for a in atoms], torch.bool)
    graph = None
    for k, now in enumerate(steps):
        x = dev(np.concatenate([a.positions for a in now]))
        if graph is None:
            graph = build_graph(m, x, cell, pbc, system, len(atoms), m.r_max + skin, fixed_cell=True)
        edges, extra = graph_inputs(m, graph, species, system.int(), cell, len(atoms), positions=x)
        out = {}
        for on in ("0", "1"):
            monkeypatch.setenv("TM_SKIN_ROWS", on)
            r = m.compute_torch(x, species, system.int(), *edges, len(atoms), graph["version"], forces=True, virial=True,
                                **extra)
            out[on] = {key: r[key].cpu().numpy().copy() for key in ("energy", "forces", "dE_dstrain")}
            assert packed(m) == (on == "1")
        single = [alone.compute(a, stress=bool(a.pbc.all())) for a in now]  # (m keeps the batch's prepared graph)
        for key in ("forces", "dE_dstrain"):
            close(out["1"][key], out["0"][key], precision, f"frame {k}: {key}")
        close(out["1"]["energy"] / counts, out["0"]["energy"] / counts, precision, f"frame {k}: energy")
        close(out["1"]["energy"] / counts, [s["energy"] / n for s, n in zip(single, counts)], precision, "energy")
        close(out["1"]["forces"], np.concatenate([s["forces"] for s in single]), precision, f"frame {k}: single forces")
        for a, s, w in zip(now, single, out["1"]["dE_dstrain"]):
            if a.pbc.all():
                close(w, s["stress"] * a.get_volume(), precision, f"frame {k}: single virial")


@default_path
@pytest.mark.parametrize("precision,atol", [("fp64", 1e-10), ("fp32", 1e-4)])
def test_batched_md_follows_the_list_order(precision, atol, monkeypatch):
    """The same constant-energy trajectories of a batch over several list rebuilds."""
    from turbomace.md import MD, NVE

    m = load(variant_export("residual"), device="cuda", precision=precision)
    atoms = [a for a in batch() if len(a) > 2]
    for k, a in enumerate(atoms):
        v = np.random.default_rng(k).normal(size=(len(a), 3)) * np.sqrt(units.kB * 1000 / a.get_masses())[:, None]
        a.set_velocities(v - v.mean(0))
    out = {}
    for on in ("0", "1"):
        monkeypatch.setenv("TM_SKIN_ROWS", on)
        out[on] = MD(m, ensemble=NVE(), timestep=0.25, log_interval=10, skin=0.5).run(atoms, steps=200,
                                                                                    return_stats=True)
        assert packed(m) == (on == "1")
    (got, st), (ref, _) = out["1"], out["0"]
    assert st.rebuilds > 2 and st.batches == 1
    for r, q in zip(got, ref):
        assert not r.failed
        np.testing.assert_allclose(r.atoms.positions, q.atoms.positions, rtol=0, atol=atol)
        np.testing.assert_allclose(r.log["energy"], q.log["energy"], rtol=0, atol=atol * len(r.atoms))


@default_path
def test_path_integral_widens_the_automatic_skin():
    """A ring polymer's automatic list is as wide as an MD run's and leaves its trajectory as it was."""
    from turbomace.pimd import pimd

    m = load(variant_export("residual"), device="cuda")
    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=100, seed=1, log_interval=10, init="free",
              return_stats=True)
    (wide, few), (usual, many) = (pimd(crystal((2, 2, 2), a=4.6), m, skin=skin, **kw) for skin in ("auto", 0.3))
    assert wide.config["skin"] == 2.0 and packed(m)
    assert many.rebuilds > few.rebuilds
    np.testing.assert_allclose(wide.beads, usual.beads, rtol=0, atol=1e-9)
    np.testing.assert_allclose(wide.log["potential"], usual.log["potential"], rtol=0, atol=1e-8)


@default_path
@pytest.mark.parametrize("name,wide", [("residual", 2.0), ("three_layers", 2.0), ("att", 1.0)])
def test_md_widens_the_automatic_skin(name, wide, monkeypatch):
    """``skin="auto"`` takes the wide skin where the engine leaves the skin out, and only there."""
    from turbomace.md import MD, NVT, Langevin

    m = load(variant_export(name), device="cuda", precision="fp32")
    for on, width in (("0", 1.0), ("1", wide)):
        monkeypatch.setenv("TM_SKIN_ROWS", on)
        # (a short step: the forces of the random attention model are large)
        md = MD(m, ensemble=NVT(Langevin()), timestep=0.025, seed=1)
        for atoms in ([crystal()], [crystal(), crystal((2, 2, 2))]):
            r, st = md.run(atoms, temperature=300, steps=40, return_stats=True)
            assert not any(x.failed for x in r) and st.skin == width and packed(m) == (width == 2.0)


@default_path
def test_torchsim_widens_the_automatic_skin(monkeypatch):
    """The same for a torch-sim batch, whose results match the usual list."""
    ts = pytest.importorskip("torch_sim")
    import torch

    from turbomace.torchsim import TorchSimModel

    m = load(variant_export("residual"), device="cuda", precision="fp64")
    state = ts.io.atoms_to_state([crystal(), crystal((2, 2, 2))], device=torch.device("cuda"), dtype=torch.float64)
    out = []
    for on, width in (("0", 1.0), ("1", 2.0)):
        monkeypatch.setenv("TM_SKIN_ROWS", on)
        model = TorchSimModel(m)
        out.append(model(state))
        assert model.skin == width and packed(m) == (on == "1")
    for key in ("energy", "forces", "stress"):
        close(out[1][key].cpu().numpy(), out[0][key].cpu().numpy(), "fp64", key)


@default_path
@pytest.mark.parametrize("name,wide", [("residual", 2.0), ("att", 1.0)])
def test_relaxations_widen_the_automatic_skin(name, wide, monkeypatch):
    """Relaxations take the same width as MD. Their steps are those of a 1.0 A list."""
    from turbomace.relax import NoCell, Relaxation

    m = load(variant_export(name), device="cuda", precision="fp64")
    for atoms in ([crystal()], [crystal(), crystal((2, 2, 2))]):
        out = {}
        for skin in ("auto", 1.0):
            r, st = Relaxation(m, cell=NoCell(), skin=skin).run(atoms, fmax=1e-9, steps=12, return_stats=True)
            assert st.skin == (wide if skin == "auto" else skin)
            out[skin] = r
        for x, y in zip(out["auto"], out[1.0]):
            np.testing.assert_allclose(x.atoms.positions, y.atoms.positions, rtol=0, atol=1e-8)
    monkeypatch.setenv("TM_SKIN_ROWS", "0")
    assert Relaxation(m).run([crystal()], steps=2, return_stats=True)[1].skin == 1.0


@default_path
@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
def test_calculator_widens_the_automatic_skin(precision, monkeypatch):
    """One 2 A list of the ASE calculator matches fresh searches while pairs cross the cutoff and the cell changes."""
    from turbomace.ase import TurboMACECalculator

    m, atoms = load(variant_export("residual"), device="cuda", precision=precision), crystal()
    fresh = TurboMACECalculator(load(variant_export("residual"), device="cuda", precision=precision), skin=0)
    for on, width in (("0", 1.0), ("1", 2.0)):
        monkeypatch.setenv("TM_SKIN_ROWS", on)
        calc = TurboMACECalculator(m)
        steps = frames(atoms, 0.9 * width, 20)
        for a in steps[14:]:
            a.set_cell(a.cell.array @ (np.eye(3) + [[0, 2e-3, 0], [0, 1e-3, 0], [0, 0, -1e-3]]), scale_atoms=True)
        for i, a in enumerate(steps):
            a.calc = calc
            energy, forces, stress = a.get_potential_energy(), a.get_forces(), a.get_stress()
            fresh.calculate(a, ["energy", "forces", "stress"])
            close(energy, fresh.results["energy"], precision, f"{on} {i} energy")
            close(forces, fresh.results["forces"], precision, f"{on} {i} forces")
            close(stress, fresh.results["stress"], precision, f"{on} {i} stress")
        assert calc.neighbors.skin == width and calc.neighbors.n_builds == 1 and packed(m) == (on == "1")
