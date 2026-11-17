"""D3/D4 dispersion on Metal models: MACE on the Apple GPU (float32), the correction on the host (float64).

The correction itself is checked separately from the totals: ``(Metal + dispersion) - Metal`` must equal
``(CPU + dispersion) - CPU`` to float64 rounding on the host-array paths (both add the same host D3/D4 to
deterministic MACE outputs), so a dropped or doubled correction cannot hide inside the float32 tolerance of
the totals. Totals are compared with the CPU model plus dispersion at the float32 tolerances of
``tests/backends/metal/test_metal.py``.
"""

import numpy as np
import pytest
from ase.build import bulk

from turbomace import Dispersion, _core, load

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.metal,
              pytest.mark.skipif(not getattr(_core, "has_metal", False) or not _core.metal_devices(),
                                 reason="needs a Metal device"),
              pytest.mark.skipif(not getattr(_core, "has_host_dispersion", False),
                                 reason="needs the host dispersion component (TURBOMACE_DISPERSION=ON)")]
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")

ZS = (1, 6, 8)
CUTOFFS = {"cn": 6, "disp2": 8, "disp3": 6}
# as test_metal.py (fp32 vs fp64); the virial dE_dstrain like the stress
TOL = {"energy": 2e-5, "forces": 2e-4, "stress": 2e-5, "dE_dstrain": 2e-5, "node_energy": 2e-5}


@pytest.fixture(scope="module")
def program():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model
    return export_model(make_model(zs=ZS))


def config(kind):
    return Dispersion(model=kind, method="pbe", cutoff=CUTOFFS)


def metal(program, kind=None):
    return load(program, device="metal", precision="fp32", dispersion=None if kind is None else config(kind))


def cpu(program, kind=None):
    return load(program, dispersion=None if kind is None else config(kind))


def crystal(seed, charge=None):
    """64 atoms of H/C/O on rattled diamond sites."""
    rng = np.random.default_rng(seed)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    at.set_atomic_numbers(rng.choice(ZS, size=len(at)))
    at.rattle(0.05, seed=seed)
    if charge is not None:
        at.info["charge"] = charge
    return at


def structures(kind):
    """Two crystals (with D4 one is charged) and an isolated molecule."""
    from support.helpers import sample_structures
    return [crystal(0), crystal(1, charge=1.0 if kind == "d4" else None), sample_structures()[2]]


def close(actual, expected, tol):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    err = np.abs(actual - expected).max()
    assert err < tol * max(1.0, np.abs(expected).max()), err


def diff(a, b, keys):
    return {k: np.asarray(a[k], dtype=np.float64) - np.asarray(b[k], dtype=np.float64) for k in keys}


def check_against_cpu(results, keys, exact_correction=True):
    """``results``: Metal with and without dispersion, CPU with and without; totals within float32 tolerance,
    corrections equal to float64 rounding (or float32 tolerance for resident float32 outputs)."""
    md, mb, cd, cb = results
    corr_metal, corr_cpu = diff(md, mb, keys), diff(cd, cb, keys)
    for k in keys:
        close(md[k], cd[k], TOL[k])
        if exact_correction:
            np.testing.assert_allclose(corr_metal[k], corr_cpu[k], rtol=0, atol=1e-8)
        else:
            close(corr_metal[k], corr_cpu[k], TOL[k])
    assert np.abs(corr_cpu["energy"]).min() > 1e-3  # the correction is present and not negligible


def host_graph(tm, batch):
    from turbomace.neighbors import build_graph
    return build_graph(batch, tm.r_max, tm.species_of)


def charges(kind, batch):
    return config(kind).charges_from_atoms(batch)


@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_metal_compute_matches_cpu_with_dispersion(program, kind):
    batch = structures(kind)
    keys = ("energy", "forces", "stress", "node_energy")
    res = [m.compute(batch, node_energy=True) for m in (metal(program, kind), metal(program),
                                                       cpu(program, kind), cpu(program))]
    check_against_cpu(res, keys)
    sizes = np.cumsum([0] + [len(a) for a in batch])
    sums = [res[0]["node_energy"][i:j].sum() for i, j in zip(sizes[:-1], sizes[1:])]
    np.testing.assert_allclose(sums, res[0]["energy"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_metal_compute_graph_and_cpu_tensors_with_dispersion(program, kind):
    batch = structures(kind)
    tm, base = metal(program, kind), metal(program)
    g, cells, pbcs = host_graph(tm, batch)
    q = charges(kind, batch)
    keys = ("energy", "forces", "dE_dstrain")
    graph_res = [m.compute_graph(g, cells=cells, pbc=pbcs, total_charges=q)
                 for m in (tm, base, cpu(program, kind), cpu(program))]
    check_against_cpu(graph_res, keys)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    args = (t(g.positions, torch.float64), t(g.species, torch.int32), t(g.system, torch.int32),
            t(g.sender, torch.int32), t(g.receiver, torch.int32), t(np.reshape(g.shifts, (-1, 3)), torch.float64),
            g.n_systems)
    res = tm.compute_torch(*args, cells=torch.as_tensor(np.asarray(cells)), pbc=torch.as_tensor(np.asarray(pbcs)),
                           total_charges=q)
    for k in keys:
        np.testing.assert_array_equal(res[k].numpy(), graph_res[0][k])  # the same host path
    with pytest.raises(ValueError, match="cells and pbc"):
        tm.compute_torch(*args)


@mps
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_metal_mps_tensors_with_dispersion(program, kind):
    batch = structures(kind)
    tm, base = metal(program, kind), metal(program)
    g, cells, pbcs = host_graph(tm, batch)
    q = charges(kind, batch)
    dev = torch.device("mps")
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(dtype=dt, device=dev)  # noqa: E731
    args = (t(g.positions, torch.float32), t(g.species, torch.int32), t(g.system, torch.int32),
            t(g.sender, torch.int32), t(g.receiver, torch.int32), t(np.reshape(g.shifts, (-1, 3)), torch.float32),
            g.n_systems)
    meta = dict(cells=np.asarray(cells), pbc=np.asarray(pbcs), total_charges=q)
    keys = ("energy", "forces", "dE_dstrain", "node_energy")
    on_mps = [m.compute_torch(*args, node_energy=True, **(meta if m is tm else {})) for m in (tm, base)]
    assert all(v.device.type == "mps" and v.dtype == torch.float32 for v in on_mps[0].values())
    on_mps = [{k: v.cpu().double().numpy() for k, v in r.items()} for r in on_mps]
    host = [m.compute_graph(g, node_energy=True, **(meta if m is tm else {})) for m in (tm, base)]
    check_against_cpu(on_mps + host, keys, exact_correction=False)
    # mps tensors as cells/pbc work too, and missing ones are rejected before the engine runs
    res = tm.compute_torch(*args, cells=torch.as_tensor(np.asarray(cells), dtype=torch.float32, device=dev),
                           pbc=torch.as_tensor(np.asarray(pbcs), device=dev), total_charges=q)
    close(res["energy"].cpu().double().numpy(), on_mps[0]["energy"], 1e-6)
    with pytest.raises(ValueError, match="cells and pbc"):
        tm.compute_torch(*args)
    # an engine-owned graph (the GPU search, #391) with float32 mps cells: the same dispersion-corrected results
    from turbomace import next_graph_version

    v = next_graph_version()
    cells_m = torch.as_tensor(np.asarray(cells), dtype=torch.float32, device=dev)
    tm.prepare_graph_search(args[0], args[1], args[2], np.asarray(cells), np.asarray(pbcs), g.n_systems, v)
    owned = tm.compute_torch(*args[:3], None, None, None, g.n_systems, v, node_energy=True, cells=cells_m,
                             pbc=np.asarray(pbcs), total_charges=q)
    for k in keys:
        close(owned[k].cpu().double().numpy(), on_mps[0][k], 2e-5)


@mps
def test_metal_mps_torch_op_gradient_includes_dispersion(program):
    from turbomace.torch_op import energy

    batch = structures("d3")
    tm = metal(program, "d3")
    g, cells, pbcs = host_graph(tm, batch)
    dev = torch.device("mps")
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(dtype=dt, device=dev)  # noqa: E731
    pos = t(g.positions, torch.float32).requires_grad_()
    rest = (t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
            t(g.receiver, torch.int32), t(np.reshape(g.shifts, (-1, 3)), torch.float32), g.n_systems)
    e = energy(tm, pos, *rest, cells=np.asarray(cells), pbc=np.asarray(pbcs))
    e.sum().backward()
    ref = cpu(program, "d3").compute_graph(g, cells=cells, pbc=pbcs)
    close(e.detach().cpu().double().numpy(), ref["energy"], TOL["energy"])
    close(-pos.grad.cpu().double().numpy(), ref["forces"], TOL["forces"])


@mps
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_metal_torchsim_with_dispersion(program, kind):
    ts = pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    batch = [crystal(0), crystal(1)]
    cpu_state = ts.io.atoms_to_state(batch, device=torch.device("cpu"), dtype=torch.float64)
    mps_state = ts.io.atoms_to_state(batch, device=torch.device("mps"), dtype=torch.float32)
    ours = TorchSimModel(metal(program, kind), device=torch.device("mps"), dtype=torch.float32)
    base = TorchSimModel(metal(program), device=torch.device("mps"), dtype=torch.float32)
    ref = TorchSimModel(cpu(program, kind))
    a, b, r = ours(mps_state), base(mps_state), ref(cpu_state)
    assert all(v.device.type == "mps" and v.dtype == torch.float32 for v in a.values())
    for k in ("energy", "forces", "stress"):
        close(a[k].cpu().double().numpy(), r[k].numpy(), TOL[k])
    assert (a["energy"] - b["energy"]).abs().min().item() > 1e-3


@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_metal_ase_calculator_with_dispersion(program, kind):
    from turbomace.ase import TurboMACECalculator

    atoms = structures(kind)[1]
    tm = metal(program, kind)
    ref = cpu(program, kind).compute(atoms)
    atoms.calc = TurboMACECalculator(tm)
    close(atoms.get_potential_energy(), ref["energy"], TOL["energy"])
    close(atoms.get_forces(), ref["forces"], TOL["forces"])
    close(atoms.get_stress(voigt=False), ref["stress"], TOL["stress"])
    assert abs(atoms.get_potential_energy() - metal(program).compute(atoms)["energy"]) > 1e-3


@pytest.mark.parametrize("kind,relax_cell", [("d3", False), ("d4", True)])
def test_metal_relax_uses_dispersion(program, kind, relax_cell):
    from turbomace.relax import ExpCell, NoCell, Relaxation

    tm, base = metal(program, kind), metal(program)
    batch = structures(kind)[:2]
    results = Relaxation(tm, cell=ExpCell() if relax_cell else NoCell()).run(batch, fmax=1e-3, steps=5)
    for r, at in zip(results, batch):
        assert not r.failed
        assert r.atoms.info.get("charge") == at.info.get("charge")
        ref = tm.compute(r.atoms)
        close(r.energy, ref["energy"], TOL["energy"])
        close(r.atoms.get_forces(), ref["forces"], TOL["forces"])
        if relax_cell:
            close(r.atoms.get_stress(voigt=False), ref["stress"], TOL["stress"])
        assert abs(r.energy - base.compute(r.atoms)["energy"]) > 1e-3


def test_metal_md_uses_dispersion(program):
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from turbomace.md import MD, NVE

    tm, base = metal(program, "d4"), metal(program)
    batch = structures("d4")[:2]
    for s, at in enumerate(batch):
        MaxwellBoltzmannDistribution(at, temperature_K=300, rng=np.random.default_rng(s))
        Stationary(at)
    results = MD(tm, ensemble=NVE(), timestep=0.5).run(batch, steps=5)
    for r in results:
        assert not r.failed and r.steps == 5
        close(r.energy, tm.compute(r.atoms)["energy"], TOL["energy"])
        assert abs(r.energy - base.compute(r.atoms)["energy"]) > 1e-3
