"""Stage 0 contracts of the path-integral code: units, normal modes, noise and the bead force adapter."""

import math

import numpy as np
import pytest
import torch

from support.pimd_helpers import CudaLikeOOM, HarmonicTrap, state_from
from support.relax_helpers import LJModel, argon_cluster, thermal_argon
from support.devices import skip_unless_cuda
from turbomace import units
from turbomace.pimd.forces import BeadForces
from turbomace.pimd.normal_modes import free_ring_coefficients, free_ring_step, frequencies, transform
from turbomace.pimd.noise import INIT_MOMENTA, THERMOSTAT, mode_keys, normals

torch.set_default_dtype(torch.float64)


def test_units_agree_with_ase():
    from ase import units as au

    for ours, theirs in ((units.fs, au.fs), (units.kB, au.kB), (units.hbar, au._hbar * au.J * au.s),
                         (units.kJ_per_mol, au.kJ / au.mol), (units.GPa, au.GPa), (units.J, au.J),
                         (units.ps, 1000 * au.fs)):
        assert ours == pytest.approx(theirs, rel=1e-15, abs=0)
    assert units.eV_to_kJmol == pytest.approx(96.4853, rel=1e-6)


@pytest.mark.parametrize("P", [1, 4, 7])
def test_normal_mode_transform(P):
    """C is orthonormal, Q_0 = sqrt(P) centroid, and the springs are diagonal with omega_k = 2 omega_P sin(pi k/P)."""
    C = transform(P)
    np.testing.assert_allclose(C.T @ C, np.eye(P), atol=1e-13)
    q = np.random.default_rng(P).normal(size=P)
    Q = C.T @ q
    assert Q[0] == pytest.approx(np.sqrt(P) * q.mean(), abs=1e-13)
    springs = np.sum((q - np.roll(q, -1)) ** 2)
    np.testing.assert_allclose(springs, np.sum(frequencies(P) ** 2 * Q ** 2), rtol=1e-12, atol=1e-14)


def _free_ring_matrix(P, m, wP, dt):
    """Exact propagator of one Cartesian component of a free ring polymer, from the matrix exponential."""
    from scipy.linalg import expm

    L = 2 * np.eye(P) - np.roll(np.eye(P), 1, 0) - np.roll(np.eye(P), -1, 0)
    A = np.zeros((2 * P, 2 * P))
    A[:P, P:] = -m * wP ** 2 * L  # dp/dt = -m wP^2 L q
    A[P:, :P] = np.eye(P) / m  # dq/dt = p/m
    return expm(A * dt)


@pytest.mark.parametrize("P", [1, 4, 5])
def test_free_ring_step_is_exact(P):
    """The normal-mode step equals the matrix exponential of the free ring-polymer flow and keeps its energy."""
    rng = np.random.default_rng(1)
    m = np.array([1.008, 15.999, 2.014])
    A = len(m)
    wP = 0.7
    dt = 0.3
    C = torch.as_tensor(transform(P))
    omega = torch.as_tensor(frequencies(P))[:, None].repeat(1, A) * wP
    coeff = free_ring_coefficients(omega, torch.as_tensor(m), dt)
    q = torch.as_tensor(rng.normal(size=(P, A, 3)))
    p = torch.as_tensor(rng.normal(size=(P, A, 3)))
    q0, p0 = q.clone(), p.clone()

    def energy(q, p):
        mm = torch.as_tensor(m)[None, :, None]
        return float((p * p / (2 * mm)).sum() + (0.5 * mm * wP ** 2 * (q - q.roll(-1, 0)) ** 2).sum())

    e0 = energy(q, p)
    free_ring_step(C, q, p, coeff)
    for a in range(A):
        U = _free_ring_matrix(P, m[a], wP, dt)
        for c in range(3):
            ref = U @ np.concatenate([p0[:, a, c].numpy(), q0[:, a, c].numpy()])
            np.testing.assert_allclose(p[:, a, c].numpy(), ref[:P], rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(q[:, a, c].numpy(), ref[P:], rtol=1e-11, atol=1e-12)
    assert energy(q, p) == pytest.approx(e0, rel=1e-12)
    # time reversal: flip the momenta, step, flip back
    p.neg_()
    free_ring_step(C, q, p, coeff)
    p.neg_()
    torch.testing.assert_close(q, q0, rtol=0, atol=1e-12)
    torch.testing.assert_close(p, p0, rtol=0, atol=1e-12)


def test_noise_is_keyed_not_packed():
    """Normals depend on (walker id, mode, atom, counter, seed) only: any subset or order draws the same values."""
    ids = torch.tensor([7, 7, 7, 3, 3], dtype=torch.int64)
    local = torch.tensor([0, 1, 2, 0, 1], dtype=torch.int64)
    keys = mode_keys(ids, local, 4, "cpu")
    a = normals(keys, seed=5, purpose=THERMOSTAT, counter=10)
    b = normals(keys[:, [3, 4, 0, 1, 2]], seed=5, purpose=THERMOSTAT, counter=10)
    torch.testing.assert_close(a[:, [3, 4, 0, 1, 2]], b, rtol=0, atol=0)
    torch.testing.assert_close(a[2:, 1], normals(keys[2:, 1:2], 5, THERMOSTAT, 10)[:, 0], rtol=0, atol=0)
    for other in (normals(keys, 5, THERMOSTAT, 11), normals(keys, 6, THERMOSTAT, 10),
                  normals(keys, 5, INIT_MOMENTA, 10)):
        assert not torch.equal(a, other)
    big = normals(mode_keys(torch.arange(200).repeat_interleave(50), torch.arange(50).repeat(200), 8, "cpu"),
                  0, THERMOSTAT, 3).reshape(-1)
    assert abs(float(big.mean())) < 0.01 and abs(float(big.var()) - 1) < 0.01


# ----------------------------------------------------------------------------------- force adapter
@pytest.fixture(scope="module")
def synthetic():
    pytest.importorskip("mace")
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


def _structures():
    from ase.build import molecule

    from turbomace._testing import bulk_structures

    crystal = bulk_structures(16, 1, (1, 6, 8), seed=2)[0]
    mol = molecule("CH3OH")
    mol.center(vacuum=0.0)
    mol.positions += 0.3
    small = bulk_structures(8, 1, (1, 6, 8), seed=5)[0]
    return [crystal, mol, small]


def _displace(state, scale, seed):
    g = torch.Generator().manual_seed(seed)
    state.q += scale * torch.randn(state.q.shape, generator=g)


def _independent(tm, state):
    """Energy and forces of every (bead, walker) system evaluated alone through TurboMACE.compute."""
    from ase import Atoms

    E = np.zeros((state.P, state.W))
    F = np.zeros((state.P, state.A, 3))
    for s in range(state.P):
        for w in range(state.W):
            a0, a1 = state.offsets[w], state.offsets[w + 1]
            at = Atoms(numbers=state.numbers[a0:a1], positions=state.q[s, a0:a1].numpy(),
                       cell=state.cells[w].numpy(), pbc=bool(state.pbc[w]))
            r = tm.compute([at], stress=False)
            E[s, w] = r["energy"][0]
            F[s, a0:a1] = r["forces"]
    return E, F


def test_bead_forces_match_independent_evaluation(synthetic):
    """Batched, microbatched and independent evaluation of every bead agree, across neighbour rebuilds,
    re-wrapping and a changed walker order."""
    from turbomace import load

    tm = load(synthetic)
    structures = _structures()
    state = state_from(structures, P=3)
    _displace(state, 0.05, 0)
    E0, F0 = _independent(tm, state)
    for max_atoms in (None, 40, 1):
        bf = BeadForces(tm, state, skin=0.3, max_atoms=max_atoms)
        assert bf.n_parts == (1 if max_atoms is None else (3 * 3 if max_atoms == 1 else bf.n_parts))
        E, F, _ = bf(state)
        np.testing.assert_allclose(E.numpy(), E0, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(F.numpy(), F0, rtol=1e-10, atol=1e-9)
        # move one bead past the skin: the bound says so, a rebuild follows and the result is still exact
        state.q[1, 0] += 0.4
        assert float(bf.skin_bound(state)) >= bf.skin
        E, F, _ = bf(state, rebuild=True)
        E1, F1 = _independent(tm, state)
        np.testing.assert_allclose(E.numpy(), E1, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(F.numpy(), F1, rtol=1e-10, atol=1e-9)
        state.q[1, 0] -= 0.4

    # a whole ring polymer moved by a lattice vector is re-wrapped: same physics
    shifted = state_from(structures, P=3)
    shifted.q.copy_(state.q)
    shifted.q[:, 2] += torch.as_tensor(structures[0].cell.array[0] * 2 - structures[0].cell.array[1])
    E, F, _ = BeadForces(tm, shifted, skin=0.3)(shifted)
    np.testing.assert_allclose(E.numpy(), E0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(F.numpy(), F0, rtol=1e-10, atol=1e-9)
    assert int(shifted.image[2].abs().sum()) > 0

    # another packing: walkers in reverse order give each walker the same values
    rev = state_from(structures[::-1], P=3, walker_ids=[2, 1, 0])
    for w in range(3):
        a0, a1 = state.offsets[w], state.offsets[w + 1]
        b0, b1 = rev.offsets[2 - w], rev.offsets[3 - w]
        rev.q[:, b0:b1] = state.q[:, a0:a1]
    E, F, _ = BeadForces(tm, rev, skin=0.3, max_atoms=50)(rev)
    np.testing.assert_allclose(E.numpy()[:, ::-1], E0, rtol=1e-10, atol=1e-10)
    for w in range(3):
        a0, a1 = state.offsets[w], state.offsets[w + 1]
        b0, b1 = rev.offsets[2 - w], rev.offsets[3 - w]
        np.testing.assert_allclose(F.numpy()[:, b0:b1], F0[:, a0:a1], rtol=1e-10, atol=1e-9)


def test_bead_forces_with_dispersion(synthetic):
    """A dispersion-corrected model (D4) gets each bead system's cell, periodicity and total charge: batched beads
    match each bead evaluated alone, and a short run stays finite."""
    from turbomace import Dispersion, _core, load
    from turbomace.pimd import pimd

    cut = {"cn": 6, "disp2": 8, "disp3": 6}
    d4 = Dispersion(model="d4", method="pbe", atm=False, cutoff=cut, skin=0.0)
    if not getattr(_core, "has_host_dispersion", False):
        # A build without D4 must reject the request before it can silently drop the correction.
        with pytest.raises(RuntimeError, match="TURBOMACE_DISPERSION=OFF"):
            load(synthetic, dispersion=d4)
        return
    tm = load(synthetic, dispersion=d4)
    structures = _structures()
    structures[1].info["total_charge"] = 1.0
    state = state_from(structures, P=2)
    _displace(state, 0.04, 9)
    from turbomace._batching import _dispersion_charges

    charges = _dispersion_charges(tm, structures)
    E, F, _ = BeadForces(tm, state, skin=0.3, charges=charges)(state)
    from ase import Atoms

    for s_ in range(2):
        for w, at0 in enumerate(structures):
            a0, a1 = state.offsets[w], state.offsets[w + 1]
            at = Atoms(numbers=state.numbers[a0:a1], positions=state.q[s_, a0:a1].numpy(), cell=at0.cell, pbc=at0.pbc)
            at.info.update(at0.info)
            ref = tm.compute([at], stress=False)
            assert float(E[s_, w]) == pytest.approx(float(ref["energy"][0]), rel=1e-10, abs=1e-10)
            np.testing.assert_allclose(F[s_, a0:a1].numpy(), ref["forces"], rtol=1e-9, atol=1e-9)
    res = pimd(structures, tm, beads=2, steps=5, temperature=300.0, timestep=0.25, log_interval=5)
    assert all(np.isfinite(r.beads).all() and not r.failed for r in res)


def test_bead_forces_virial_matches_systems():
    """The strain derivative of each bead system is the model's own (LJ stand-in, periodic argon)."""
    from turbomace.neighbors import build_graph

    structures = thermal_argon((2, 2, 2), 40.0, seed=1)
    structures = [structures] if not isinstance(structures, list) else structures
    state = state_from(structures, P=2)
    _displace(state, 0.05, 3)
    tm = LJModel()
    E, F, Wv = BeadForces(tm, state, skin=0.5)(state, virial=True)
    for s in range(2):
        at = structures[0].copy()
        at.positions = state.q[s].numpy()
        g, _, _ = build_graph([at], tm.r_max, lambda z: np.zeros(len(z), dtype=np.int32))
        ref = tm.compute_torch(torch.as_tensor(g.positions), torch.as_tensor(g.species),
                               torch.as_tensor(g.system), torch.as_tensor(g.sender), torch.as_tensor(g.receiver),
                               torch.as_tensor(g.shifts), 1)
        assert float(E[s, 0]) == pytest.approx(float(ref["energy"][0]), rel=1e-12)
        torch.testing.assert_close(F[s], ref["forces"], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(Wv[s, 0], ref["dE_dstrain"][0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("key", ["energy", "forces", "dE_dstrain", "dipole", "charges", "dipoles"])
@pytest.mark.parametrize("fault", ["missing", "one_row", "no_batch_axis"])
def test_incomplete_bead_response_cannot_broadcast_over_a_part(key, fault):
    from ase import Atoms

    class Incomplete(HarmonicTrap):
        is_polar = key in {"charges", "dipoles"}
        is_field = key == "dipole"

        def compute_torch(self, positions, *args, **kw):
            out = super().compute_torch(positions, *args, **kw)
            if self.is_polar:
                out["charges"] = positions[:, 0]
                out["dipoles"] = positions.clone()
            if self.is_field:
                out["dipole"] = positions.new_zeros((len(out["energy"]), 3))
            if self.calls == 2:
                if fault == "missing":
                    del out[key]
                elif fault == "one_row":
                    out[key] = out[key][:1]
                else:
                    out[key] = out[key][0]
            return out

    # Two walkers, three atoms per bead. The first part is valid, the next lacks one or more rows.
    state = state_from([Atoms("H", positions=[[1., 0., 0.]]),
                        Atoms("H2", positions=[[2., 0., 0.], [3., 0., 0.]])], P=3)
    model = Incomplete(1.)
    adapter = BeadForces(model, state, max_atoms=3)
    adapter.energy.fill_(-1.)
    with pytest.raises(RuntimeError, match=key):
        adapter(state, virial=key == "dE_dstrain")
    assert model.calls == 2 and adapter.retries == 0
    # Nothing from a malformed response reaches the output buffer.
    assert adapter.energy.tolist() == [0.5, 6.5, -1., -1., -1., -1.]


def test_force_only_retry_after_oom():
    """An out-of-memory error halves the microbatch and evaluates the same coordinates again."""
    clusters = [argon_cluster() for _ in range(4)]
    for i, c in enumerate(clusters):
        c.positions += 10.0 * i
    state = state_from(clusters, P=4)
    _displace(state, 0.02, 4)
    ref = BeadForces(LJModel(), state, max_atoms=10_000)(state)
    model = CudaLikeOOM(LJModel(), oom_above=60)
    bf = BeadForces(model, state, max_atoms=10_000)
    got = bf(state)
    assert bf.retries >= 1 and bf.n_parts > 1
    assert max(p["r"][1] - p["r"][0] for p in bf.parts) <= 60 and model.batch_atoms[0] == 208
    torch.testing.assert_close(got[0], ref[0], rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(got[1], ref[1], rtol=1e-13, atol=1e-13)
    tiny = CudaLikeOOM(LJModel(), oom_above=5)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        BeadForces(tiny, state, max_atoms=10_000)(state)


def test_hip_models_require_opt_in(monkeypatch):
    """A HIP model raises instead of falling through to the CPU-tensor path, unqualified."""
    from ase.build import molecule

    monkeypatch.delenv("TM_HIP_PIMD", raising=False)
    trap = HarmonicTrap(1.0)
    trap.is_hip = True
    state = state_from([molecule("H2O")], P=2)
    with pytest.raises(NotImplementedError, match="HIP models"):
        BeadForces(trap, state)


@pytest.mark.cuda
def test_bead_forces_cuda_tiled_match_cpu(synthetic):
    """CUDA (untiled and with receiver tiles, in microbatches) agrees with the CPU engine bead by bead."""
    from turbomace import load

    skip_unless_cuda()
    structures = _structures()
    state = state_from(structures, P=4)
    _displace(state, 0.05, 6)
    E0, F0, _ = BeadForces(load(synthetic), state)(state)
    for tile in (0, 32):
        tm = load(synthetic, device="cuda")
        tm.engine.tile_rows = tile
        gstate = state_from(structures, P=4, device="cuda")
        gstate.q.copy_(state.q)
        E, F, _ = BeadForces(tm, gstate, max_atoms=50)(gstate)
        scale = max(1.0, float(np.abs(E0.numpy()).max()))
        np.testing.assert_allclose(E.cpu().numpy(), E0.numpy(), rtol=1e-9, atol=1e-9 * scale)
        np.testing.assert_allclose(F.cpu().numpy(), F0.numpy(), rtol=1e-8, atol=1e-8)


def test_top_level_namespace_is_the_user_api():
    """``turbomace.pimd`` exports the user API only; building blocks stay in their submodules."""
    import turbomace.pimd as tp

    assert set(tp.__all__) == {
        "pimd", "PIMDResult", "PIMDStats", "LOG_DTYPE", "read_log", "timestep_error", "PILE", "CentroidBias", "DistanceRestraint",
        "NativeCentroidBias", "PlumedBias", "PlumedReplicas", "ReplicaError",
        "UmbrellaWindows", "umbrella", "umbrella_pmf", "PMF", "free_energy_profile", "read_colvar",
        "mean_and_error", "pooled_mean", "statistical_inefficiency", "subsample", "isotope_free_energy", "IsotopeTI",
        "isotope_fep",
        "IsotopeFEP", "IsotopeFEPComparison", "rpmd", "RPMDCorrelation", "rpmd_rate", "RPMDRate", "PIMDFrame", "read_trajectory",
        "replica_mean", "CartesianCV", "DistanceCV", "spectrum", "kinetic_isotope_effect", "KineticIsotopeEffect",
        "CentroidBarostat", "quantum_excess_free_energy", "QuantumExcess",
        "pimd_splitting", "PIMDSplitting",
        "ReplicaExchange", "instanton_rate", "InstantonRate", "instanton_splitting", "InstantonSplitting",
        "PIGLET", "HMA", "HarmonicEstimates", "HarmonicCrystal", "CrystalFreeEnergy", "CrystalGibbsEnergy",
        "crystal_free_energy", "crystal_gibbs_free_energy", "IsotopeTransmission", "UmbrellaIsotopeEffect", "umbrella_isotope_effect"}
    assert all(hasattr(tp, name) for name in tp.__all__)
    for name in ("BeadForces", "RingPolymerState", "transform", "PIMDConfig", "mbar", "wham", "FIELDS", "mass_path",
                 "autocorrelation", "latest_checkpoint", "PROTON_TRANSFER_TEMPLATE", "thermostat_from_dict",
                 "CentroidCV", "cv_from_dict"):
        assert name not in tp.__all__


def test_cayley_free_ring_step_is_a_slower_rotation():
    """The Cayley step rotates each internal mode by ``2 atan(omega dt/2)`` instead of ``omega dt``, so it keeps the
    mode's energy, stays below a half turn however stiff the mode, and moves the centroid like the exact step."""
    P, dt = 8, 0.7
    omega = torch.as_tensor(np.outer(frequencies(P), [0.5, 30.0]))  # a soft and a very stiff ring
    mass = torch.tensor([1.008, 2.014])
    a, b, c = (x[..., 0] for x in free_ring_coefficients(omega, mass, dt, "cayley"))
    th = 2 * torch.atan(omega * dt / 2)
    w = torch.where(omega > 0, omega, torch.ones_like(omega))
    torch.testing.assert_close(a, torch.cos(th), rtol=0, atol=1e-14)
    torch.testing.assert_close(b, -mass * omega * torch.sin(th), rtol=0, atol=1e-12)
    torch.testing.assert_close(c[1:], (torch.sin(th) / (mass * w))[1:], rtol=1e-13, atol=0)
    torch.testing.assert_close(c[0], dt / mass, rtol=1e-15, atol=0)  # the centroid drifts as in the exact step
    assert (th < math.pi).all()
    Q, Pm = torch.rand(P, 2, dtype=torch.float64), torch.rand(P, 2, dtype=torch.float64)
    e0 = Pm ** 2 / (2 * mass) + mass * omega ** 2 * Q ** 2 / 2
    Pn, Qn = a * Pm + b * Q, c * Pm + a * Q
    e1 = Pn ** 2 / (2 * mass) + mass * omega ** 2 * Qn ** 2 / 2
    torch.testing.assert_close(e1[1:], e0[1:], rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="free_ring"):
        free_ring_coefficients(omega, mass, dt, "trotter")


@pytest.mark.parametrize("scheme", ["exact", "cayley"])
def test_two_half_steps_make_one_free_ring_step(scheme):
    """``half=True`` is the square root of the step, however stiff the mode. Two Cayley steps over ``dt/2`` are not
    one over ``dt``, and turn the stiffest modes by more than half a circle (#1065)."""
    P, dt = 8, 0.7
    omega = torch.as_tensor(np.outer(frequencies(P), [0.5, 30.0]))
    mass = torch.tensor([1.008, 2.014], dtype=torch.float64)

    def matrix(*args, **kw):
        a, b, c = (x[..., 0] for x in free_ring_coefficients(*args, scheme, **kw))
        return torch.stack([torch.stack([a, b], -1), torch.stack([c, a], -1)], -2)

    step, half = matrix(omega, mass, dt), matrix(omega, mass, dt, half=True)
    torch.testing.assert_close(half @ half, step, rtol=1e-12, atol=1e-12)
    assert (half[..., 0, 0] > 0).all() or scheme == "exact"  # a Cayley half step stays below a quarter turn
    if scheme == "cayley":
        other = matrix(omega, mass, 0.5 * dt)
        assert (other @ other - step).abs().max() > 0.1
        assert (torch.acos(other[..., 0, 0]) > math.pi / 2).any()



@pytest.mark.parametrize("beads", [1, 2, 5, 32])
@pytest.mark.parametrize("options", [
    dict(), dict(thermostat=None), dict(splitting="bcocb", free_ring="cayley"), dict(mode_state=True),
    dict(splitting="bcocb", mode_state=True), dict(mode_state=True, combine_thermostat=True), dict(bias=True),
    dict(splitting="bcocb", bias=True), dict(barostat=True), dict(sampling_masses={"Ar": 8.0}),
    dict(fixed=[0, 5]), dict(fixed=[0, 5], splitting="bcocb"), dict(frozen=[1, 2]),
    dict(frozen=[1, 2], splitting="bcocb"), dict(com=True), dict(com=True, splitting="bcocb"),
    dict(com=True, thermostat=None), dict(com=True, sampling_masses={"Ar": 8.0}, bias=True)],
    ids=["obabo", "nve", "bcocb", "modes", "bcocb-modes", "joined", "bias", "bcocb-bias", "npt", "masses", "fixed",
         "bcocb-fixed", "frozen", "bcocb-frozen", "com", "bcocb-com", "nve-com", "masses-com"])
def test_native_ring_step_follows_the_tensor_operations(monkeypatch, options, beads):
    """The native propagation gives the trajectory of the tensor operations (``TM_PIMD_FUSED=0``) to rounding, for
    walkers of their own size and temperature."""
    from ase.constraints import FixAtoms, FixCom

    from turbomace.pimd import PILE, CentroidBarostat, DistanceRestraint, pimd
    from turbomace.pimd._ring import NativeRing

    box = thermal_argon((2, 2, 2), 40.0, seed=1)
    walkers = [box.copy(), box.copy()] if "barostat" in options else [argon_cluster(), box.copy()]
    kw = dict(beads=beads, temperature=[40.0, 60.0], timestep=4.0, steps=40, seed=3, thermostat=PILE(tau=80.0),
              init="free", log_interval=5, trajectory_interval=10, max_atoms=64)
    kw.update({k: v for k, v in options.items() if k not in ("fixed", "frozen", "com")})
    if "fixed" in options:
        walkers[0].set_constraint(FixAtoms(options["fixed"]))
    if "com" in options:
        walkers[1].set_constraint(FixCom())
    if "frozen" in options:
        kw["freeze_centroid"] = [np.isin(np.arange(3 * len(at)).reshape(-1, 3), options["frozen"]) for at in walkers]
    if options.get("bias"):
        kw["bias"] = DistanceRestraint(0, 1, 3.7, 0.5)
    if options.get("barostat"):
        kw["barostat"] = CentroidBarostat(pressure=0.2, compressibility=0.5, tau=200.0)
    out, native, pre = {}, [], NativeRing.pre
    monkeypatch.setattr(NativeRing, "pre", lambda *a: native.append(1) or pre(*a))
    for fused in ("0", "1"):
        monkeypatch.setenv("TM_PIMD_FUSED", fused)
        out[fused] = pimd(walkers, LJModel(), **kw)
        assert len(native) == (40 if fused == "1" else 0)
    for a, b in zip(out["0"], out["1"]):
        for x, y in ((a.beads, b.beads), (a.bead_momenta, b.bead_momenta), (a.trajectory, b.trajectory)):
            np.testing.assert_allclose(y, x, rtol=0, atol=1e-9 * max(1.0, np.abs(x).max()))
        for name in a.log.dtype.names:
            x = a.log[name]
            np.testing.assert_allclose(b.log[name], x, rtol=1e-9, atol=1e-9, err_msg=name)


def test_ipi_client_arguments():
    """``turbomace.ipi.serve`` needs exactly one of a UNIX socket name and a port, and the CLI parses."""
    from ase import Atoms

    from turbomace.ipi import main, serve

    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    for kw in ({}, {"unixsocket": "x", "port": 1}):
        with pytest.raises(ValueError, match="either unixsocket or port"):
            serve(object(), atoms, **kw)
    with pytest.raises(SystemExit):
        main(["--help"])


def test_ipi_stress_is_the_name_and_virial_its_alias(monkeypatch):
    """``serve(stress=)`` is ``compute``'s name for the option; ``virial=`` stays as an alias, and the two may not
    disagree."""
    import ase.calculators.socketio as socketio
    from ase import Atoms

    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.ipi import serve

    seen = []

    class Client:
        def __init__(self, **kw):
            pass

        def irun(self, atoms, use_stress):
            seen.append(use_stress)
            return iter(())

        def close(self):
            pass

    monkeypatch.setattr(socketio, "SocketClient", Client)
    tm = load(export_model(make_model()), radial="exact")
    box = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]], cell=[5, 5, 5], pbc=True)
    for kw, expected in (({}, True), ({"stress": False}, False), ({"virial": False}, False),
                         ({"stress": True, "virial": True}, True)):
        serve(tm, box, unixsocket="x", **kw)
        assert seen[-1] is expected, kw
    serve(tm, Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]]), unixsocket="x")
    assert seen[-1] is False  # not periodic
    with pytest.raises(ValueError, match="disagree"):
        serve(tm, box, unixsocket="x", stress=True, virial=False)


def test_pimd_auto_skin_is_the_default_skin():
    """``pimd(skin="auto")`` takes the same type as every other front end and gives the bead-aware 1.0."""
    from turbomace.pimd import pimd

    auto = pimd(argon_cluster(), LJModel(), beads=2, steps=3, timestep=1.0, log_interval=1, skin="auto")
    default = pimd(argon_cluster(), LJModel(), beads=2, steps=3, timestep=1.0, log_interval=1)
    assert auto.config["skin"] == default.config["skin"] == 1.0
    np.testing.assert_array_equal(auto.beads, default.beads)
    with pytest.raises(ValueError, match="'auto' or a finite"):
        pimd(argon_cluster(), LJModel(), beads=2, steps=1, skin="wide")


def test_pimd_auto_skin_counts_the_atoms_of_a_call(monkeypatch):
    """The wide list of a CUDA run goes by the beads that one call holds."""
    from ase import Atoms

    from turbomace.pimd import driver

    asked = []
    monkeypatch.setattr(driver, "packed_skin", lambda tm, n, cells, pbc, *rest: asked.append((n, len(cells))) or 2.0)
    walkers = [Atoms(f"H{n}", positions=np.zeros((n, 3)), cell=np.eye(3)) for n in (3, 5)]
    skin = lambda limit, device="cuda": driver._packed_skin(  # noqa: E731
        None, walkers, [(True,) * 3] * 2, 4, limit, torch.device(device))
    assert skin(None) == skin(12) == 2.0 and skin(None, "cpu") == 0.0
    assert asked == [(32, 2), (12, 2)]
