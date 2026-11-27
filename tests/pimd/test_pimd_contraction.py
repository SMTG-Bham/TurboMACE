"""Ring-polymer contraction operator (#137): ``contraction``, ``contract`` and ``expand_forces``.

Contraction is trigonometric interpolation of the bead path by its ``P2`` lowest normal modes, evaluated at the
contracted beads (Markland and Manolopoulos, J. Chem. Phys. 129, 024105 (2008)). Checked here: identity at
``P2 = P``, the centroid at ``P2 = 1``, exact reproduction of a path made of the kept modes only, the kept modes
in normal-mode space, the centroid kept at every ``P2``, and the force map as the exact gradient of the contracted
potential.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from support.devices import cuda_available
from turbomace.pimd import PILE, pimd
from turbomace.pimd.forces import Contraction

from turbomace.pimd.normal_modes import contract, contraction, expand_forces, transform

torch.set_default_dtype(torch.float64)


@pytest.mark.parametrize("P", [1, 2, 3, 4, 5, 8, 16, 32])
def test_contraction_to_all_beads_is_the_identity(P):
    np.testing.assert_allclose(contraction(P, P), np.eye(P), atol=1e-13)


@pytest.mark.parametrize("P", [1, 4, 7, 32])
def test_contraction_to_one_bead_is_the_centroid(P):
    rng = np.random.default_rng(P)
    q = torch.as_tensor(rng.normal(size=(P, 5, 3)))
    T = torch.as_tensor(contraction(P, 1))
    torch.testing.assert_close(contract(T, q)[0], q.mean(0), rtol=0, atol=1e-13)
    f = torch.as_tensor(rng.normal(size=(1, 5, 3)))
    F = expand_forces(T, f)
    assert F.shape == (P, 5, 3)
    torch.testing.assert_close(F, f.expand(P, 5, 3), rtol=0, atol=1e-13)  # every bead feels the centroid force


@pytest.mark.parametrize("P,P2", [(32, 1), (32, 2), (32, 4), (32, 5), (32, 8), (32, 16), (12, 6), (9, 4), (9, 3)])
def test_band_limited_path_is_reproduced_at_the_contracted_beads(P, P2):
    """A path made only of the modes contraction keeps is sampled exactly at the contracted beads' times."""
    rng = np.random.default_rng(10 * P + P2)

    def path(tau):  # [len(tau), 4, 3]
        out = np.zeros((len(tau), 4, 3)) + a0
        for f, (b, c) in enumerate(zip(bs, cs), start=1):
            out += b * np.cos(2 * np.pi * f * tau)[:, None, None]
            if 2 * f < P2:
                out += c * np.sin(2 * np.pi * f * tau)[:, None, None]
        return out

    a0 = rng.normal(size=(4, 3))
    nf = P2 // 2  # frequencies 1 .. P2/2 (the cosine only at P2/2 for even P2)
    bs = [rng.normal(size=(4, 3)) for _ in range(nf)]
    cs = [rng.normal(size=(4, 3)) for _ in range(nf)]
    q = torch.as_tensor(path(np.arange(P) / P))
    q2 = contract(torch.as_tensor(contraction(P, P2)), q)
    np.testing.assert_allclose(q2.numpy(), path(np.arange(P2) / P2), atol=1e-12)


@pytest.mark.parametrize("P,P2", [(32, 4), (32, 7), (16, 8), (9, 4)])
def test_contraction_keeps_the_lowest_modes_and_the_centroid(P, P2):
    T = contraction(P, P2)
    C = transform(P)
    TC = T @ C  # the contracted beads' dependence on each normal mode of the full ring
    f = np.minimum(np.arange(P), P - np.arange(P))
    sine = np.arange(P) * 2 > P
    kept = (2 * f < P2) | ((2 * f == P2) & ~sine)
    assert kept.sum() == P2
    np.testing.assert_allclose(TC[:, ~kept], 0.0, atol=1e-13)
    assert np.linalg.matrix_rank(TC[:, kept]) == P2
    np.testing.assert_allclose(T.sum(1), 1.0, atol=1e-13)  # rigid translations pass through: centroid kept
    np.testing.assert_allclose(T.mean(0), 1.0 / P, atol=1e-13)  # the contracted beads' mean is the full centroid


@pytest.mark.parametrize("P,P2", [(8, 8), (16, 4), (16, 3), (32, 1), (6, 4)])
def test_expanded_forces_are_the_gradient_of_the_contracted_potential(P, P2):
    """``expand_forces`` is ``-d/dq`` of ``(P/P2) sum_s' V(T q)_s'`` for a smooth anharmonic ``V``."""
    rng = np.random.default_rng(P * P2)
    T = torch.as_tensor(contraction(P, P2))
    w = torch.as_tensor(rng.normal(size=(3,)))

    def V(x):  # per contracted bead, summed over atoms
        return (torch.sin(x @ w) + 0.3 * (x * x).sum(-1) ** 2).sum(-1)

    q = torch.tensor(rng.normal(size=(P, 6, 3)), requires_grad=True)
    E = (P / P2) * V(contract(T, q)).sum()
    (grad,) = torch.autograd.grad(E, q)
    q2 = contract(T, q.detach()).requires_grad_(True)
    (g2,) = torch.autograd.grad(V(q2).sum(), q2)
    torch.testing.assert_close(expand_forces(T, -g2), -grad, rtol=1e-12, atol=1e-12)


def test_contraction_rejects_more_beads_than_the_ring():
    with pytest.raises(ValueError, match="1 <= P2 <= P"):
        contraction(4, 5)
    with pytest.raises(ValueError, match="1 <= P2 <= P"):
        contraction(4, 0)


K1, K2 = 1.0, 0.4  # model: K1; full: K1 + K2, so the contracted difference is a K2 trap


def _hydrogens(W=2, n=3):
    return [Atoms("H" * n, positions=0.2 * np.arange(3 * n).reshape(n, 3) / n) for _ in range(W)]


def test_contraction_to_all_beads_reproduces_the_full_model():
    kw = dict(beads=8, temperature=300.0, timestep=0.5, steps=200, thermostat=PILE(tau=20.0), seed=4, init="free",
              log_interval=20)
    ref = pimd(_hydrogens(), HarmonicTrap(K1 + K2), **kw)
    out = pimd(_hydrogens(), HarmonicTrap(K1), contraction=Contraction(HarmonicTrap(K1 + K2), beads=8), **kw)
    for a, b in zip(out, ref):
        np.testing.assert_allclose(a.beads, b.beads, rtol=0, atol=1e-9)
        np.testing.assert_allclose(a.log["potential"], b.log["potential"], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(a.log["kinetic_cv"], b.log["kinetic_cv"], rtol=1e-9, atol=1e-12)
    assert out[0].config["contraction"]["beads"] == 8


def test_equilibrium_report_pairs_walkers_for_uncertainty():
    from examples.pimd.dispersion_contraction import paired_comparisons

    def sample(value, **identity):
        return dict(potential_meV_per_molecule=value, kinetic_cv_meV_per_molecule=2 * value,
                    rdf={"OO": [0.0, value]}, **identity)

    runs = dict(full=dict(ms_per_step=6, samples=[sample(10), sample(30)]),
                four=dict(ms_per_step=2, samples=[sample(35, walker=1), sample(11, walker=0)]))
    result = paired_comparisons(runs)["four"]
    assert result["speedup"] == 3
    assert result["potential_meV_per_molecule"] == dict(mean=3.0, sem=pytest.approx(2.0))
    np.testing.assert_allclose(result["rdf"]["OO"]["sem"], [0., 2.])
    runs["four"]["samples"].pop()
    with pytest.raises(ValueError, match="same walkers"):
        paired_comparisons(runs)
    runs["full"]["samples"].pop(0)
    runs["full"]["samples"][0]["walker"] = 1
    assert paired_comparisons(runs)["four"]["kinetic_cv_meV_per_molecule"] == dict(mean=10.0, sem=None)


def test_fixed_path_screen_matches_analytic_centroid_contraction():
    from examples.pimd.dispersion_contraction import screen_path

    base, full = HarmonicTrap(K1), HarmonicTrap(K1 + K2)
    run, = pimd(_hydrogens(1, 2), base, beads=4, steps=3, init="free", structure_ids=[17])
    record = screen_path(run, base, full, [1, 4], molecules=2)
    d = run.beads - run.beads.mean(axis=0)
    # Both changes are -k2/2 times the discarded mean squared displacement, per molecule.
    expected = -0.5 * K2 * np.square(d).sum(axis=(1, 2)).mean() * 1000 / 2
    results = record["contracted_minus_full"]
    assert results["1"]["potential_meV_per_molecule"] == pytest.approx(expected)
    assert results["1"]["kinetic_cv_meV_per_molecule"] == pytest.approx(expected)
    assert results["1"]["force_component_rms_eV_per_A"] == pytest.approx(K2 * np.sqrt(np.square(d).mean()))
    np.testing.assert_allclose(list(results["4"].values()), 0., atol=1e-12)
    assert record["walker"] == 17 and record["rms_bead_spread_A"] > 0


@pytest.mark.parametrize("P2", [1, 2, 3])
def test_contracted_run_conserves_its_hamiltonian(P2):
    """Without a thermostat ``H_P`` (the log's ``conserved``, with the contracted potential) drifts no more than in
    the uncontracted run: the expanded forces are the gradient of the contracted energy."""
    kw = dict(beads=8, temperature=300.0, timestep=0.1, steps=2000, thermostat=None, seed=6, init="free",
              log_interval=10)
    ref = pimd(_hydrogens(1), HarmonicTrap(K1 + K2), **kw)[0].log["conserved"]
    out = pimd(_hydrogens(1), HarmonicTrap(K1), contraction=Contraction(HarmonicTrap(K1 + K2), beads=P2),
               **kw)[0].log["conserved"]
    spread_ref, spread = np.ptp(ref), np.ptp(out)
    assert spread < 3 * spread_ref + 1e-8, (spread, spread_ref)


def test_one_contracted_bead_puts_the_centroid_difference_force_on_every_bead():
    from turbomace.pimd.forces import ContractedForces
    from turbomace.pimd.state import RingPolymerState

    P = 6
    at = _hydrogens(1, 2)[0]
    st = RingPolymerState.build([at.positions], [at.numbers], [at.get_masses()], np.array([at.cell.array]), [False],
                                np.array([0]), np.array([300.0]), P, torch.device("cpu"))
    st.q.add_(torch.as_tensor(np.random.default_rng(1).normal(scale=0.05, size=(P, 2, 3))))
    cf = ContractedForces(HarmonicTrap(K1), HarmonicTrap(K1 + K2), st, 1)
    e, f, _ = cf(st, rebuild=True)
    centroid = st.q.mean(0)
    expected = -K1 * st.q - K2 * centroid[None]
    torch.testing.assert_close(f, expected, rtol=0, atol=1e-12)
    e_exp = 0.5 * K1 * (st.q ** 2).sum((1, 2)) + 0.5 * K2 * (centroid ** 2).sum()
    torch.testing.assert_close(e[:, 0], e_exp, rtol=0, atol=1e-12)


def test_contraction_arguments_are_checked():
    with pytest.raises(ValueError, match="positive integer"):
        Contraction(HarmonicTrap(K1), beads=0)
    with pytest.raises(ValueError, match="must not exceed"):
        pimd(_hydrogens(1), HarmonicTrap(K1), beads=4, steps=1, contraction=Contraction(HarmonicTrap(K1), beads=8))
    with pytest.raises(TypeError, match="Contraction"):
        pimd(_hydrogens(1), HarmonicTrap(K1), beads=4, steps=1, contraction=2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_charged_dispersion_correction_and_restart(device, variant_cases, tmp_path):
    """The contracted models read their own dispersion and embedding inputs, also on restart."""
    from ase.build import molecule
    from turbomace import Dispersion, _core, load

    if device == "cuda" and not cuda_available():
        pytest.skip("requires CUDA")
    if not getattr(_core, "has_dispersion" if device == "cuda" else "has_host_dispersion", False):
        pytest.skip("requires native dispersion")
    (program, _), = variant_cases("embedding")
    base = load(program, device=device, radial="exact", dispersion=Dispersion(model="d3", method="pbe"))
    full = load(program, device=device, radial="exact", dispersion=Dispersion(model="d4", method="pbe"))
    waters = [molecule("H2O"), molecule("H2O")]
    for i, atoms in enumerate(waters):
        atoms.info.update(total_charge=(-1.0, 1.0)[i], total_spin=2.0)
    opts = dict(beads=4, contraction=Contraction(full, beads=1), init="classical", max_atoms=4,
                steps=1, checkpoint_dir=tmp_path, log_interval=1)
    out = pimd(waters, base, **opts)
    # At step zero all beads start at their centroid, so the full correction is exact.
    np.testing.assert_allclose([r.log["potential"][0] for r in out], full.compute(waters)["energy"],
                               rtol=0, atol=1e-9)
    resumed = pimd(waters, base, **dict(opts, steps=2))
    direct = pimd(waters, base, **dict(opts, steps=2, checkpoint_dir=None))
    for r, d in zip(resumed, direct):
        np.testing.assert_array_equal(r.beads, d.beads)
    with pytest.raises(ValueError, match="contraction"):
        pimd(waters, base, **dict(opts, steps=3, contraction=Contraction(base, beads=1)))
