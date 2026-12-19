"""Field response of polar models (part A): Born effective charges and polarisability by central finite
differences in the external field, against mace-torch's autograd through ``external_field`` (double backward of the
forces for the BECs, the derivative of the dipole readout for the polarisability, as mace-torch's own
``get_polarizability``), the acoustic sum rule, the ASE calculator properties and the IR intensities of a vibration
result. Needs the polar oracle (graph_longrange and mace-torch >= 0.3.17) like the other polar tests.

On CUDA, ``compute(..., response=True)`` and the ASE ``FieldContributionCalculator`` follow the CPU engine: both
engines take the same central differences in the field, so in fp64 they agree to the rounding of the differenced
energies and forces."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.polar_cases import oracle, oracle_skip, structures, with_inputs

_SKIP = oracle_skip()
needs_oracle = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")


def _cases():
    # neutral structures (index 2 of INPUTS: charge 0, spin 3, a field): a periodic crystal and an open molecule
    s = with_inputs(structures(), index=2)
    return {"crystal": s[0], "molecule": s[1], "big_crystal": s[3]}


@pytest.fixture(scope="module")
def models():
    if _SKIP:
        pytest.skip(_SKIP)
    import torch

    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    out = {}
    for name, kw in (("dipoles", {}), ("charges_only", dict(multipoles_l=0, field_l=0, widths=(1.5,)))):
        m = make_polar_model(**kw)
        out[name] = (m, export_model(m))
    return out


def autograd_response(model, at):
    """mace-torch: BEC[i, a, b] = dF_{i,b}/dE_a (double backward of the forces) and alpha[a, b] = d dipole_a / dE_b."""
    import torch

    b = oracle(model, [at])["batch"]
    d = b.to_dict()
    ef = d["external_field"].clone().detach().reshape(1, 3).requires_grad_(True)
    d["external_field"] = ef
    out = model(d, compute_force=True, compute_stress=False, training=True)
    n = len(at)
    bec = np.zeros((n, 3, 3))
    for i in range(n):
        for k in range(3):
            g, = torch.autograd.grad(out["forces"][i, k], ef, retain_graph=True)
            bec[i, :, k] = g.reshape(3).numpy()
    alpha = np.zeros((3, 3))
    for a in range(3):
        g, = torch.autograd.grad(out["dipole"][0, a], ef, retain_graph=True)
        alpha[a, :] = g.reshape(3).numpy()
    return bec, alpha


@needs_oracle
@pytest.mark.parametrize("case", ["crystal", "molecule", "big_crystal"])
@pytest.mark.parametrize("config", ["dipoles", "charges_only"])
def test_response_against_mace_autograd(models, config, case):
    """BECs and polarisability (central differences in the field, fp64) against mace-torch's autograd through the
    field; shapes for a single structure and for a batch; the same values in a batch."""
    from turbomace import load
    from turbomace.response import compute_with_response

    model, prog = models[config]
    at = _cases()[case]
    tm = load(prog, radial="exact")
    res = tm.compute(at, response=True)  # the default step
    assert res["becs"].shape == (len(at), 3, 3) and res["polarizability"].shape == (3, 3)
    assert res["polarization"].shape == (3,)
    bec, alpha = autograd_response(model, at)
    # the central difference's error is O(step^2) and the synthetic models' responses are steep (BECs of 1e5 e): a
    # small step for the comparison, the default one (1e-3 V/A) only to the 1e-2 of a response of that size
    small = compute_with_response(tm, [at], True, step=2e-5)
    assert np.abs(small["becs"] - bec).max() <= 1e-6 * max(1.0, np.abs(bec).max())
    assert np.abs(small["polarizability"] - alpha).max() <= 1e-6 * max(1.0, np.abs(alpha).max())
    assert np.abs(res["becs"] - bec).max() <= 1e-2 * max(1.0, np.abs(bec).max())
    # a batch gives each structure what it gets alone
    other = _cases()["molecule" if case != "molecule" else "crystal"]
    both = tm.compute([at, other], response=True)
    assert both["polarizability"].shape == (2, 3, 3) and both["becs"].shape == (len(at) + len(other), 3, 3)
    assert np.abs(both["becs"][:len(at)] - res["becs"]).max() <= 1e-9 * max(1.0, np.abs(bec).max())
    assert np.abs(both["polarizability"][0] - res["polarizability"]).max() <= 1e-9 * max(1.0, np.abs(alpha).max())
    # the usual outputs are those of compute() without the response
    plain = tm.compute(at)
    assert np.array_equal(plain["forces"], res["forces"]) and np.array_equal(plain["dipole"], res["dipole"])


@needs_oracle
def test_response_step_and_sum_rule(models):
    """A smaller step changes the result by O(step^2); the BECs of a neutral periodic cell sum to zero over the atoms
    (the forces of a translation-invariant model sum to zero at every field); the polarisation is the dipole over the
    volume for a periodic cell and nan for an open structure."""
    from turbomace import load
    from turbomace.response import polarization_quantum

    _, prog = models["dipoles"]
    tm = load(prog, radial="exact")
    at = _cases()["crystal"]
    r1 = tm.compute(at, response=True)
    from turbomace.response import compute_with_response

    r2 = compute_with_response(tm, [at], True, step=5e-4)
    assert np.abs(r1["becs"] - r2["becs"]).max() <= 1e-2 * max(1.0, np.abs(r1["becs"]).max())
    assert np.abs(r1["becs"].sum(0)).max() <= 1e-8 * max(1.0, np.abs(r1["becs"]).max())  # rounding of the differences
    vol = abs(np.linalg.det(at.cell.array))
    assert np.allclose(r1["polarization"], r1["dipole"] / vol, rtol=0, atol=1e-12)
    assert np.allclose(polarization_quantum(at) * vol, at.cell.array)
    assert np.isnan(tm.compute(_cases()["molecule"], response=True)["polarization"]).all()
    with pytest.raises(ValueError, match="polar"):
        from turbomace._testing import make_model
        from turbomace.export.mace_export import export_model

        import torch

        torch.set_default_dtype(torch.float64)
        load(export_model(make_model()), radial="exact").compute(at, response=True)


@needs_oracle
def test_polarization_and_field_derivatives_use_supplied_periodic_images(models):
    from turbomace import load
    from turbomace.response import compute_with_response

    model, program = models["dipoles"]
    tm = load(program, radial="exact")
    atoms = _cases()["crystal"]
    translated = atoms.copy()
    translated.positions[0] += atoms.cell[0]
    before, after = [compute_with_response(tm, [case], True, step=2e-5) for case in (atoms, translated)]
    volume = atoms.get_volume()
    for case, result in ((atoms, before), (translated, after)):
        dipole = (result["charges"][:, None] * case.positions + result["dipoles"]).sum(axis=0)
        np.testing.assert_allclose(result["polarization"], dipole / volume, atol=1e-12)
        bec, alpha = autograd_response(model, case)
        for key, expected in (("becs", bec), ("polarizability", alpha)):
            assert np.abs(result[key] - expected).max() <= 1e-6 * max(1.0, np.abs(expected).max())
    assert not np.allclose(after["polarization"] - before["polarization"], atoms.cell[0] / volume)
    assert not np.allclose(after["polarizability"], before["polarizability"])


@needs_oracle
def test_ase_calculator_response_properties(models):
    """results["becs"] and results["polarizability"] through the ASE calculator, equal to compute(response=True);
    asked for only when requested."""
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    _, prog = models["dipoles"]
    tm = load(prog, radial="exact")
    at = _cases()["crystal"].copy()
    at.info.update(_cases()["crystal"].info)
    calc = TurboMACECalculator(tm)
    assert "becs" in calc.implemented_properties and "polarizability" in calc.implemented_properties
    at.calc = calc
    at.get_forces()
    assert "becs" not in calc.results
    ref = tm.compute(at, response=True)
    becs = calc.get_property("becs", at)
    alpha = calc.get_property("polarizability", at)
    assert np.array_equal(becs, ref["becs"]) and np.array_equal(alpha, ref["polarizability"])


def test_ir_intensities_from_becs():
    """VibrationResult.get_ir_intensities: |dmu/dQ|^2 of the mass-weighted normal modes, against a direct
    construction; the translations of a neutral set of Born charges have no intensity."""
    from ase import Atoms
    from ase.vibrations import VibrationsData

    from turbomace.vibrations import VibrationResult

    rng = np.random.default_rng(3)
    at = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    n = len(at)
    a = rng.normal(size=(3 * n, 3 * n))
    h = a @ a.T + np.eye(3 * n)
    # a translation-invariant Hessian: project out the translations
    t = np.tile(np.eye(3), (n, 1)) / np.sqrt(n)
    p = np.eye(3 * n) - t @ t.T
    h = p @ h @ p
    data = VibrationsData.from_2d(at, h)
    res = VibrationResult(atoms=at, energy=0.0, _data=data)
    z = rng.normal(size=(n, 3, 3))
    z -= z.mean(0)  # neutral: sum_i Z_i = 0
    inten = res.get_ir_intensities(z, units="e^2/amu")
    m = at.get_masses()
    mw = h / np.sqrt(np.outer(np.repeat(m, 3), np.repeat(m, 3)))
    w, v = np.linalg.eigh(mw)
    u = (v / np.sqrt(np.repeat(m, 3))[:, None]).T.reshape(3 * n, n, 3)  # displacement per unit Q, sum m u^2 = 1
    want = (np.einsum("iab,nib->na", z, u) ** 2).sum(1)
    order = np.argsort(res.get_energies().real)
    assert np.allclose(np.sort(inten), np.sort(want), rtol=1e-8, atol=1e-10)
    assert np.allclose(res.get_ir_intensities(z), inten * 974.8742)
    with pytest.raises(ValueError):
        res.get_ir_intensities(z[:2])
    zero_modes = np.argsort(np.abs(res.get_energies()))[:3]  # the translations
    assert np.abs(inten[zero_modes]).max() <= 1e-8 * max(1.0, inten.max())


@needs_oracle
def test_ase_field_contribution_tracks_field_and_geometry(models):
    from ase.calculators.emt import EMT
    from ase.calculators.mixing import SumCalculator
    from ase.stress import full_3x3_to_voigt_6_stress
    from turbomace import load
    from turbomace.ase import FieldContributionCalculator

    _, program = models["dipoles"]
    tm = load(program, radial="exact")
    at = _cases()["crystal"]
    at.calc = contribution = FieldContributionCalculator(tm)
    zero = at.copy()
    zero.info["external_field"] = [0., 0., 0.]
    for change in ("initial", "field", "geometry", "zero"):
        if change == "field":
            at.info["external_field"][0] += 0.03
        elif change == "geometry":
            at.positions[0, 1] += 0.012
            zero.positions[:] = at.positions
        elif change == "zero":
            at.info["external_field"] = [0., 0., 0.]
        field_before = list(at.info["external_field"])
        full, ref = tm.compute(at), tm.compute(zero)
        delta = full["energy"] - ref["energy"]
        np.testing.assert_allclose(at.get_potential_energy(), delta, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(at.get_forces(), full["forces"] - ref["forces"], rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(at.get_stress(), full_3x3_to_voigt_6_stress(full["stress"] - ref["stress"]),
                                   rtol=1e-10, atol=1e-9)
        assert list(at.info["external_field"]) == field_before
        composite = SumCalculator([EMT(), contribution])
        np.testing.assert_allclose(composite.get_potential_energy(at), EMT().get_potential_energy(at) + delta)


@pytest.fixture(scope="module")
def cuda_engines(models):
    """The CPU and CUDA engines of the dipole model (exact radial, fp64)."""
    from turbomace import load

    prog = models["dipoles"][1]
    return load(prog, radial="exact"), load(prog, radial="exact", device="cuda")


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("batched", [False, True])
def test_cuda_response_follows_the_cpu_engine(cuda_engines, batched):
    from turbomace.response import compute_with_response

    cpu, gpu = cuda_engines
    cases = list(_cases().values())  # a crystal, an open molecule and a larger crystal
    groups = [cases] if batched else [[a] for a in cases]
    for group in groups:
        for step in (None, 2e-5):  # the default step and the small one of the mace-torch comparison
            if step is None:
                ref, out = cpu.compute(group, response=True), gpu.compute(group, response=True)
            else:
                ref = compute_with_response(cpu, group, len(group) == 1, step=step)
                out = compute_with_response(gpu, group, len(group) == 1, step=step)
            # a central difference divides the force rounding by 2 * step: scale the tolerance with it
            h = step or 1e-3
            for key in ("becs", "polarizability"):
                scale = max(1.0, np.abs(ref[key]).max())
                assert np.abs(out[key] - ref[key]).max() <= 1e-9 / h * scale, key
            pol = np.asarray(ref["polarization"])
            assert np.array_equal(np.isnan(pol), np.isnan(np.asarray(out["polarization"])))
            np.testing.assert_allclose(np.asarray(out["polarization"])[~np.isnan(pol)], pol[~np.isnan(pol)],
                                       rtol=1e-10, atol=1e-12)
            for key in ("energy", "forces", "dipole"):
                np.testing.assert_allclose(out[key], ref[key], rtol=1e-10, atol=1e-10)


@pytest.mark.cuda
@requires_cuda
def test_cuda_field_contribution_follows_the_cpu_engine(cuda_engines):
    from turbomace.ase import FieldContributionCalculator

    cpu, gpu = cuda_engines
    at = _cases()["crystal"]
    results = []
    for tm in (cpu, gpu):
        a = at.copy()
        a.info.update(at.info)
        a.calc = FieldContributionCalculator(tm)
        results.append((a.get_potential_energy(), a.get_forces(), a.get_stress()))
    for x, y in zip(*results):
        np.testing.assert_allclose(y, x, rtol=1e-10, atol=1e-10)
