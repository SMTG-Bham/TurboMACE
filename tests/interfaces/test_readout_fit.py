"""Ridge fits of a program's final linear readouts (turbomace.readout_fit, #803)."""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.helpers import sample_structures
from support.model_cases import variant_export
from turbomace import TurboMACE
from turbomace.neighbors import build_graph
from turbomace.readout_fit import (ReadoutFeatures, RidgeAccumulator, RidgeFit, apply_fit, readout_features,
                                  readout_weights, ridge_path)


def _engine(program, structures, head=None, precision="fp64"):
    model = TurboMACE(program, radial="exact", precision=precision)
    if head is None:
        out = [model.compute(a) for a in structures]
        return np.array([r["energy"] for r in out]), np.concatenate([r["forces"] for r in out])
    g, _, _ = build_graph(structures, model.r_max, model.species_of)
    out = model.compute_graph(g, features={"head": [head] * len(structures)})
    return np.asarray(out["energy"]), np.asarray(out["forces"])


def _random_fit(f, seed=0, scale=0.05):
    rng = np.random.default_rng(seed)
    elements = sorted({int(z) for zs in f.numbers for z in zs})
    return RidgeFit(0.0, rng.normal(size=f.phi.shape[1]) * scale, elements, rng.normal(size=len(elements)) * 0.1,
                    np.zeros((0, len(elements))), 1.0)


@pytest.mark.parametrize("variant", ["residual", "nonlinear_mixed", "agnesi_zbl", "att_mixed", "density"])
def test_features_reconstruct_the_engine_exactly(variant):
    """E_base + phi d + n c and F_base + J d equal the native engine's energies and forces of the program with the
    changed readouts and offsets, on periodic, triclinic and open structures, and twice the change is twice the
    effect (the energy is affine in the readouts found from the data flow)."""
    program = variant_export(variant)
    names = readout_weights(program)
    readers = {op.output: op for op in program.ops}
    assert names and all(any(n in op.params.values() and op.op in ("linear", "elem_linear")
                             for op in program.ops) for n in names)
    for op in program.ops:  # the non-linear readout's first layer and every hidden map are excluded
        if op.op == "act":
            assert not set(readers[op.inputs[0]].params.values()) & set(names)
    structures = sample_structures()
    f = readout_features(program, structures, batch_size=2)
    e0, f0 = _engine(program, structures)
    np.testing.assert_allclose(f.energy, e0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(f.forces, f0, rtol=0, atol=1e-10)
    for k in (1, 2):
        fit = _random_fit(f)
        fit.d, fit.offsets = k * fit.d, k * fit.offsets
        e, frc = _engine(apply_fit(program, fit, f), structures)
        pe, pf = fit.predict(f)
        np.testing.assert_allclose(pe, e, rtol=0, atol=1e-10)
        np.testing.assert_allclose(pf, frc, rtol=0, atol=1e-10)
        assert np.abs(pe - f.energy).max() > 1e-3


def test_fp32_features_and_export_match_fp64():
    """In fp32 the features equal the fp64 ones to single-precision rounding, and a fit's exported program on the
    fp32 engine gives the fit's fp64 predictions to the same rounding (#804: parity in both precisions). Measured:
    1e-6 to 2e-6 relative to the largest value, against the 2e-5 tolerance."""
    program = variant_export("nonlinear_mixed")
    structures = sample_structures()
    f64 = readout_features(program, structures, batch_size=2)
    f32 = readout_features(program, structures, batch_size=2, dtype=torch.float32)
    for name in ("energy", "forces", "phi", "jac"):
        a, b = getattr(f64, name), getattr(f32, name)
        np.testing.assert_allclose(b, a, rtol=0, atol=2e-5 * max(1.0, np.abs(a).max()), err_msg=name)
    fit = _random_fit(f64)
    pe, pf = fit.predict(f64)
    e, frc = _engine(apply_fit(program, fit, f64), structures, precision="fp32")
    np.testing.assert_allclose(e, pe, rtol=0, atol=2e-5 * max(1.0, np.abs(pe).max()))
    np.testing.assert_allclose(frc, pf, rtol=0, atol=2e-5 * max(1.0, np.abs(pf).max()))
    assert np.abs(pe - f64.energy).max() > 1e-3  # the fit changes the energies far beyond the tolerance


def test_ridge_recovers_exact_targets_and_reports_null_offsets():
    """Targets made by a known change are fitted to rounding at a small penalty; a single stoichiometry leaves
    every offset direction but the composition undetermined (reported, minimum-norm, harmless to predictions);
    the penalty shrinks |d| monotonically; held-out structures follow the same weights."""
    program = variant_export("residual")
    rng = np.random.default_rng(3)
    base = Atoms("CH3OH", positions=[[0, 0, 0], [1.0, 0.2, 0], [-0.4, 0.9, 0.1], [-0.3, -0.5, 0.8],
                                     [0.2, 0.1, -1.4], [0.9, 0.3, -1.8]])
    structures = []
    for i in range(10):
        a = base.copy()
        a.positions += 0.08 * rng.normal(size=a.positions.shape)
        structures.append(a)
    train, held = structures[:7], structures[7:]
    ft, fh = readout_features(program, train), readout_features(program, held)
    true = _random_fit(ft, seed=5, scale=0.02)
    e_ref, f_ref = true.predict(ft)
    fits = ridge_path(ft, e_ref, f_ref, lambdas=[1e-14, 1e-6, 1e-3, 1.0])
    pe, pf = fits[0].predict(ft)
    assert np.abs(pe - e_ref).max() < 1e-8 and np.abs(pf - f_ref).max() < 1e-8
    he, hf = fits[0].predict(fh)
    te, tf = true.predict(fh)
    assert np.abs(hf - tf).max() < 1e-6 and np.abs((he - te) - (he - te).mean()).max() < 1e-6
    norms = [fit.norm for fit in fits]
    assert all(a >= b for a, b in zip(norms, norms[1:]))
    assert fits[0].null_directions.shape == (2, 3)  # H, C, O fixed in the ratio 4:1:1
    assert np.abs(fits[0].null_directions @ np.array([4.0, 1.0, 1.0])).max() < 1e-12
    shifted = RidgeFit(fits[0].lam, fits[0].d, fits[0].elements, fits[0].offsets + 7 * fits[0].null_directions[0],
                       fits[0].null_directions, fits[0].condition)
    np.testing.assert_allclose(shifted.predict(ft)[0], pe, atol=1e-10)
    # energies only: forces left out of the fit and of the features
    fe = readout_features(program, train, forces=False)
    assert fe.jac is None and ridge_path(fe, e_ref, lambdas=[1e-6])[0].d.shape == ft.phi.shape[1:]


def test_mixed_compositions_determine_more_offsets():
    """Two stoichiometries over three elements leave one undetermined offset direction; three span them all."""
    program = variant_export("residual")
    mols = [Atoms("CH4", positions=[[0, 0, 0], [0.6, 0.6, 0.6], [-0.6, -0.6, 0.6], [0.6, -0.6, -0.6],
                                    [-0.6, 0.6, -0.6]]),
            Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]),
            Atoms("CO", positions=[[0, 0, 0], [1.13, 0, 0]])]
    f2 = readout_features(program, mols[:2], forces=False)
    f3 = readout_features(program, mols, forces=False)
    assert ridge_path(f2, f2.energy + 1.0, lambdas=[1e-3])[0].null_directions.shape == (1, 3)
    fit = ridge_path(f3, f3.energy + np.array([5.0, 3.0, 2.0]), lambdas=[1e3])[0]
    assert fit.null_directions.shape == (0, 3)
    np.testing.assert_allclose(fit.predict(f3)[0], f3.energy + np.array([5.0, 3.0, 2.0]), atol=1e-6)


def test_multihead_writes_the_heads_row_and_refusals():
    """A fit for one head changes that head's offsets and readouts only; ineligible names, missing heads and
    mismatched targets are refused."""
    program = variant_export("bias_readout_multihead", heads="all")
    from turbomace.embedding import program_heads

    heads = program_heads(program)
    structures = sample_structures()[:2]
    f = readout_features(program, structures, head=heads[1])
    used = (np.abs(f.phi).sum(0) + np.abs(f.jac).sum(0)) > 0  # head b's readouts only
    assert 0 < used.sum() < used.size
    assert np.all(ridge_path(f, f.energy + 1.0, f.forces + 0.1, lambdas=[1e-6])[0].d[~used] == 0)
    fit = _random_fit(f)
    fit.d[~used] = 0
    out = apply_fit(program, fit, f, head=heads[1])
    e, frc = _engine(out, structures, head=heads[1])
    pe, pf = fit.predict(f)
    np.testing.assert_allclose(pe, e, atol=1e-10)
    np.testing.assert_allclose(pf, frc, atol=1e-10)
    e_other, _ = _engine(out, structures, head=heads[0])
    np.testing.assert_allclose(e_other, _engine(program, structures, head=heads[0])[0], atol=1e-10)
    with pytest.raises(ValueError, match="head"):
        apply_fit(program, fit, f)
    plain = variant_export("residual")
    hidden = next(n for op in plain.ops if op.op == "linear" for n in op.params.values()
                  if n not in readout_weights(plain))
    with pytest.raises(ValueError, match="not readout weights"):
        readout_features(plain, structures, names=[hidden])
    fp = readout_features(plain, structures, forces=False)
    with pytest.raises(ValueError, match="energies"):
        ridge_path(fp, np.zeros(5))
    with pytest.raises(ValueError, match="forces=True"):
        ridge_path(fp, fp.energy, np.zeros((sum(len(a) for a in structures), 3)))


@pytest.mark.parametrize("variant", ["residual", "nonlinear_mixed"])
def test_stress_features_reconstruct_the_engine_and_fit(variant):
    """With stress=True the stresses and their readout derivatives reproduce the engine's stress of the changed
    program; stress targets made by a known change are fitted; non-periodic structures are refused."""
    program = variant_export(variant)
    structures = sample_structures()[:2] + [sample_structures(seed=4)[0]]
    f = readout_features(program, structures, stress=True, batch_size=2)
    model = TurboMACE(program, radial="exact")
    voigt = lambda m: np.array([[x[0, 0], x[1, 1], x[2, 2], x[1, 2], x[0, 2], x[0, 1]] for x in m])  # noqa: E731
    np.testing.assert_allclose(f.stress, voigt([model.compute(a)["stress"] for a in structures]), atol=1e-10)
    fit = _random_fit(f)
    changed = TurboMACE(apply_fit(program, fit, f), radial="exact")
    np.testing.assert_allclose(fit.predict_stress(f), voigt([changed.compute(a)["stress"] for a in structures]),
                               atol=1e-10)
    assert np.abs(fit.predict_stress(f) - f.stress).max() > 1e-4
    fits = ridge_path(f, fit.predict(f)[0], fit.predict(f)[1], stresses=fit.predict_stress(f), lambdas=[1e-14])
    np.testing.assert_allclose(fits[0].predict_stress(f), fit.predict_stress(f), atol=1e-8)
    with pytest.raises(ValueError, match="periodic"):
        readout_features(program, sample_structures(), stress=True)


@pytest.mark.parametrize("variant", ["residual", "nonlinear_mixed", "agnesi_zbl"])
def test_coordinate_and_weight_sweeps_agree_with_finite_differences(variant):
    """Seeding each atom coordinate in every structure at once (#804) gives the force and stress derivatives of
    one pass per readout weight, on structures of different sizes (16, 2 and 16 atoms); both equal central finite
    differences of phi; "auto" picks the orientation with fewer passes."""
    program = variant_export(variant)
    structures = sample_structures()[:2] + [sample_structures(seed=4)[0]]
    fw = readout_features(program, structures, stress=True, orientation="weights")
    fc = readout_features(program, structures, stress=True, orientation="coordinates")
    assert fw.orientation == {"weights": 1, "coordinates": 0} and fc.orientation == {"weights": 0, "coordinates": 1}
    for name in ("energy", "forces", "phi", "jac", "stress", "sjac"):
        a, b = getattr(fw, name), getattr(fc, name)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-12 * max(1.0, np.abs(a).max()), err_msg=name)
    P = fw.phi.shape[1]
    auto = readout_features(program, structures, stress=True)
    assert auto.orientation["coordinates" if 3 * 16 + 6 < P else "weights"] == 1
    # finite differences of phi on one coordinate of the third structure
    atom, comp, h = 16 + 2 + 5, 1, 1e-5
    moved = []
    for sign in (1, -1):
        a = structures[2].copy()
        a.positions[5, comp] += sign * h
        moved.append(readout_features(program, [a], forces=False).phi[0])
    fd = (moved[0] - moved[1]) / (2 * h)
    np.testing.assert_allclose(-fc.jac[3 * atom + comp], fd, rtol=0, atol=1e-6 * max(1.0, np.abs(fd).max()))


def test_cross_structure_edges_are_refused(monkeypatch):
    """A graph whose edge joins two structures would mix their features: refused."""
    import turbomace.neighbors as nb

    program = variant_export("residual")
    real = nb.build_graph

    def joined(*args, **kw):
        g, cells, pbcs = real(*args, **kw)
        g.sender = np.asarray(g.sender).copy()
        g.sender[0] = len(g.positions) - 1  # an atom of the last structure
        return g, cells, pbcs
    monkeypatch.setattr(nb, "build_graph", joined)
    with pytest.raises(ValueError, match="joins two structures"):
        readout_features(program, sample_structures()[:2], forces=False)


@pytest.mark.parametrize("variant", ["residual", "nonlinear_mixed", "agnesi_zbl"])
def test_coordinate_sweep_agrees_with_forward_mode_ad(variant):
    """A third, independent cross-check of the force design (#804): forward-mode AD of phi along a random position
    direction v (dual numbers through the reference executor, over the reverse pass that gives phi) equals
    -sum_k J[k] v_k over each structure's coordinates, on structures of different sizes (16, 2 and 16 atoms); the
    energy's tangent equals -F . v."""
    import torch.autograd.forward_ad as fwAD

    from turbomace.readout_fit import _inputs, _ReadoutExecutor, _species_of

    program = variant_export(variant)
    structures = sample_structures()[:2] + [sample_structures(seed=4)[0]]
    f = readout_features(program, structures, orientation="coordinates")
    names = readout_weights(program)
    g, _, _ = build_graph(structures, float(program.meta["r_max"]), _species_of(program))
    S, sysn = len(structures), np.asarray(g.system)
    t = lambda a, dt=torch.float64: torch.as_tensor(np.asarray(a), dtype=dt)  # noqa: E731
    system = t(g.system, torch.long)
    copies = {n: torch.zeros((S,) + np.asarray(program.tensors[n]).shape, dtype=torch.float64, requires_grad=True)
              for n in names}
    ex = _ReadoutExecutor(program, copies, system, dtype=torch.float64, device=torch.device("cpu"),
                          inputs=_inputs(program, sysn, S, None))
    v = np.random.default_rng(1).normal(size=np.asarray(g.positions).shape)
    edge_index = torch.stack([t(g.sender, torch.long), t(g.receiver, torch.long)])
    with fwAD.dual_level():
        pos = fwAD.make_dual(t(g.positions), t(v))
        energy = ex.energy(pos, t(g.species, torch.long), edge_index, t(g.shifts), system, S)
        grads = torch.autograd.grad(energy.sum(), [copies[n] for n in names], create_graph=True)
        phi = torch.cat([gr.reshape(S, -1) for gr in grads], 1)
        tangent = fwAD.unpack_dual(phi).tangent.detach().numpy()
        e_tangent = fwAD.unpack_dual(energy).tangent.detach().numpy()
    np.testing.assert_allclose(fwAD.unpack_dual(phi).primal.detach().numpy(), f.phi, rtol=0, atol=1e-12)
    jv = -f.jac * v.reshape(-1, 1)  # rows 3 a + i
    want = np.stack([jv[np.repeat(sysn, 3) == s].sum(0) for s in range(S)])
    np.testing.assert_allclose(tangent, want, rtol=0, atol=1e-12 * max(1.0, np.abs(want).max()))
    fv = np.array([-(f.forces * v)[sysn == s].sum() for s in range(S)])
    np.testing.assert_allclose(e_tangent, fv, rtol=0, atol=1e-12 * max(1.0, np.abs(fv).max()))


def _molecules(seed=0):
    """Rattled CH4, H2O and CH3OH (three stoichiometries over three elements), in that order."""
    rng = np.random.default_rng(seed)
    bases = [Atoms("CH4", positions=[[0, 0, 0], [0.6, 0.6, 0.6], [-0.6, -0.6, 0.6], [0.6, -0.6, -0.6],
                                     [-0.6, 0.6, -0.6]]),
             Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]),
             Atoms("CH3OH", positions=[[0, 0, 0], [1.0, 0.2, 0], [-0.4, 0.9, 0.1], [-0.3, -0.5, 0.8],
                                       [0.2, 0.1, -1.4], [0.9, 0.3, -1.8]])]
    out = []
    for base in bases:
        for _ in range(4):
            a = base.copy()
            a.positions += 0.08 * rng.normal(size=a.positions.shape)
            out.append(a)
    return out


def _same_fits(streamed, direct, tol=1e-9):
    for s, d in zip(streamed, direct, strict=True):
        assert s.lam == d.lam and s.elements == d.elements
        np.testing.assert_allclose(s.d, d.d, rtol=0, atol=tol * max(1.0, np.abs(d.d).max()))
        np.testing.assert_allclose(s.offsets, d.offsets, rtol=0, atol=tol * max(1.0, np.abs(d.offsets).max()))
        sv, dv = s.info["singular_values"], d.info["singular_values"]  # the same up to rounding of the largest
        np.testing.assert_allclose(sv, dv, rtol=0, atol=1e-11 * dv[0])
        if d.condition < 1e8:
            np.testing.assert_allclose(s.condition, d.condition, rtol=1e-6)
        assert s.null_directions.shape == d.null_directions.shape
        np.testing.assert_allclose(s.null_directions.T @ s.null_directions, d.null_directions.T @ d.null_directions,
                                   atol=1e-10)


def test_streamed_blocks_give_the_ridge_path():
    """Blocks folded one at a time (sizes 1, 2 and 9; oxygen first appears in the second block; a block with energies
    only) give the fits of ridge_path on all the rows, at the weights chosen when solving, and keep only
    (k + P + 1) x (k + P + 1) and (P + 1) x (P + 1) numbers."""
    program = variant_export("residual")
    structures = _molecules()
    f = readout_features(program, structures)
    true = _random_fit(f, seed=5, scale=0.02)
    e_ref, f_ref = true.predict(f)
    rng = np.random.default_rng(1)
    e_ref = e_ref + 1e-3 * rng.normal(size=e_ref.shape)  # not exactly fittable: the penalty matters
    f_ref = f_ref + 1e-3 * rng.normal(size=f_ref.shape)
    order = [0, 4, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11]  # CH4, H2O | CH4 CH4 CH4 H2O ... | CH3OH x4
    blocks = [order[:1], order[1:3], order[3:]]
    acc = RidgeAccumulator()
    lambdas = [1e-12, 1e-6, 1e-3, 1.0]
    starts = np.concatenate([[0], np.cumsum([len(a) for a in structures])])
    for block in blocks:
        fb = readout_features(program, [structures[i] for i in block])
        rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in block])
        acc.add(fb, e_ref[block], f_ref[rows])
    assert acc.elements == [1, 6, 8] and acc.structures == 12 and acc.force_rows == f_ref.size
    P = f.phi.shape[1]
    assert acc._e.shape[0] <= 3 + P + 1 and acc._e.shape[1] == 3 + P + 1 and acc._f.shape == (P + 1, P + 1)
    # the same structures in another order: ridge_path's rows
    fo = readout_features(program, [structures[i] for i in order])
    rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in order])
    _same_fits(acc.path(lambdas), ridge_path(fo, e_ref[order], f_ref[rows], lambdas=lambdas))
    _same_fits(acc.path(lambdas, energy_weight=3.0, force_weight=0.5),
               ridge_path(fo, e_ref[order], f_ref[rows], lambdas=lambdas, energy_weight=3.0, force_weight=0.5))
    _same_fits(acc.path(lambdas, forces=False), ridge_path(fo, e_ref[order], lambdas=lambdas))
    # a block without forces adds energy rows only
    extra = _molecules(seed=2)[8:10]
    fe = readout_features(program, extra, forces=False)
    acc.add(fe, true.predict(readout_features(program, extra))[0])
    assert acc.structures == 14 and acc.force_rows == f_ref.size
    assert acc.path([1e-6])[0].d.shape == (P,)


def test_held_out_errors_are_exact_and_refusals():
    """errors() on an accumulator of held-out structures equals the RMSE of the fit's predictions on their features
    (energies with offsets, forces); mismatched readouts, unknown elements and empty accumulators are refused."""
    program = variant_export("nonlinear_mixed")
    structures = _molecules(seed=4)
    train = [structures[i] for i in (0, 1, 2, 4, 5, 6, 8, 9, 10)]
    held = [structures[i] for i in (3, 7, 11)]
    ft, fh = readout_features(program, train), readout_features(program, held)
    true = _random_fit(ft, seed=7, scale=0.02)
    rng = np.random.default_rng(9)
    acc = RidgeAccumulator()
    e_t, f_t = true.predict(ft)
    acc.add(ft, e_t + 1e-3 * rng.normal(size=e_t.shape), f_t)
    e_h, f_h = true.predict(fh)
    e_h = e_h + 0.01 * rng.normal(size=e_h.shape)
    val = RidgeAccumulator()
    starts = np.cumsum([0] + [len(a) for a in held])
    for i in range(3):
        val.add(readout_features(program, held[i:i + 1]), e_h[i:i + 1], f_h[starts[i]:starts[i + 1]])
    restored = apply_fit(program, true, acc)
    pe, pf = _engine(restored, held)
    np.testing.assert_allclose(pe, true.predict(fh)[0], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(pf, f_h, rtol=1e-10, atol=1e-11)
    with pytest.raises(ValueError, match="other features"):
        apply_fit(program, true, RidgeAccumulator())
    for fit in acc.path([1e-10, 1e-4, 1.0]):
        pe, pf = fit.predict(fh)
        got = val.errors(fit)
        np.testing.assert_allclose(got["energy"], np.sqrt(np.mean((pe - e_h) ** 2)), rtol=1e-8)
        np.testing.assert_allclose(got["forces"], np.sqrt(np.mean((pf - f_h) ** 2)), rtol=1e-8)
        assert "stress" not in got
    with pytest.raises(ValueError, match="no structures"):
        RidgeAccumulator().path()
    with pytest.raises(ValueError, match="no structures"):
        RidgeAccumulator().errors(fit)
    ch = readout_features(program, structures[:2])
    only_ch = RidgeAccumulator().add(ch, ch.energy + 0.1, ch.forces)
    with pytest.raises(ValueError, match="no offset for element 8"):
        val.errors(only_ch.path([1e-3])[0])
    other = readout_features(program, held, names=readout_weights(program)[:1])
    with pytest.raises(ValueError, match="other readout weights"):
        val.add(other, other.energy)
    with pytest.raises(ValueError, match="other readout weights"):
        RidgeAccumulator().add(other, other.energy).errors(fit)
    with pytest.raises(ValueError, match="forces=True"):
        RidgeAccumulator().add(readout_features(program, held, forces=False), e_h, f_h)


def test_streamed_stress_and_other_heads_weights():
    """Stress rows stream like the others (ridge_path's fit, and errors() equal to the predictions' RMSE); on a
    multi-head program the other head's readouts stay exactly zero through the QR folds."""
    program = variant_export("residual")
    structures = sample_structures()[:2] + [sample_structures(seed=4)[0]]
    f = readout_features(program, structures, stress=True)
    true = _random_fit(f)
    e, frc = true.predict(f)
    sig = true.predict_stress(f)
    acc = RidgeAccumulator()
    n0 = len(structures[0])
    acc.add(readout_features(program, structures[:1], stress=True), e[:1], frc[:n0], sig[:1])
    acc.add(readout_features(program, structures[1:], stress=True), e[1:], frc[n0:], sig[1:])
    assert acc.stress_rows == 18
    lambdas = [1e-10, 1e-3]
    _same_fits(acc.path(lambdas), ridge_path(f, e, frc, stresses=sig, lambdas=lambdas))
    _same_fits(acc.path(lambdas, stress=False), ridge_path(f, e, frc, lambdas=lambdas))
    fit = acc.path([1e-6])[0]
    got = acc.errors(fit)
    np.testing.assert_allclose(got["stress"], np.sqrt(np.mean((fit.predict_stress(f) - sig) ** 2)), rtol=1e-8,
                               atol=1e-14)
    multi = variant_export("bias_readout_multihead", heads="all")
    from turbomace.embedding import program_heads

    head = program_heads(multi)[1]
    fm = readout_features(multi, structures[:2], head=head)
    used = (np.abs(fm.phi).sum(0) + np.abs(fm.jac).sum(0)) > 0
    acc = RidgeAccumulator()
    n0 = len(structures[0])
    acc.add(readout_features(multi, structures[:1], head=head), fm.energy[:1] + 1.0, fm.forces[:n0] + 0.1)
    acc.add(readout_features(multi, structures[1:2], head=head), fm.energy[1:] + 1.0, fm.forces[n0:] + 0.1)
    assert 0 < used.sum() < used.size and np.all(acc.path([1e-6])[0].d[~used] == 0)


def _random_features(nweights=6):
    """Mixed compositions and sizes, with every omission leaving the two offsets determined."""
    rng = np.random.default_rng(61)
    numbers = [np.array([1] * (i % 3 + 1) + [8] * (i % 2 + 1)) for i in range(12)]
    n, m = len(numbers), sum(map(len, numbers))
    random = rng.normal
    return ReadoutFeatures(["readout"], [(nweights,)], random(size=n), random(size=(m, 3)),
                           random(size=(n, nweights)), random(size=(3 * m, nweights)), numbers,
                           stress=random(size=(n, 6)), sjac=random(size=(6 * n, nweights)))


def test_frozen_readout_offsets_use_training_rows_and_leave_forces_and_stress_unchanged(monkeypatch):
    a = _random_features()
    rng = np.random.default_rng(515)
    e, f, s = [rng.normal(size=x.shape) for x in (a.energy, a.forces, a.stress)]
    train = RidgeAccumulator().add(a, e, f, s)
    valid = RidgeAccumulator().add(a, e + .1, -f, -s)
    expected = np.linalg.lstsq(a.composition([1, 8]), e - a.energy, rcond=1e-10)[0]
    sizes = []
    svd = np.linalg.svd

    def record(matrix, **options):
        sizes.append(matrix.shape)
        return svd(matrix, **options)

    monkeypatch.setattr(np.linalg, "svd", record)
    control = train.fit_offsets()
    assert sizes == [(train.n_weights + 3, 2)]  # compressed energy rows, just the two elements
    assert control.info["rank"] == 2 and control.norm == 0.
    np.testing.assert_allclose(control.offsets, expected, rtol=0, atol=1e-14)
    errors = valid.errors(control)
    original = valid.errors()
    assert errors["energy"] == pytest.approx(np.sqrt(np.mean((control.predict(a)[0] - e - .1) ** 2)))
    assert errors["forces"] == original["forces"]
    assert errors["stress"] == original["stress"]
    with pytest.raises(ValueError, match="no structures"):
        RidgeAccumulator().fit_offsets()
    for bad in (-1., np.nan):
        with pytest.raises(ValueError, match="rcond"):
            train.fit_offsets(rcond=bad)


def test_offset_control_uses_minimum_norm_for_one_formula_then_accepts_a_new_element():
    program = variant_export("residual")
    material = _molecules()[::4]
    # One CH4, fewer training structures than elements.
    a = readout_features(program, material[:1], forces=False)
    train = RidgeAccumulator().add(a, a.energy + 1.)
    control = train.fit_offsets()
    assert control.elements == [1, 6]
    assert control.info["rank"] == 1 and control.null_directions.shape == (1, 2)
    np.testing.assert_allclose(control.offsets, np.array([4., 1.]) / 17., atol=1e-14)
    assert np.isinf(train.fit_offsets(rcond=1.).condition)
    assert train.fit_offsets(rcond=1.).info["rank"] == 0
    # New atomic numbers can arrive after an intermediate fit.
    b = readout_features(program, material, forces=False)
    comp = b.composition([1, 6, 8])
    train.add(b, b.energy + comp @ np.array([.2, .2, -.3]))
    current = train.fit_offsets()
    assert current.elements == [1, 6, 8] and control.elements == [1, 6]
    assert current.info["rank"] == 3
    adjusted = apply_fit(program, current, train)
    energy, forces = _engine(adjusted, material)
    np.testing.assert_allclose(energy, b.energy + comp @ np.array([.2, .2, -.3]), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(forces, _engine(program, material)[1])


def test_score_a_path_with_stresses_and_unchanged_model_against_raw_residuals():
    a = _random_features()
    rng = np.random.default_rng(132)
    e, f, s = [rng.normal(size=x.shape) for x in (a.energy, a.forces, a.stress)]
    held = RidgeAccumulator().add(a, e, f, s)
    fits = [_random_fit(a, seed=i) for i in range(6)]
    path = [fits[3], None, *fits]
    errors = held.path_errors(path)
    for k, fit in enumerate(path):
        pe, pf = (a.energy, a.forces) if fit is None else fit.predict(a)
        ps = a.stress if fit is None else fit.predict_stress(a)
        for key, residual in (("energy", pe - e), ("forces", pf - f), ("stress", ps - s)):
            expected = np.sqrt(np.mean(residual**2))
            assert errors[key][k] == pytest.approx(expected, abs=1.e-13)
            if fit is None:
                assert held.errors()[key] == pytest.approx(expected, abs=1.e-13)
    assert all(v.shape == (0,) for v in held.path_errors([]).values())
    with pytest.raises(ValueError, match="no structures"):
        RidgeAccumulator().path_errors(fits)


@pytest.mark.parametrize("cut", [1.e-10, .35, 1.0])
def test_composition_projection_and_offset_recovery_share_one_rank(cut, monkeypatch):
    a = _random_features()
    comp = a.composition([1, 8])
    target = np.arange(len(a.numbers)) / 20
    # The minimum-norm solution is in the span used in projecting the target.
    u, s, vt = np.linalg.svd(comp, full_matrices=False)
    keep = s > s[0] * cut
    monkeypatch.setattr(np.linalg, "lstsq", lambda *a, **k: pytest.fail("unnecessary second factorisation"))
    acc = RidgeAccumulator().add(a, a.energy + target, a.forces)
    for fit in acc.path(lambdas=[.01, .1, 1.], rcond=cut):
        y = target - a.phi @ fit.d
        expected = vt[keep].T @ ((u[:, keep].T @ y) / s[keep])
        np.testing.assert_allclose(fit.offsets, expected, atol=1e-13)
        np.testing.assert_allclose(fit.null_directions @ fit.offsets, 0, atol=1e-13)
    for bad in (-1., np.nan):
        with pytest.raises(ValueError, match="rcond"):
            acc.path(rcond=bad)


@pytest.mark.parametrize("force,stress,grouped", [(False, False, False), (False, True, True), (True, False, False),
                                                 (True, True, True)])
def test_leave_out_reproduces_explicit_refits(force, stress, grouped):
    """Every target, non-contiguous groups, both sizes of block solve and fixed full-fit row weights."""
    rng = np.random.default_rng(237)
    ft = _random_features()
    n, m, p = len(ft.energy), len(ft.forces), ft.phi.shape[1]
    e = rng.normal(size=n)
    f = rng.normal(size=(m, 3)) if force else None
    s = rng.normal(size=(n, 6)) if stress else None
    labels = np.arange(n) % 4 if grouped else np.arange(n)
    options = dict(groups=labels) if grouped else dict(leave_one_out=True)
    penalties = [0., 1e-4, 1.]
    weights = dict(energy_weight=1.2, force_weight=2.5, stress_weight=0.6)
    fits = ridge_path(ft, e, f, penalties, stresses=s, **weights, **options)
    plain = ridge_path(ft, e, f, penalties, stresses=s, **weights)
    for fit, full in zip(fits, plain):
        np.testing.assert_array_equal(fit.d, full.d)
        np.testing.assert_array_equal(fit.offsets, full.offsets)
        assert full.loo_energy is full.loo_forces is full.loo_stress is None
        assert (fit.loo_forces is not None) == force
        assert (fit.loo_stress is not None) == stress

    for label in np.unique(labels):
        keep = labels != label
        atoms = np.repeat(keep, [len(z) for z in ft.numbers])
        sub = ReadoutFeatures(ft.names, ft.shapes, ft.energy[keep], ft.forces[atoms], ft.phi[keep],
                              ft.jac.reshape(m, 3, p)[atoms].reshape(-1, p),
                              [z for z, use in zip(ft.numbers, keep) if use], stress=ft.stress[keep],
                              sjac=ft.sjac.reshape(n, 6, p)[keep].reshape(-1, p))
        refits = ridge_path(sub, e[keep], f[atoms] if force else None, penalties,
                            stresses=s[keep] if stress else None,
                            energy_weight=1.2 * np.sqrt(keep.mean()), force_weight=2.5 * np.sqrt(atoms.mean()),
                            stress_weight=0.6 * np.sqrt(keep.mean()))
        for fit, refit in zip(fits, refits):
            pe, pf = refit.predict(ft)
            np.testing.assert_allclose(fit.loo_energy[~keep], (e - pe)[~keep], atol=1e-10, rtol=0)
            if force:
                np.testing.assert_allclose(fit.loo_forces[~atoms], (f - pf)[~atoms], atol=1e-10, rtol=0)
            if stress:
                np.testing.assert_allclose(fit.loo_stress[~keep], (s - refit.predict_stress(ft))[~keep],
                                           atol=1e-10, rtol=0)


def test_leave_out_refusals_and_one_stoichiometry():
    ft = _random_features()
    with pytest.raises(ValueError, match="leave_one_out"):
        ridge_path(ft, ft.energy, leave_one_out="False")
    for labels in (1, [1], [1] * 12, [np.nan] * 12, [[0]] * 12):
        with pytest.raises(ValueError, match="groups"):
            ridge_path(ft, ft.energy, groups=labels)
    with pytest.raises(ValueError, match="positive finite weights"):
        ridge_path(ft, ft.energy, ft.forces, leave_one_out=True, force_weight=0)
    ft.numbers[0][0] = 6  # carbon appears in one structure only
    with pytest.raises(ValueError, match="loses an element offset"):
        ridge_path(ft, ft.energy, leave_one_out=True)
    ft = _random_features(24)
    ft.numbers = [np.array([1, 1, 8])] * 12
    with pytest.raises(ValueError, match="larger penalty"):
        ridge_path(ft, ft.energy, lambdas=[0.0], leave_one_out=True)
    fit = ridge_path(ft, ft.energy + 1., lambdas=[1e-3], leave_one_out=True)[0]
    assert fit.null_directions.shape == (1, 2)
    np.testing.assert_allclose(fit.loo_energy, 0, atol=1e-10)


@pytest.mark.parametrize("way,dtype,stress", [("coordinates", torch.float64, True),
                                             ("weights", torch.float64, True),
                                             ("coordinates", torch.float32, False),
                                             ("weights", torch.float32, False)])
def test_batched_seeds_match_independent_products_with_an_uneven_tail(way, dtype, stress):
    program = variant_export("nonlinear_mixed")
    pair = sample_structures()[:2]  # 16 and 2 atoms
    structures = pair + [sample_structures(seed=5)[1]]
    options = dict(orientation=way, dtype=dtype, stress=stress, batch_size=2)
    scalar = readout_features(program, structures, **options)
    packed = readout_features(program, structures, seed_block=5, **options)
    tol = 2.e-12 if dtype == torch.float64 else 3.e-5
    for field in ("energy", "forces", "phi", "jac", "stress", "sjac"):
        a, b = getattr(scalar, field), getattr(packed, field)
        if a is None:
            assert b is None
        else:
            np.testing.assert_allclose(b, a, atol=tol * max(1., np.abs(a).max()), rtol=0, err_msg=field)
    fit = _random_fit(scalar)
    for a, b in zip(fit.predict(scalar), fit.predict(packed)):
        np.testing.assert_allclose(a, b, atol=tol * max(1., np.abs(a).max()), rtol=0)


def test_sweep_options_reject_invalid_counts_and_repeated_columns():
    program = variant_export("residual")
    inputs = sample_structures()[:1]
    for name in ("seed_block", "batch_size"):
        for invalid in (0, -1, 2.1, True):
            with pytest.raises(ValueError, match=name):
                readout_features(program, inputs, **{name: invalid})
    with pytest.raises(ValueError, match="distinct"):
        readout_features(program, inputs, names=readout_weights(program)[:1] * 2)


def test_timed_orientation_keeps_only_timings_across_changing_batches():
    import json

    program = variant_export("residual")
    first = sample_structures()[:2]
    same_layout = [a.copy() for a in first]
    for a in same_layout:
        a.positions += [.2, -.17, .05]
    structures = first + same_layout + first[:1]
    expected = readout_features(program, structures, stress=True, orientation="weights", batch_size=2)
    result = readout_features(program, structures, stress=True, orientation="timed", batch_size=2, seed_block=3)
    for name in ("energy", "forces", "phi", "jac", "stress", "sjac"):
        np.testing.assert_allclose(getattr(result, name), getattr(expected, name), atol=1.e-11, rtol=1.e-11)
    assert len(result.sweep_timings) == 2 and sum(result.orientation.values()) == 3
    assert result.record_seconds == 0
    for plan in result.sweep_timings:
        assert plan["probe_seconds"] > 0
        costs = plan["costs"]
        assert plan["direction"] == min(costs, key=lambda d: costs[d]["estimate_seconds"])
        for row in costs.values():
            assert row["record_seconds"] == 0 and row["block_seconds"] > 0
            assert row["estimate_seconds"] == pytest.approx(
                row["first_seconds"] + (row["blocks"] - 1) * row["block_seconds"])
    json.dumps(result.sweep_timings, allow_nan=False)
    with pytest.raises(ValueError, match="CUDA"):
        readout_features(program, first, capture=True)
    with pytest.raises(ValueError, match="forces"):
        readout_features(program, first, device="cuda", forces=False, capture=True)
    with pytest.raises(TypeError, match="capture"):
        readout_features(program, first, capture=1)


@pytest.mark.parametrize("direction", ["coordinates", "weights"])
def test_recorded_rows_are_copied_before_the_next_replay(direction):
    """Exercise a single overwritten output buffer without needing a CUDA runtime."""
    import time

    from turbomace._readout_sweeps import Sweep

    x = torch.arange(15, dtype=torch.float64).reshape(5, 3).requires_grad_(True)
    values = torch.stack((x[:2].square().sum(), x[2:].square().sum()))
    phi = values[:, None] * torch.arange(1, 8, dtype=x.dtype)[None]
    sweep = Sweep(phi, [x], np.array([2, 3]), None, direction, 4)
    reference, _ = sweep.run()
    sweep.static = sweep.seed(0)
    sweep.value = torch.empty_like(sweep.apply(sweep.static))

    class Replay:
        def replay(self):
            sweep.value.copy_(sweep.apply(sweep.static))

    sweep.graph = Replay()
    sweep.estimate(time.perf_counter())
    # Clobber the replay buffer after sampling. Only copied rows may survive.
    sweep.value.fill_(float("nan"))
    observed, _ = sweep.run()
    sweep.value.fill_(float("nan"))
    torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    assert sweep.sampled is None
    torch.testing.assert_close(sweep.run()[0], reference, rtol=0, atol=0)


@pytest.mark.parametrize("winner", ["first", "last"])
def test_timed_reuse_only_on_the_probed_batch(monkeypatch, winner):
    """Keep the live probe if it wins. A second batch with the same layout needs its own graph."""
    import weakref

    from turbomace._readout_sweeps import Sweep

    program = variant_export("residual")
    first = sample_structures()[:2]
    changed = [a.copy() for a in first]
    for a in changed:
        # An affine rescaling preserves neighbours here but changes the derivatives.
        a.set_cell(a.cell * 1.000001, scale_atoms=True)
    options = dict(batch_size=2, seed_block=3, stress=True)
    expected = readout_features(program, first + changed, orientation="weights", **options)
    prepare, estimate, write = Sweep.__init__, Sweep.estimate, Sweep._write
    built, calls, probes = [], [], []

    def count(self, *args):
        assert all(previous() is None for previous in built)
        prepare(self, *args)
        built.append(weakref.ref(self))
        calls.append([])

    def track(self, result, start):
        calls[-1].append(start)
        write(self, result, start)

    def time_probe(self, started):
        cost = estimate(self, started)
        select = ("first" if not probes else "last") == winner
        cost["estimate_seconds"] = 1. if select else 2.
        probes.append(len(calls[-1]))
        return cost

    monkeypatch.setattr(Sweep, "__init__", count)
    monkeypatch.setattr(Sweep, "_write", track)
    monkeypatch.setattr(Sweep, "estimate", time_probe)
    got = readout_features(program, first + changed, orientation="timed", **options)
    assert len(got.sweep_timings) == 1 and len(probes) == 2
    assert got.sweep_timings[0]["reused"] is (winner == "last")
    assert all(previous() is None for previous in built)
    assert len(calls) == (3 if winner == "last" else 4)
    if winner == "last":
        measured, rest = calls[1][:probes[1]], calls[1][probes[1]:]
        assert not set(measured).intersection(rest)
        assert sorted(set(measured) | set(rest)) == calls[-1]
    for name in ("energy", "forces", "phi", "jac", "stress", "sjac"):
        np.testing.assert_allclose(getattr(got, name), getattr(expected, name), atol=1e-11, rtol=1e-11)
