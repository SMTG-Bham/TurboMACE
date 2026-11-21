"""PolarMACE trained with pair repulsion (#384).

Mace-torch through 0.3.17 computes the ZBL term of a PolarMACE and leaves it out of the energy (ACEsuit/mace#1776).
The upstream fix adds it, scaled with the interaction energy as in ScaleShiftMACE (ACEsuit/mace#1799). TurboMACE
leaves it out by default and includes it with ``polar_pair_repulsion=True``, and warns either way.

References, so both hold whichever convention the installed mace-torch follows:

- *omitted*: mace-torch's PolarMACE with the pair term taken off the model (``pair_repulsion`` deleted, so
  mace-torch adds zeros);
- *included*: that plus mace-torch's own ZBL module on the same graph times the interaction scale, with forces and
  stress by autograd.

mace-torch itself must give one of the two. The structures are compressed so that every system has pairs inside
the ZBL cutoff: an open water molecule (the case of the issue) and a fully periodic crystal (stress).
"""

import copy

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.polar_cases import check as _check
from support.polar_cases import graph_inputs, oracle, oracle_skip
from support.devices import cuda_available

_SKIP = oracle_skip()
pytestmark = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")


def _structures():
    water = Atoms("OHH", positions=[[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [-0.15, 0.58, 0.0]], cell=np.eye(3) * 20.0,
                  pbc=False)
    crystal = bulk("C", "diamond", a=3.0, cubic=True)
    crystal.set_atomic_numbers(np.random.default_rng(7).choice((1, 6, 8), size=len(crystal)))
    crystal.rattle(0.05, seed=11)
    out = []
    for at, q, s in ((water, 0.0, 1.0), (crystal, 1.0, 2.0)):
        at.info.update(total_charge=q, total_spin=s, external_field=[0.0, 0.05, 0.0])
        out.append(at)
    return out


def _zbl(model, o):
    """mace-torch's ZBL energy of each system times the interaction scale, with forces and stress (autograd)."""
    import torch
    from mace.tools.scatter import scatter_sum

    b = o["batch"]
    n_g = int(b["batch"].max()) + 1
    pos = b["positions"].detach().clone().requires_grad_(True)
    cell = b["cell"].detach().view(-1, 3, 3)
    disp = torch.zeros(n_g, 3, 3, dtype=pos.dtype, requires_grad=True)
    sym = 0.5 * (disp + disp.transpose(1, 2))
    batch, (snd, rcv) = b["batch"], b["edge_index"]
    p = pos + torch.einsum("ni,nij->nj", pos, sym[batch])
    c = cell + torch.einsum("gij,gjk->gik", cell, sym)
    shifts = torch.einsum("ei,eij->ej", b["unit_shifts"], c[batch[snd]])
    lengths = torch.linalg.norm(p[rcv] - p[snd] + shifts, dim=-1, keepdim=True)
    node = model.pair_repulsion_fn(lengths, b["node_attrs"], b["edge_index"], model.atomic_numbers)
    scale = torch.atleast_1d(model.scale_shift.scale)[0]
    e = scale * scatter_sum(node, batch, dim=-1, dim_size=n_g)
    g_pos, g_disp = torch.autograd.grad(e.sum(), (pos, disp))
    result = {"energy": e.detach().numpy(), "forces": -g_pos.numpy()}
    # Bulk stress is defined for the periodic crystal. The oracle reports zero for an isolated molecule.
    if b["pbc"].all():
        vol = torch.abs(torch.linalg.det(cell))
        result["stress"] = (g_disp / vol[:, None, None]).numpy()
    return result


@pytest.fixture(scope="module")
def setup():
    import torch

    from turbomace._testing import make_polar_model

    torch.set_default_dtype(torch.float64)
    model = make_polar_model(pair_repulsion=True)
    bare = copy.deepcopy(model)
    del bare.pair_repulsion
    out = []
    for at in _structures():
        o = oracle(bare, [at])
        z = _zbl(model, o)
        assert np.abs(z["energy"]).min() > 1e-3, "the structures must have pairs inside the ZBL cutoff"
        inc = {k: (o[k] + z[k] if k in z else v) for k, v in o.items()}
        out.append((at, o, inc, oracle(model, [at])))
    return model, out


def _export(model, value):
    from turbomace import TurboMACEWarning
    from turbomace.export.mace_export import export_model

    with pytest.warns(TurboMACEWarning, match="INCLUDE" if value else "LEAVE OUT") as rec:
        prog = export_model(model, polar_pair_repulsion=value)
    assert sum("pair_repulsion" in str(w.message) for w in rec) == 1
    assert prog.meta["polar"]["pair_repulsion"] == ("included" if value else "omitted")
    return prog


def test_mace_torch_follows_one_convention(setup):
    """The installed oracle uses the same convention for energies, forces and stress in every system."""
    _, cases = setup
    _, omit, inc, mace = cases[0]
    includes_zbl = abs(mace["energy"][0] - inc["energy"][0]) < abs(mace["energy"][0] - omit["energy"][0])
    for at, omit, inc, mace in cases:
        ref = inc if includes_zbl else omit
        for key in ("energy", "forces", "stress"):
            np.testing.assert_allclose(mace[key], ref[key], rtol=1e-11, atol=1e-10,
                                       err_msg=f"{at.get_chemical_formula()} {key}")


@pytest.mark.parametrize("value", [None, False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_engines_against_references(setup, value, device):
    """The default and False leave the term out, True includes it: the reference executor, and the CPU or CUDA
    engine (fp64, exact radial), against the references."""

    from turbomace import load
    from turbomace.reference.executor import compute as ref_compute

    if device == "cuda" and not cuda_available():
        pytest.skip("no CUDA device")
    model, cases = setup
    prog = _export(model, value)
    tm = load(prog, radial="exact", precision="fp64", device=device)
    for at, omit, inc, _ in cases:
        ref = inc if value else omit
        b = omit["batch"]
        r = ref_compute(prog, b["positions"].detach().numpy(), b["node_attrs"].argmax(-1).numpy(),
                        b["edge_index"].numpy(), b["unit_shifts"].numpy(), b["cell"].numpy().reshape(-1, 3, 3),
                        b["batch"].numpy(), 1, pbc=np.array([at.pbc]), total_charge=[at.info["total_charge"]],
                        total_spin=[at.info["total_spin"]], external_field=[at.info["external_field"]])
        r["dE_dstrain"] = r["stress"] * abs(np.linalg.det(at.cell.array))
        _check(at, ref, r, 1e-10, 1e-9, 1e-10)
        g, kw = graph_inputs(omit, [at])
        # CUDA sums in another order than the CPU engine: relative, as test_polar's CUDA check
        tol = (1e-10, 1e-9, 1e-10) if device == "cpu" else (1e-9, 1e-9, 1e-9)
        _check(at, ref, tm.compute_graph(g, **kw), *tol, rel=device == "cuda")


def test_included_minus_omitted_is_the_scaled_zbl(setup):
    """The two exports differ by exactly the scaled ZBL term (the issue's water molecule: several eV)."""
    from turbomace import load

    model, cases = setup
    progs = [_export(model, v) for v in (False, True)]
    tms = [load(p, radial="exact", precision="fp64") for p in progs]
    for at, omit, inc, _ in cases:
        g, kw = graph_inputs(omit, [at])
        e_off, e_on = (float(t.compute_graph(g, forces=False, virial=False, **kw)["energy"][0]) for t in tms)
        dz = float(inc["energy"][0] - omit["energy"][0])
        assert abs((e_on - e_off) - dz) <= 1e-9 * max(1.0, abs(dz)), (at.get_chemical_formula(), e_on - e_off, dz)


def test_argument_contract():
    """Other model classes refuse the argument; a PolarMACE without pair repulsion ignores it and does not warn."""
    import warnings

    import torch

    from turbomace import TurboMACEWarning
    from turbomace._testing import make_model, make_polar_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    with pytest.raises(ValueError, match="PolarMACE only"):
        export_model(make_model(pair_repulsion=True), polar_pair_repulsion=False)
    with pytest.raises(TypeError, match="True, False or None"):
        export_model(make_polar_model(pair_repulsion=True), polar_pair_repulsion="omit")
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        prog = export_model(make_polar_model(num_interactions=1), polar_pair_repulsion=True)
    assert "pair_repulsion" not in prog.meta["polar"]
    assert not any(op.op == "zbl" for op in prog.ops)


def test_cli_option(tmp_path):
    """turbomace-export --polar-pair-repulsion include|omit."""
    import torch

    from turbomace import TurboMACEWarning, load
    from turbomace._testing import make_polar_model
    from turbomace.export.cli import main

    torch.set_default_dtype(torch.float64)
    path = tmp_path / "m.model"
    torch.save(make_polar_model(num_interactions=1, pair_repulsion=True), path)
    for choice, meta in (("include", "included"), ("omit", "omitted")):
        out = tmp_path / f"{choice}.tmace"
        with pytest.warns(TurboMACEWarning, match="pair_repulsion"):
            main([str(path), "-o", str(out), "--polar-pair-repulsion", choice])
        assert load(str(out)).program.meta["polar"]["pair_repulsion"] == meta
