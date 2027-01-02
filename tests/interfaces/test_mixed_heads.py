"""Mixed heads in one batch: a program exported with several heads evaluates each structure with its own head.

Each structure must get the results the single-head program of its head gives it in the same batch: the backbone is
shared, every head's readout is the single-head export's, and the energy op takes each atom's head's terms in the
single-head order (other heads' terms get exact zero gradients).
"""

import numpy as np
import pytest

from support.helpers import mace_oracle, make_model, sample_structures
from support.model_cases import VARIANTS
from support.tolerances import BATCH_BITS, assert_batch_equal
from turbomace import Program, load
from turbomace.export.mace_export import export_model

CASES = {
    "bias3": VARIANTS["bias_readout_multihead"],  # NonLinearBias readouts, heads a, b, c
    "zbl2": dict(distance_transform="Agnesi", pair_repulsion=True, heads=["a", "b"]),  # a shared scaled term
    "embedding2": VARIANTS["embedding_density"],  # charge/spin embedding and its per-head readout, heads a, b
}


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    kw = CASES[request.param]
    model = make_model(**kw)
    heads = kw["heads"]
    return dict(name=request.param, model=model, heads=heads,
                multi=export_model(model, heads="all"),
                single={h: export_model(model, head=h) for h in heads})


def _structures(heads):
    """Six structures (molecules, small and periodic cells) with their heads in turns, one without a head, and
    charges and spins (read by the embedding models only)."""
    out = []
    for i, at in enumerate(sample_structures() + sample_structures()[::-1]):
        at = at.copy()
        at.rattle(0.02, seed=i)
        at.info["head"] = heads[(i + 1) % len(heads)]
        at.info["total_charge"], at.info["total_spin"] = [(1.0, 1.0), (-2.0, 3.0), (0.0, 2.0)][i % 3]
        out.append(at)
    del out[-1].info["head"]  # the default head
    return out


def _features(case, structures):
    """mace-torch's charge and spin inputs of the embedding models (as atoms.info gives them to TurboMACE)."""
    if "embedding" not in case["name"]:
        return None
    return {k: [a.info[k] for a in structures] for k in ("total_charge", "total_spin")}


def _rows(structures):
    ends = np.cumsum([0] + [len(a) for a in structures])
    return [slice(a, b) for a, b in zip(ends[:-1], ends[1:])]


def _head_of(program, at):
    return at.info.get("head", program.meta["head"])


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_mixed_batch_equals_single_head_programs(case, precision):
    """Every structure of a mixed batch has the results of its head's single-head program (energy, forces, stress,
    node energies; also without forces): that program run on the same batch, and on the structures of that head alone.
    To rounding (``tolerances.BATCH_ROUNDING``) on every platform: on one GitHub Linux runner (an AVX2 CPU about twice
    as slow as the usual ones) an fp64 energy of the embedding model differed in its last bit (1.8e-15 on 14.18), where
    the usual runners give the same bits."""
    structures = _structures(case["heads"])
    rows = _rows(structures)
    tm = load(case["multi"], precision=precision)
    singles = {h: load(p, precision=precision) for h, p in case["single"].items()}
    heads = [_head_of(case["multi"], at) for at in structures]
    for kw in (dict(forces=True, stress=True, node_energy=True), dict(forces=False, stress=False)):
        mixed = tm.compute(structures, **kw)
        same_batch = {h: singles[h].compute(structures, **kw) for h in singles}
        for h in singles:
            idx = [s for s, hs in enumerate(heads) if hs == h]
            alone = singles[h].compute([structures[s] for s in idx], **kw)
            sub_rows = _rows([structures[s] for s in idx])
            for j, s in enumerate(idx):
                for r, rs, si in ((same_batch[h], rows[s], s), (alone, sub_rows[j], j)):
                    assert_batch_equal(mixed["energy"][s], r["energy"][si], precision, err_msg=f"{s} {h}", bits=False)
                    if kw.get("forces"):
                        assert_batch_equal(mixed["forces"][rows[s]], r["forces"][rs], precision, bits=False)
                        assert_batch_equal(mixed["stress"][s], r["stress"][si], precision, bits=False)
                        assert_batch_equal(mixed["node_energy"][rows[s]], r["node_energy"][rs], precision, bits=False)


def test_torch_op_takes_heads(case):
    """torch_op.energy passes features={"head": ...} to the engine: energies and forces (autograd) are those of
    compute_graph with the same heads."""
    import torch

    from turbomace import torch_op
    from turbomace.neighbors import build_graph

    heads = case["heads"]
    tm = load(case["multi"])
    structures = _structures(heads)
    g, cells, pbcs = build_graph(structures, tm.r_max, tm.species_of)
    names = [heads[(i + 1) % len(heads)] for i in range(len(structures))]
    ref = tm.compute_graph(g, features={"head": names})
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)  # noqa: E731
    pos = t(g.positions, torch.float64).requires_grad_(True)
    e = torch_op.energy(tm, pos, t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
                        t(g.receiver, torch.int32), t(np.asarray(g.shifts).reshape(-1, 3), torch.float64),
                        g.n_systems, features={"head": names})
    np.testing.assert_array_equal(e.detach().numpy(), ref["energy"])
    e.sum().backward()
    np.testing.assert_array_equal(-pos.grad.numpy(), ref["forces"])


def test_mixed_batch_matches_mace_torch(case):
    """mace-torch evaluates the batch with a head per structure (its own head handling): the multi-head program
    agrees to rounding with the exact radial MLP."""
    structures = _structures(case["heads"])
    names = [_head_of(case["multi"], at) for at in structures]
    o = mace_oracle(case["model"], structures, head=names, features=_features(case, structures))
    res = load(case["multi"], radial="exact").compute(structures)
    n = np.array([len(a) for a in structures])
    periodic = [s for s, a in enumerate(structures) if a.pbc.all()]
    for got, want, tol in (((res["energy"] - o["energy"]) / n, o["energy"] / n, 1e-11),
                           (res["forces"] - o["forces"], o["forces"], 1e-10),
                           (res["stress"][periodic] - o["stress"][periodic], o["stress"][periodic], 1e-10)):
        # relative to the largest value: the ZBL model reaches 1e5 eV/atom on the rattled small cell
        assert np.abs(got).max() <= tol * max(1.0, np.abs(want).max()), (np.abs(got).max(), np.abs(want).max())


def test_heads_through_features_and_defaults(case):
    """compute_graph takes features={"head": ...} as names or program-head indices; no head is the default head,
    which equals the default single-head export; unknown heads, bad indices and wrong lengths raise."""
    from turbomace.neighbors import build_graph

    multi, heads = case["multi"], case["heads"]
    assert multi.meta["program_heads"] == heads and multi.meta["head"] == heads[0]
    tm = load(multi)
    structures = _structures(heads)
    g, cells, pbcs = build_graph(structures, tm.r_max, tm.species_of)
    names = [heads[(i + 2) % len(heads)] for i in range(len(structures))]
    by_name = tm.compute_graph(g, features={"head": names})
    by_index = tm.compute_graph(g, features={"head": np.array([heads.index(h) for h in names])})
    for k in ("energy", "forces", "dE_dstrain"):
        np.testing.assert_array_equal(by_name[k], by_index[k])
    default = tm.compute_graph(g)  # the head input is set again: no rows left from the last call
    ref = load(export_model(case["model"])).compute_graph(g)  # the default single-head export (warns)
    for k in ("energy", "forces", "dE_dstrain"):
        np.testing.assert_array_equal(default[k], ref[k])
    one = tm.compute_graph(g, features={"head": heads[-1]})  # one head for every system
    np.testing.assert_array_equal(one["energy"], load(case["single"][heads[-1]]).compute_graph(g)["energy"])
    with pytest.raises(ValueError, match="not one of this program's heads"):
        tm.compute_graph(g, features={"head": ["nope"] * len(structures)})
    with pytest.raises(ValueError, match="out of range|must be in"):
        tm.compute_graph(g, features={"head": np.full(len(structures), len(heads))})
    with pytest.raises(ValueError, match="one entry per system"):
        tm.compute_graph(g, features={"head": names[:-1]})
    bad = structures[0].copy()
    bad.info["head"] = "nope"
    with pytest.raises(ValueError, match="not one of this program's heads"):
        tm.compute([bad])


@pytest.mark.parametrize("case", ["embedding2"], indirect=True)
def test_export_cli_writes_several_heads_with_fixed_features(case, tmp_path, capsys):
    """turbomace-export --heads a,b --total-charge 1: one program with both heads and the charge folded into the
    element table, which evaluates as the multi-head program with that charge (and the default spin)."""
    import torch

    from turbomace.export.cli import main

    path, out = tmp_path / "embedding.model", tmp_path / "embedding.tmace"
    torch.save(case["model"], path)
    main([str(path), "-o", str(out), "--heads", "a,b", "--total-charge", "1"])
    assert f"wrote {out}: " in capsys.readouterr().out
    prog = Program.load(str(out))
    assert prog.meta["program_heads"] == ["a", "b"] and prog.meta["head"] == "a"
    assert prog.meta["fixed_features"]["total_charge"] == 1.0 and "embedding" not in prog.meta
    structures = _structures(["a", "b"])[:3]
    for at in structures:
        at.info["total_charge"] = 1.0
        del at.info["total_spin"]
    # fine tables: with fixed features the first convolution reads its input by element, from a table of its own
    energy, multi = (load(p, spline_tol=1e-11).compute(structures)["energy"] for p in (prog, case["multi"]))
    np.testing.assert_allclose(energy, multi, rtol=1e-12)


def test_head_rows_reads_names_indices_and_integral_floats():
    """The per-system head input from names (str or bytes), integer indices, tensors and indices that went through a
    float array; non-integral and non-index values raise."""
    import torch

    from turbomace.embedding import head_rows

    prog = Program({"program_heads": ["a", "b", "c"], "head": "b"}, [], {})
    assert head_rows(prog, 2).tolist() == [1, 1]
    assert head_rows(prog, 3, np.array([2.0, 0.0, 1.0])).tolist() == [2, 0, 1]
    assert head_rows(prog, 2, torch.tensor([1, 2])).tolist() == [1, 2]
    assert head_rows(prog, 2, b"c").tolist() == [2, 2]
    assert head_rows(prog, 2, 2.0).tolist() == [2, 2]
    assert head_rows(prog, 2, [b"a", "c"]).tolist() == [0, 2]
    for value in (np.array([0.5, 1.0]), np.array([np.nan, 1.0])):
        with pytest.raises(ValueError, match="head indices must be integers"):
            head_rows(prog, 2, value)
    for value in (1.5, float("inf"), True, object()):
        with pytest.raises(ValueError, match="a head must be a head name or an integer index into"):
            head_rows(prog, 1, value)


def test_reference_executor_selects_heads(case):
    """The reference executor evaluates a multi-head program like the engine (the per-atom head selection)."""
    from support.model_cases import engine_on_oracle_graph
    from turbomace.reference.executor import compute as ref_compute

    structures = _structures(case["heads"])
    names = [_head_of(case["multi"], at) for at in structures]
    extra = _features(case, structures)
    o = mace_oracle(case["model"], structures, head=names, features=extra)
    feats = {"head": names, **{k: np.asarray(v) for k, v in (extra or {}).items()}}
    ref = ref_compute(case["multi"], o["positions"], o["species"], o["edge_index"], o["unit_shifts"], o["cell"],
                      o["batch"], o["n_systems"], features=feats)
    tm = load(case["multi"], radial="exact")
    res = engine_on_oracle_graph(tm, dict(o, features=feats))
    for k in ("energy", "forces"):
        assert np.abs(ref[k] - res[k]).max() <= 1e-11 * max(1.0, np.abs(ref[k]).max())


def test_export_options_and_file_format(case, tmp_path):
    """heads= with one head is the single-head export; bad names raise; the file of a multi-head program has format
    version 2 (older readers refuse it) and loads back, while single-head files keep version 1."""
    import json

    from safetensors import safe_open

    model, heads = case["model"], case["heads"]
    one = export_model(model, heads=[heads[1]])
    ref = case["single"][heads[1]]
    assert one.meta == ref.meta and [o.to_json() for o in one.ops] == [o.to_json() for o in ref.ops]
    assert all(np.array_equal(one.tensors[k], ref.tensors[k]) for k in ref.tensors)
    sub = export_model(model, heads=heads[::-1], head=heads[-1])
    assert sub.meta["program_heads"] == heads[::-1] and sub.meta["head"] == heads[-1]
    with pytest.raises(ValueError, match="not in"):
        export_model(model, heads=[heads[0], "nope"])
    with pytest.raises(ValueError, match="is not one of heads"):
        export_model(model, heads=[heads[0]], head=heads[1])
    with pytest.raises(ValueError, match="twice"):
        export_model(model, heads=[heads[0], heads[0]])
    for prog, version in ((case["multi"], 2), (ref, 1)):
        path = tmp_path / f"v{version}.tmace"
        prog.save(str(path))
        with safe_open(str(path), framework="numpy") as f:
            assert json.loads(f.metadata()["turbomace"])["format_version"] == version
        back = Program.load(str(path))
        assert back.meta == prog.meta
    s = _structures(heads)[:2]
    np.testing.assert_array_equal(load(Program.load(str(tmp_path / "v2.tmace"))).compute(s)["energy"],
                                  load(case["multi"]).compute(s)["energy"])


def test_ase_calculator_recomputes_when_the_head_changes(case):
    """The ASE calculator reads atoms.info["head"] and counts a changed head as a change of its inputs."""
    from turbomace.ase import TurboMACECalculator

    heads = case["heads"]
    at = _structures(heads)[0]
    at.calc = TurboMACECalculator(load(case["multi"]))
    for h in (heads[0], heads[1], heads[0]):
        at.info["head"] = h
        assert at.get_potential_energy() == load(case["single"][h]).compute(at)["energy"]


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "hip", "metal"])
def test_gpu_backends_take_the_default_head_of_a_multi_head_program(device):
    """CUDA, HIP and Metal have no per-atom head selection: loading a multi-head program warns and reduces it to its
    default head before any backend is touched (without that device here the load then fails)."""
    from turbomace import TurboMACEWarning

    program = export_model(make_model(heads=["a", "b"]), heads="all")
    with pytest.warns(TurboMACEWarning, match="evaluates one head per structure on the CPU only"):
        try:
            load(program, device=device, precision="fp32")
        except Exception:  # the backend itself is not available on every machine
            pass


def test_md_with_mixed_heads_follows_each_heads_trajectory():
    """Batched NVE MD of structures with different heads: every structure follows, bit for bit, the trajectory its
    head's single-head program gives it in the same batch (the drivers read atoms.info["head"])."""
    from turbomace.md import MD, NVE

    model = make_model(heads=["a", "b"])
    multi, single = export_model(model, heads="all"), {h: export_model(model, head=h) for h in "ab"}
    structures = [a for a in _structures(["a", "b"]) if a.pbc.all()]
    assert {_head_of(multi, a) for a in structures} == {"a", "b"}
    run = dict(steps=12, temperature=300.0)
    out = MD(load(multi), ensemble=NVE(), timestep=0.5, skin=0.0, seed=4).run(structures, **run)
    ref = {h: MD(load(p), ensemble=NVE(), timestep=0.5, skin=0.0, seed=4).run(structures, **run)
           for h, p in single.items()}
    for s, at in enumerate(structures):
        r = ref[_head_of(multi, at)][s]
        np.testing.assert_array_equal(out[s].atoms.positions, r.atoms.positions)
        np.testing.assert_array_equal(out[s].atoms.get_velocities(), r.atoms.get_velocities())


def test_pimd_with_mixed_heads_follows_each_heads_run():
    """Batched path-integral MD of walkers with different heads (atoms.info["head"], spread to every bead through the
    drivers' features): each walker's beads and energy have the bits of its head's single-head program on the same
    walkers (the noise is keyed per walker, and skin=0 rebuilds the lists every step in both runs)."""
    from turbomace.pimd import pimd

    model = make_model(heads=["a", "b"])
    multi, single = export_model(model, heads="all"), {h: export_model(model, head=h) for h in "ab"}
    structures = [a for a in _structures(["a", "b"]) if a.pbc.all()]
    assert {_head_of(multi, a) for a in structures} == {"a", "b"}
    kw = dict(beads=2, steps=6, temperature=300.0, timestep=0.25, skin=0.0, log_interval=3, seed=3)
    out = pimd(structures, load(multi), **kw)
    ref = {h: pimd(structures, load(p), **kw) for h, p in single.items()}
    for s, at in enumerate(structures):
        h = _head_of(multi, at)
        other = ref["b" if h == "a" else "a"][s]
        assert not out[s].failed and out[s].energy != other.energy  # the head matters
        np.testing.assert_array_equal(out[s].beads, ref[h][s].beads)
        assert out[s].energy == ref[h][s].energy


def test_vibrations_with_mixed_heads_match_each_molecule_alone():
    """Vibrations of molecules with different heads in one run (their displaced copies batched together): each
    result has the bits of its molecule's run alone with its head's single-head program (on macOS to rounding)."""
    from turbomace.vibrations import Vibrations

    model = make_model(heads=["a", "b"])
    multi, single = export_model(model, heads="all"), {h: export_model(model, head=h) for h in "ab"}
    mols = [a for a in _structures(["a", "b"]) if not a.pbc.any()]
    assert sorted(_head_of(multi, a) for a in mols) == ["a", "b"]
    out = Vibrations(load(multi), max_batch=7).run(mols)
    for at, r in zip(mols, out):
        h = _head_of(multi, at)
        alone = Vibrations(load(single[h])).run(at)
        other = Vibrations(load(single["b" if h == "a" else "a"])).run(at)
        assert r.energy != other.energy
        assert_batch_equal(r.energy, alone.energy)
        assert_batch_equal(r.to_ase().get_hessian_2d(), alone.to_ase().get_hessian_2d())


def test_relax_with_mixed_heads_matches_each_structure_alone():
    """A batched relaxation whose structures have different heads (and finish at different steps, so the batch is
    compacted): each result is that of the structure relaxed alone with its head's single-head program."""
    from turbomace.relax import FIRE, NoCell, Relaxation

    model = make_model(heads=["a", "b"])
    multi, single = export_model(model, heads="all"), {h: export_model(model, head=h) for h in "ab"}
    structures = _structures(["a", "b"])
    kw = dict(optimizer=FIRE(), cell=NoCell())
    out = Relaxation(load(multi), **kw).run(structures, fmax=0.05, steps=300)
    steps = []
    for s, at in enumerate(structures):
        alone = Relaxation(load(single[_head_of(multi, at)]), **kw).run([at], fmax=0.05, steps=300)[0]
        # the engine gives the same bits batched or alone; the relaxation's batched updates can differ in the last
        # bit of a position (5.6e-17 A here; a single-head program relaxed batched and alone differs as much), so
        # the trajectories agree to rounding
        assert out[s].steps == alone.steps and out[s].converged == alone.converged
        # on macOS the engine's batched and single results differ in the last bits too: 300 FIRE steps grow
        # them to 2e-11 eV
        tol = 1e-12 if BATCH_BITS else 1e-9
        assert abs(out[s].energy - alone.energy) <= tol * max(1.0, abs(alone.energy))
        assert np.abs(out[s].atoms.positions - alone.atoms.positions).max() <= tol
        steps.append(alone.steps)
    assert len(set(steps)) > 1  # the structures finished at different steps
