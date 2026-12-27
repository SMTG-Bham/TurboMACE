"""Item 1: parity, with the achieved margin recorded per variant.

CPU tests run everywhere. The CUDA tests need a GPU node. Kernel switches (``TM_JIT``,
``TM_GRAPH``) are cached per process, so those comparisons run in fresh subprocesses.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from support.devices import requires_cuda, requires_metal
from support.helpers import (assert_spline_tables_used, gpu_spline_table, load_spline_for_accuracy,
                             make_model, mace_oracle, sample_structures)
from support.model_cases import VARIANTS, engine_on_oracle_graph
from support.parity import energy_force_errors, output_pair, parity_errors
from support.process_helpers import python_env, run_python
from turbomace import load
from turbomace.export.mace_export import export_model


@pytest.mark.parametrize("key", ["energy", "forces", "stress"])
def test_qualification_rejects_broadcasting(key):
    from support.model_cases import check

    ref = dict(energy=np.ones(3), forces=np.zeros((4, 3)), stress=np.zeros((3, 3, 3)),
               batch=np.array([0, 1, 1, 2]), n_systems=3, periodic=np.ones(3, dtype=bool))
    assert check(ref, ref, 1e-10, 1e-10, 1e-10) == (0, 0, 0)
    short = dict(ref, **{key: ref[key][:1]})
    for a, b in ((ref, short), (short, ref), (short, short)):
        with pytest.raises(AssertionError, match=key):
            parity_errors(a, b)
        with pytest.raises(AssertionError, match=key):
            check(a, b, 1e-10, 1e-10, 1e-10)


def test_qualification_uses_the_periodic_rows(variant_cases):
    (_, oracle), = variant_cases("one_layer")
    np.testing.assert_array_equal(oracle["periodic"], [True, True, False])
    order = [2, 0, 1]
    ref = dict(oracle, periodic=oracle["periodic"][order], stress=oracle["stress"][order])
    got = dict(ref, stress=ref["stress"].copy())
    got["stress"][0] = np.nan
    got["stress"][2, 0, 0] += 0.125
    assert parity_errors(ref, got)[0][2] == pytest.approx(0.125)


def test_qualification_checks_strain_before_dividing_by_volumes(variant_cases):
    (_, oracle), = variant_cases("one_layer")

    class ShortStrain:
        def compute_graph(self, *args, **kwargs):
            return dict(energy=oracle["energy"], forces=oracle["forces"], dE_dstrain=np.zeros((1, 3, 3)))

    with pytest.raises(AssertionError, match="dE_dstrain"):
        engine_on_oracle_graph(ShortStrain(), oracle)


# spline mode differs from exact mode only in the radial op: the variants whose radial code differs (basis,
# distance transform, cutoff, element-pair inputs, the radial's consumers), the others in exact mode only
SPLINE_VARIANTS = ["residual", "density", "agnesi_zbl", "no_apply_cutoff", "nonlinear", "nonlinear_mixed",
                   "gaussian_basis", "chebyshev_basis", "soft_transform", "att", "att_mixed"]
# variants whose spline tables at spline_tol=1e-10 must store an error of at most 1e-10 (stored-table check)
SPLINE_ERROR_VARIANTS = set(SPLINE_VARIANTS) - {"chebyshev_basis"}
CPU_CASES = ([pytest.param(name, "exact", (1e-10, 1e-9, 1e-10), id=f"{name}-exact") for name in VARIANTS]
             + [pytest.param(name, "spline", (1e-6, 1e-5, 1e-6), id=f"{name}-spline") for name in SPLINE_VARIANTS])


@pytest.mark.parametrize("name,mode,tols", CPU_CASES)
def test_cpu_against_mace(name, mode, tols, qual, variant_cases):
    """The CPU engine against mace-torch, exact MLP (every variant) and spline radials (the radial variants): the
    unit-level parity test of the CPU engine."""
    # spline mode is gated at spline_tol=1e-10
    cases = variant_cases(name, reference_forces=True)
    for head, (prog, o) in zip(VARIANTS[name].get("heads") or [None], cases, strict=True):
        tm = load_spline_for_accuracy(prog) if mode == "spline" else load(prog, radial="exact")
        (de, df, ds), scale = parity_errors(o, engine_on_oracle_graph(tm, o))
        if mode == "spline":
            assert_spline_tables_used(tm)
            if name in SPLINE_ERROR_VARIANTS:
                # 1% margin: the sampled error sits on the tolerance, and macOS measured 1.0011e-10 where x86 passes
                assert tm.spline_error <= 1.01e-10, (name, tm.spline_error)
        tag = f"{name}{'/' + str(head) if head else ''} {mode}"
        qual.check("1 cpu parity", tag + " energy", de, tols[0] * scale[0], "eV/atom")
        qual.check("1 cpu parity", tag + " forces", df, tols[1] * scale[1], "eV/A")
        qual.check("1 cpu parity", tag + " stress", ds, tols[2] * scale[2], "eV/A^3")


def test_spline_qualification_needs_prepared_tables(variant_cases):
    (prog, oracle), = variant_cases("residual")
    tm = load(prog, radial="spline")
    with pytest.raises(AssertionError):
        assert_spline_tables_used(tm)
    with gpu_spline_table():
        engine_on_oracle_graph(tm, oracle)
    assert_spline_tables_used(tm)
    tm.engine.release_workspace()
    assert_spline_tables_used(tm)
    exact = load(prog, radial="exact")
    engine_on_oracle_graph(exact, oracle)
    with pytest.raises(AssertionError):
        assert_spline_tables_used(exact)


def test_variant_cases_do_not_depend_on_the_default_dtype():
    """The session-cached oracle is built by whichever test asks first: it must not follow torch's default dtype."""
    import torch
    from support.model_cases import make_variant_cases

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        (_, o), = make_variant_cases("one_layer")
        assert torch.get_default_dtype() == torch.float32
    finally:
        torch.set_default_dtype(old)
    assert o["forces"].dtype == np.float64 and o["energy"].dtype == np.float64


# the default spline_tol=1e-7: the interpolation error users get; att's randomised model has outputs of order 1e5
# whose cancellations amplify the spline error
DEFAULT_TOL = {"residual": (5e-10, 6e-7, 1e-7), "agnesi_zbl": (5e-10, 6e-7, 1e-7), "att": (2e-8, 1e-6, 1.2e-6)}


@pytest.mark.parametrize("name", list(DEFAULT_TOL))
def test_cpu_spline_at_the_default_tolerance(name, qual, variant_cases):
    """Spline tables at the default ``spline_tol=1e-7`` against mace-torch."""
    (prog, o), = variant_cases(name)
    tm = load(prog, radial="spline")
    (de, df, ds), scale = parity_errors(o, engine_on_oracle_graph(tm, o))
    assert_spline_tables_used(tm)
    tols = DEFAULT_TOL[name]
    qual.check("1 spline default tol", name + " energy", de, tols[0] * scale[0], "eV/atom")
    qual.check("1 spline default tol", name + " forces", df, tols[1] * scale[1], "eV/A")
    qual.check("1 spline default tol", name + " stress", ds, tols[2] * scale[2], "eV/A^3")


FP32_CASES = ([pytest.param(name, "exact", id=f"{name}-exact") for name in VARIANTS]
              + [pytest.param(name, "spline", id=f"{name}-spline") for name in SPLINE_VARIANTS])


@pytest.mark.parametrize("name,radial", FP32_CASES)
def test_cpu_fp32_against_mace(name, radial, qual, variant_cases):
    """The float32 CPU engine against mace-torch, every variant and head with the exact radial MLP and the radial
    variants with spline tables (V1). The tolerances scale with the outputs (2e-5 eV/atom, 2e-4 eV/A, 2e-5
    eV/A^3 times max(1, |reference|)), as for CUDA fp32; chebyshev's forces and stress come from the
    finite-difference-checked reference executor (mace-torch's Chebyshev basis has no autograd)."""
    for head, (prog, o) in zip(VARIANTS[name].get("heads") or [None],
                               variant_cases(name, reference_forces=True), strict=True):
        tm = load(prog, precision="fp32", radial=radial)
        (de, df, ds), scale = parity_errors(o, engine_on_oracle_graph(tm, o))
        tag = f"{name}{'/' + str(head) if head else ''} {radial}"
        qual.check("1 cpu fp32 parity", tag + " energy", de, 2e-5 * scale[0], "eV/atom")
        qual.check("1 cpu fp32 parity", tag + " forces", df, 2e-4 * scale[1], "eV/A")
        qual.check("1 cpu fp32 parity", tag + " stress", ds, 2e-5 * scale[2], "eV/A^3")


def test_cpu_is_bitwise_deterministic(qual):
    model = make_model(seed=11)
    tm = load(export_model(model))
    at = sample_structures(seed=3)
    a, b = tm.compute(at), tm.compute(at)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k
    qual.note("1 determinism", "cpu repeat is bitwise identical", 0.0)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("name", list(VARIANTS))
def test_cuda_fp64_against_cpu_and_fp32_against_mace(name, qual, variant_cases):
    kw = VARIANTS[name]
    for head, (prog, o) in zip(kw.get("heads") or [None],
                               variant_cases(name, reference_forces=True), strict=True):
        cpu = load_spline_for_accuracy(prog)
        gpu = load_spline_for_accuracy(prog, device="cuda")
        with gpu_spline_table():  # the CPU reads the GPU's double table, not its packed fp64 table
            a = engine_on_oracle_graph(cpu, o)
        b = engine_on_oracle_graph(gpu, o)
        assert_spline_tables_used(cpu)
        assert_spline_tables_used(gpu)
        tag = f"{name}{'/' + str(head) if head else ''}"
        for k in ("energy", "forces", "stress"):
            # summation order differs between the CPU modules (FMA, AVX) and CUDA; the relative
            # error is about 2e-11 for ordinary models and up to 1e-9 for models whose outputs
            # reach 1e29 (chebyshev with random weights)
            base, got = output_pair(a, b, k)
            rel = np.abs(base - got).max() / max(1.0, np.abs(base).max())
            qual.check("1 cuda fp64 vs cpu", f"{tag} {k} (relative)", rel, 1e-9)
        f32 = load(prog, device="cuda", precision="fp32", spline_tol=1e-7)
        (de, df, ds), scale = parity_errors(o, engine_on_oracle_graph(f32, o))
        qual.check("1 cuda fp32 vs mace", tag + " energy", de, 2e-5 * scale[0], "eV/atom")
        qual.check("1 cuda fp32 vs mace", tag + " forces", df, 2e-4 * scale[1], "eV/A")
        qual.check("1 cuda fp32 vs mace", tag + " stress", ds, 2e-5 * scale[2], "eV/A^3")


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_is_bitwise_deterministic(precision, qual):
    tm = load(export_model(make_model(seed=11)), device="cuda", precision=precision)
    at = sample_structures(seed=3)
    a, b = tm.compute(at), tm.compute(at)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k
    qual.note("1 determinism", f"cuda {precision} repeat is bitwise identical", 0.0)


_CHILD = """
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
tm = load(export_model(make_model(seed=11, hidden="32x0e+32x1o", correlation=3)), device="cuda", precision={precision!r})
structs = sample_structures(seed=3)
g, _, _ = build_graph(structs, tm.r_max, tm.species_of)
g.version = 5
for _ in range(6):   # repeated calls on one graph: capture and replay when graphs are enabled
    r = tm.compute_graph(g)
np.savez({out!r}, energy=r["energy"], forces=r["forces"], virial=r["dE_dstrain"])
"""


_CHILD_RUNS = {}


def _run_child(precision, **env_overrides):
    """A fresh process per setting; the eager run (TM_GRAPH=0) is shared by the two tests below."""
    key = (precision, tuple(sorted(env_overrides.items())))
    if key not in _CHILD_RUNS:
        tests = str(Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.npz")
            env = python_env(env_overrides, remove=("TM_PROFILE", "TM_JIT", "TM_GRAPH"))
            run_python(_CHILD.format(tests=tests, precision=precision, out=out),
                       env=env, options=("-W", "ignore"), timeout=300)
            _CHILD_RUNS[key] = dict(np.load(out))
    return _CHILD_RUNS[key]


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_jit_against_generic_kernels(precision, qual):
    jit = _run_child(precision, TM_GRAPH="0")  # TM_JIT defaults to on
    generic = _run_child(precision, TM_JIT="0", TM_GRAPH="0")
    tol = 1e-9 if precision == "fp64" else 1e-3
    for k in ("energy", "forces", "virial"):
        a, b = output_pair(jit, generic, k)
        rel = np.abs(a - b).max() / max(1.0, np.abs(a).max())
        qual.check("1 jit vs generic", f"{precision} {k} (relative)", rel, tol)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_graph_replay_matches_eager_bitwise(precision, qual):
    eager = _run_child(precision, TM_GRAPH="0")
    replay = _run_child(precision, TM_GRAPH="1")
    for k in eager:
        assert np.array_equal(eager[k], replay[k]), (precision, k)
    qual.note("1 graph replay", f"{precision} replay identical to eager", 0.0)


@requires_metal
@pytest.mark.metal
@pytest.mark.parametrize("name", list(VARIANTS))
def test_metal_fp32_against_mace(name, qual, variant_cases):
    """The fp32 contract on the Apple GPU for every architecture variant."""
    kw = VARIANTS[name]
    for head, (prog, o) in zip(kw.get("heads") or [None],
                               variant_cases(name, reference_forces=True), strict=True):
        tm = load(prog, device="metal", precision="fp32", spline_tol=1e-7)
        r = engine_on_oracle_graph(tm, o)
        assert_spline_tables_used(tm)
        tag = f"{name}{'/' + str(head) if head else ''}"
        (de, df, ds), scale = parity_errors(o, r)
        qual.check("1 metal fp32 vs mace", tag + " energy", de, 2e-5 * scale[0], "eV/atom")
        qual.check("1 metal fp32 vs mace", tag + " forces", df, 2e-4 * scale[1], "eV/A")
        qual.check("1 metal fp32 vs mace", tag + " stress", ds, 2e-5 * scale[2], "eV/A^3")


@requires_metal
@pytest.mark.metal
def test_metal_is_bitwise_deterministic(qual):
    tm = load(export_model(make_model(seed=11)), device="metal", precision="fp32")
    at = sample_structures(seed=3)
    a, b = tm.compute(at), tm.compute(at)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k
    qual.note("1 determinism", "metal fp32 repeat is bitwise identical", 0.0)


@pytest.fixture(scope="module")
def foundation_checkpoint():
    path = os.environ.get("TM_QUAL_CHECKPOINT")
    if not path:
        pytest.skip("set TM_QUAL_CHECKPOINT to a mace-torch model file")
    import torch

    model = torch.load(path, map_location="cpu", weights_only=False).double().eval()
    head = os.environ.get("TM_QUAL_HEAD") or (getattr(model, "heads", None) or ["Default"])[0]
    program = export_model(model, head=head)
    zs = [int(z) for z in model.atomic_numbers]
    z = 14 if 14 in zs else (6 if 6 in zs else zs[0])
    return model, program, head, z, f"{Path(path).name}/{head}"


@pytest.mark.slow
def test_spline_on_a_foundation_model(qual, foundation_checkpoint):
    """A real checkpoint: spline against mace-torch, 1e-8 eV/atom, 2e-6 eV/A."""
    from ase.build import bulk
    from turbomace.embedding import features_from_atoms

    model, program, head, z, name = foundation_checkpoint
    at = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    at.numbers[:] = z
    at.rattle(0.05, seed=0)
    o = mace_oracle(model, [at], head=head, features=features_from_atoms(program, [at]))
    tm = load(program, radial="spline", spline_tol=1e-7)
    r = engine_on_oracle_graph(tm, o)
    assert_spline_tables_used(tm)
    (de, df), _ = energy_force_errors(o, r)
    qual.check(name, "spline energy", de, 1e-8, "eV/atom")
    qual.check(name, "spline forces", df, 2e-6, "eV/A")


@pytest.mark.slow
@pytest.mark.cuda
@requires_cuda
def test_cuda_on_a_foundation_model(qual, foundation_checkpoint):
    """A real checkpoint on CUDA: the fp64 spline against mace-torch at the CPU test's tolerance and against
    the CPU engine on the same double table (relative 1e-9, as the synthetic variants), fp32 at the fp32 contract."""
    from ase.build import bulk
    from turbomace.embedding import features_from_atoms

    model, program, head, z, name = foundation_checkpoint
    at = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    at.numbers[:] = z
    at.rattle(0.05, seed=0)
    o = mace_oracle(model, [at], head=head, features=features_from_atoms(program, [at]))
    gpu = load(program, device="cuda", radial="spline", spline_tol=1e-7)
    cpu = load(program, radial="spline", spline_tol=1e-7)
    with gpu_spline_table():  # the CPU reads the GPU's double table, not its packed fp64 table
        a = engine_on_oracle_graph(cpu, o)
    b = engine_on_oracle_graph(gpu, o)
    assert_spline_tables_used(cpu)
    assert_spline_tables_used(gpu)
    (de, df), _ = energy_force_errors(o, b)
    qual.check(name, "cuda fp64 spline energy", de, 1e-8, "eV/atom")
    qual.check(name, "cuda fp64 spline forces", df, 2e-6, "eV/A")
    for k in ("energy", "forces", "stress"):
        base, got = output_pair(a, b, k)
        rel = np.abs(base - got).max() / max(1.0, np.abs(base).max())
        qual.check(name, f"cuda fp64 vs cpu {k} (relative)", rel, 1e-9)
    f32 = load(program, device="cuda", precision="fp32", spline_tol=1e-7)
    (de, df, ds), scale = parity_errors(o, engine_on_oracle_graph(f32, o))
    qual.check(name, "cuda fp32 energy", de, 2e-5 * scale[0], "eV/atom")
    qual.check(name, "cuda fp32 forces", df, 2e-4 * scale[1], "eV/A")
    qual.check(name, "cuda fp32 stress", ds, 2e-5 * scale[2], "eV/A^3")


@pytest.mark.slow
@pytest.mark.metal
@requires_metal
def test_metal_on_a_foundation_model(qual, foundation_checkpoint):
    """A real checkpoint on the Apple GPU in fp32 against mace-torch in fp64: the fp32 contract."""
    from ase.build import bulk
    from turbomace.embedding import features_from_atoms

    model, program, head, z, name = foundation_checkpoint
    at = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    at.numbers[:] = z
    at.rattle(0.05, seed=0)
    o = mace_oracle(model, [at], head=head, features=features_from_atoms(program, [at]))
    tm = load(program, device="metal", precision="fp32")
    r = engine_on_oracle_graph(tm, o)
    assert_spline_tables_used(tm)
    (de, df, ds), scale = parity_errors(o, r)
    qual.check(name, "metal fp32 energy", de, 2e-5 * scale[0], "eV/atom")
    qual.check(name, "metal fp32 forces", df, 2e-4 * scale[1], "eV/A")
    qual.check(name, "metal fp32 stress", ds, 2e-5 * scale[2], "eV/A^3")


def _record_scan(qual, item, label, radii, left, right, result):
    energy = result["energy"]
    fx = result["forces"].reshape(len(radii), -1, 3)[:, 1, 0]
    qual.note(item, label + " cutoff energy difference", abs(energy[right] - energy[left]), "eV")
    qual.note(item, label + " cutoff force difference", abs(fx[right] - fx[left]), "eV/A")
    # Only atom 1 moves. Include the quadrature residual of the source on the same grid.
    residual = (energy[-1] - energy[0]) + np.trapezoid(fx, x=radii)
    qual.note(item, label + " work plus energy change", residual, "eV")


@pytest.fixture(scope="module", params=["dimer", "crowded"])
def foundation_bond_curve(request, foundation_checkpoint, qual):
    from ase import Atoms
    from turbomace.embedding import features_from_atoms

    model, program, head, z, name = foundation_checkpoint
    rmax = float(model.r_max)
    radii = np.unique(np.r_[np.linspace(max(0.8, 0.25 * rmax), 1.05 * rmax, 65),
                            rmax - 1e-6, rmax + 1e-6])
    left, right = radii.searchsorted([rmax - 1e-6, rmax + 1e-6])
    # Fixed neighbours remain within the cutoff of both atoms throughout the crowded scan.
    fixed = [[0.45 * rmax, 0.28 * rmax, 0], [0.55 * rmax, -0.22 * rmax, 0.1 * rmax]]
    if request.param == "dimer":
        fixed = []
    atoms = [Atoms(numbers=[z] * (2 + len(fixed)), positions=[[0, 0, 0], [r, 0, 0], *fixed])
             for r in radii]
    source = mace_oracle(model, atoms, head=head, features=features_from_atoms(program, atoms))
    item = f"foundation scan {name} {request.param}"
    counts = np.bincount(source["batch"][source["edge_index"][0]], minlength=len(radii))
    qual.note(item, "source directed edges just inside cutoff", counts[left])
    qual.note(item, "source directed edges just outside cutoff", counts[right])
    assert counts[left] - counts[right] == 2 and np.abs(np.diff(counts)).sum() == 2
    _record_scan(qual, item, "source", radii, left, right, source)
    return atoms, radii, left, right, source, counts, item


@pytest.mark.slow
@pytest.mark.parametrize("device,radial,precision,de,df", [
    ("cpu", "exact", "fp64", 1e-10, 1e-9),
    ("cpu", "spline", "fp64", 1e-7, 1e-5),
    pytest.param("cuda", "exact", "fp64", 1e-10, 1e-9, marks=[pytest.mark.cuda, requires_cuda]),
    pytest.param("cuda", "spline", "fp64", 1e-7, 1e-5, marks=[pytest.mark.cuda, requires_cuda]),
    # fp32 rounding floor, not a Metal property: the CPU engine in fp32 misses MP-0 small's Si dimer scan by
    # 1.9e-6 eV/atom and 5.4e-6 eV/A; Metal by up to 1.6e-6 and 1.3e-5 over four checkpoints (M1 Max).
    # The bound rises to 3x the CPU engine's own fp32 error on the same scan where that is larger (see the test).
    pytest.param("metal", "spline", "fp32", 5e-6, 5e-5, marks=[pytest.mark.metal, requires_metal]),
], ids=["cpu-exact", "cpu-spline", "cuda-exact", "cuda-spline", "metal-spline"])
def test_foundation_model_bond_scan(qual, foundation_checkpoint, foundation_bond_curve,
                                    device, radial, precision, de, df):
    from turbomace.neighbors import build_graph

    _, program, _, _, _ = foundation_checkpoint
    atoms, radii, left, right, source, counts, item = foundation_bond_curve
    tm = load(program, device=device, radial=radial, precision=precision)
    label = f"{device} {radial} {precision}"
    # Use the backend's neighbour search for the topology check, and its normal frontend for outputs.
    graph, _, _ = build_graph(atoms, tm.r_max, tm.species_of, backend="cuda" if device == "cuda" else "native")
    np.testing.assert_array_equal(np.bincount(graph.system[graph.sender], minlength=len(radii)), counts)
    out = tm.compute(atoms, stress=False)
    if radial == "spline":
        assert_spline_tables_used(tm)
    if precision == "fp32":
        # Measured fp32 floor: on MACE-OMOL-0 and MH-1's omol head (Si dimer at -7873 eV/atom) the CPU engine in
        # fp32 misses by up to 7.3e-6 eV/atom and 2.1e-4 eV/A (crowded, r = 1.5 A), and Metal by 1.1-1.3x that,
        # above the fixed bounds that the other checkpoints meet. So fp32 must stay within 3x the CPU
        # engine's own fp32 error on this scan, or within the fixed bound when that is larger.
        floor = load(program, device="cpu", radial=radial, precision="fp32").compute(atoms, stress=False)
        (floor_de, floor_df), (e_scale, f_scale) = energy_force_errors(source, floor)
        # The floor itself must meet the fp32 contract so a CPU regression fails instead of widening the bound.
        qual.check(item, "cpu spline fp32 energy per atom (floor)", floor_de, 2e-5 * e_scale, "eV/atom")
        qual.check(item, "cpu spline fp32 forces (floor)", floor_df, 2e-4 * f_scale, "eV/A")
        de, df = max(de, 3 * floor_de), max(df, 3 * floor_df)
    (energy, force), _ = energy_force_errors(source, out)
    qual.check(item, label + " energy per atom", energy, de, "eV/atom")
    qual.check(item, label + " forces", force, df, "eV/A")
    _record_scan(qual, item, label, radii, left, right, out)
