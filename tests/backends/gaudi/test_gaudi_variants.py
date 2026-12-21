"""Every synthetic architecture of tests/support/model_cases.py on the Gaudi card (#188).

Each variant runs at its own width (8 or 16 channels, zero-padded to 64 at load, #158) and widened to 64 channels.
A variant that `check_program` accepts must match the fp64 CPU engine within the fp32 gates on the sample
structures; a variant it rejects must stay in REJECTED, so one that starts to pass is noticed.
"""

import os
import re

import numpy as np
import pytest

from turbomace.gaudi.runtime import lib_dir

from support.model_cases import VARIANTS

pytestmark = [
    pytest.mark.gaudi,
    pytest.mark.skipif(not (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("HABANA_VISIBLE_MODULES")),
                       reason="no Gaudi card assigned"),
    pytest.mark.skipif(not os.path.exists(os.path.join(lib_dir(), "libtm_gaudi_rt.so")),
                       reason="Gaudi runtime not built (bench/gaudi/build.sh)"),
]

TOL_E, TOL_F = 2e-5, 2e-4  # eV/atom, eV/A (G2 targets, fp32 on the card against the fp64 CPU engine)
# Random-weight models can be far more sensitive to float32 than trained ones (Agnesi: CPU fp32 engine 2.6e-4 eV/A;
# Chebyshev: |E| ~ 1e31 eV), so the gate is the larger of the targets and 3x the CPU fp32 engine's own error.
FP32_FACTOR = 3.0
# not supported yet, with the issue that adds each (the reasons come from check_program)
REJECTED = {"att": "edge_mlp (attention)", "att_mixed": "edge_mlp (attention)"}
# at their own width (gates are not padded: scalar and gate counts must be multiples of 64)
REJECTED_NARROW = {"nonlinear": "gate of 16 scalars", "nonlinear_mixed": "gate of 16 scalars"}


def _program(name, C=64):
    """The variant's program, its channel counts set to C (None: the variant's own)."""
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    kw = dict(VARIANTS[name])
    if C is not None:
        kw["hidden"] = re.sub(r"\d+x", f"{C}x", kw.get("hidden", "16x0e+16x1o"))
    return export_model(make_model(**kw), head=(kw.get("heads") or [None])[0])


@pytest.mark.parametrize("C", [None, 64], ids=["own_width", "C64"])
@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variant_on_card(name, C):
    import turbomace as tm
    from support.helpers import sample_structures
    from turbomace.gaudi.model import GaudiModel, check_program

    prog = _program(name, C)
    why = check_program(prog)
    rejected = {**REJECTED, **(REJECTED_NARROW if C is None else {})}
    if name in rejected:
        assert why, f"{name} is now accepted by check_program: test it and remove it from REJECTED"
        pytest.skip(f"not supported yet ({rejected[name]}): {'; '.join(why)}")
    assert not why, why
    cpu, cpu32, g = tm.load(prog, device="cpu"), tm.load(prog, device="cpu", precision="fp32"), GaudiModel(prog)
    for at in sample_structures():
        r, c, d = g.compute(at), cpu.compute(at), cpu32.compute(at)
        tol_e = max(TOL_E * len(at), FP32_FACTOR * abs(d["energy"] - c["energy"]), 1e-5 * abs(c["energy"]))
        tol_f = max(TOL_F, FP32_FACTOR * np.abs(d["forces"] - c["forces"]).max(), 1e-5 * np.abs(c["forces"]).max())
        assert abs(r["energy"] - c["energy"]) <= tol_e
        assert np.abs(r["forces"] - c["forces"]).max() <= tol_f
        if at.pbc.all():
            assert np.abs(r["stress"] - c["stress"]).max() <= max(TOL_E, FP32_FACTOR * np.abs(d["stress"] - c["stress"]).max())


def _frames(n=6, seed=0):
    """Benzene on a 4x4 graphene sheet, randomly displaced by 0.02 A per frame (one plan key, new geometry)."""
    from ase.build import graphene, molecule

    gr = graphene(a=2.46, vacuum=8.0) * (4, 4, 1)
    gr.pbc = True
    benz = molecule("C6H6")
    benz.translate(gr.get_center_of_mass() - benz.get_center_of_mass() + [0, 0, 3.4])
    base, rng, out = gr + benz, np.random.default_rng(seed), []
    for _ in range(n):
        a = base.copy()
        a.positions += rng.normal(0, 0.02, a.positions.shape)
        out.append(a)
    return out


@pytest.mark.parametrize("name", ["bias_readout_multihead", "density", "agnesi_zbl"])
def test_plan_replay_new_geometry(name):
    """Recorded, replayed and fused launch plans over frames of changing geometry: per-call host data (density
    rows, host terms) must be refreshed in replay, and in-place kernels must survive fusion (the linear bias add
    was dropped by fused plans; the density scale was frozen at the recorded call)."""
    import turbomace as tm
    from turbomace.gaudi.model import GaudiModel

    prog = _program(name)
    cpu, g = tm.load(prog, device="cpu"), GaudiModel(prog)
    assert g.plans and g.fuse_plans
    g.FUSE_WAIT_MAX = g.FUSE_AFTER  # fuse on schedule even if the recipe prefetch has not landed (#166)
    g.fuse_async = False  # and in place, so that the later frames run through fused plans
    for at in _frames():
        r, c = g.compute(at), cpu.compute(at)
        assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
        assert np.abs(r["stress"] - c["stress"]).max() < TOL_E


@pytest.mark.parametrize("name", ["embedding", "embedding_density"])
def test_joint_embedding_features(name):
    """Joint (charge/spin) embeddings: per-structure features from atoms.info, batches of different charges, and
    replayed launch plans whose features change between calls of the same geometry (#162)."""
    import turbomace as tm
    from support.helpers import sample_structures
    from turbomace.gaudi.model import GaudiModel

    prog = _program(name)
    cpu, g = tm.load(prog, device="cpu"), GaudiModel(prog)
    for at in sample_structures():
        energies = []
        for info in ({}, {"total_charge": 1.0, "total_spin": 2.0}, {"total_charge": -1.0}, {}):
            a = at.copy()
            a.info.update(info)
            r, c = g.compute(a), cpu.compute(a)
            assert abs(r["energy"] - c["energy"]) < TOL_E * len(a)
            assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
            energies.append(c["energy"])
        assert len({round(e, 6) for e in energies}) == 3  # the features change the energy
    ats = [at.copy() for at in sample_structures()]
    for k, a in enumerate(ats):
        a.info["total_charge"] = float(k - 1)
    r, c = g.compute(ats), cpu.compute(ats)
    assert np.abs(np.asarray(r["energy"]) - np.asarray(c["energy"])).max() < TOL_E * min(len(a) for a in ats)
    assert np.abs(r["forces"] - c["forces"]).max() < TOL_F


def test_mp_family_combination():
    """Density blocks + Agnesi transform + ZBL, the ingredients of MPA-0, OMAT-0 and MP-0b3 (seed 1: a random
    model with sane energies; seed 0 reaches -1e9 eV, where only relative float32 agreement is meaningful)."""
    import turbomace as tm
    from support.helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model
    from turbomace.gaudi.model import GaudiModel, check_program

    prog = export_model(make_model(block="RealAgnosticDensityResidualInteractionBlock",
                                   first_block="RealAgnosticDensityInteractionBlock", distance_transform="Agnesi",
                                   pair_repulsion=True, hidden="64x0e+64x1o", seed=1))
    assert not check_program(prog)
    cpu, g = tm.load(prog, device="cpu"), GaudiModel(prog)
    for at in sample_structures():
        r, c = g.compute(at), cpu.compute(at)
        assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
        if at.pbc.all():
            assert np.abs(r["stress"] - c["stress"]).max() < TOL_E


MH1 = os.environ.get("TM_MH1_TMACE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "build", "gaudi", "inv",
                                                  "mh1.tmace"))


@pytest.mark.skipif(not os.path.exists(MH1), reason="no MACE-MH-1 export (TM_MH1_TMACE, turbomace-export with a head)")
def test_mace_mh1_on_card():
    """The trained MACE-MH-1 (Agnesi, pair inputs, density, ZBL, gates, 512-channel contractions) against the fp64
    CPU engine on a molecule on graphene, Ni and h-BN."""
    import turbomace as tm
    from ase.build import bulk, graphene, molecule
    from turbomace.gaudi.model import GaudiModel, check_program
    from turbomace.program import Program

    prog = Program.load(MH1)
    assert not check_program(prog)
    g, cpu = GaudiModel(prog), tm.load(prog, device="cpu")
    gr = graphene(a=2.46, vacuum=8.0) * (4, 4, 1)
    gr.pbc = True
    benz = molecule("C6H6")
    benz.translate(gr.get_center_of_mass() - benz.get_center_of_mass() + [0, 0, 3.4])
    ni = bulk("Ni", "fcc", a=3.52, cubic=True) * (2, 2, 2)
    ni.rattle(0.05, seed=1)
    hbn = graphene(formula="BN", a=2.50, vacuum=8.0) * (4, 4, 1)
    hbn.pbc = True
    hbn.rattle(0.03, seed=2)
    for at in (gr + benz, ni, hbn, *_frames()):  # the frames run through replayed and fused launch plans
        r, c = g.compute(at), cpu.compute(at)
        assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
        assert np.abs(r["stress"] - c["stress"]).max() < TOL_E


@pytest.mark.slow
@pytest.mark.skipif(not os.path.exists(MH1), reason="no MACE-MH-1 export (TM_MH1_TMACE, turbomace-export with a head)")
def test_mace_mh1_md_follows_cpu_engine():
    """turbomace.md (NVE, 40 steps) with MACE-MH-1 on the card follows the fp64 CPU engine's trajectory."""
    import turbomace as tm
    from turbomace.gaudi.model import GaudiModel
    from turbomace.md import MD, NVE
    from turbomace.program import Program

    prog = Program.load(MH1)
    at = _frames(1)[0]
    runs = [MD(m, ensemble=NVE(), timestep=1.0, seed=3, log_interval=10).run([at.copy()], temperature=300, steps=40)[0]
            for m in (GaudiModel(prog), tm.load(prog, device="cpu"))]
    assert not runs[0].failed and runs[0].steps == 40
    assert np.abs(runs[0].atoms.positions - runs[1].atoms.positions).max() < 1e-5
    assert abs(runs[0].energy - runs[1].energy) < TOL_E * len(at)


OFF23S = os.environ.get("TM_OFF23S_TMACE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "build", "gaudi",
                                                        "inv", "off23s.tmace"))


@pytest.mark.skipif(not os.path.exists(OFF23S), reason="no MACE-OFF23 small export (TM_OFF23S_TMACE)")
def test_mace_off23_small_on_card():
    """MACE-OFF23 small (96 channels, run zero-padded to 128, #158) against the fp64 CPU engine on the water box,
    organic molecules (periodic and not) and displaced water frames (replayed launch plans)."""
    import turbomace as tm
    from support.molecules import organic_molecules, water_box
    from turbomace.gaudi.model import GaudiModel, check_program, pad_channels
    from turbomace.program import Program

    prog = Program.load(OFF23S)
    assert pad_channels(prog) is not prog and not check_program(prog)
    g, cpu = GaudiModel(prog), tm.load(prog, device="cpu")
    water, rng = water_box(), np.random.default_rng(0)
    frames = [water.copy() for _ in range(4)]
    for a in frames:
        a.positions += rng.normal(0, 0.02, a.positions.shape)
    for at in (water, organic_molecules(), organic_molecules(pbc=False), *frames):
        st = bool(at.pbc.all())
        r, c = g.compute(at, stress=st), cpu.compute(at, stress=st)
        assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
        if st:
            assert np.abs(r["stress"] - c["stress"]).max() < TOL_E


@pytest.mark.parametrize("hidden", ["1024x0e", "128x0e+128x1o+128x2e"])
def test_wide_conv_split(hidden):
    """Convs wider than the receiver pass's VLM budget run as channel groups (#189): 1024 channels with l = 0 inputs
    (two groups of 512) and 128 channels with l <= 2 inputs at lmax 3 (187 U terms per block: two groups of 64)."""
    import turbomace as tm
    from support.helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model
    from turbomace.gaudi.model import GaudiModel, check_program, split_wide_convs

    prog = export_model(make_model(hidden=hidden, max_ell=3, seed=1))
    assert split_wide_convs(prog) is not prog and not check_program(prog)
    cpu, cpu32, g = tm.load(prog, device="cpu"), tm.load(prog, device="cpu", precision="fp32"), GaudiModel(prog)
    for at in sample_structures():
        r, c, d = g.compute(at), cpu.compute(at), cpu32.compute(at)
        assert abs(r["energy"] - c["energy"]) <= max(TOL_E * len(at), FP32_FACTOR * abs(d["energy"] - c["energy"]))
        assert np.abs(r["forces"] - c["forces"]).max() <= max(TOL_F, FP32_FACTOR * np.abs(d["forces"] - c["forces"]).max())


OMOL = os.environ.get("TM_OMOL_TMACE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "build", "gaudi", "inv",
                                                    "MACE-omol-0-extra-large-1024.tmace"))


@pytest.mark.skipif(not os.path.exists(OMOL), reason="no MACE-OMOL-0 export (TM_OMOL_TMACE)")
def test_mace_omol_on_card():
    """MACE-OMOL-0 extra large (joint charge/spin embedding, 1024-channel first conv split in two, l <= 2 convs split
    into 64-channel groups, density, gates) against the fp64 CPU engine on neutral, charged and open-shell molecules."""
    import turbomace as tm
    from ase.build import molecule
    from turbomace.gaudi.model import GaudiModel, check_program
    from turbomace.program import Program

    prog = Program.load(OMOL)
    assert not check_program(prog)
    g, cpu = GaudiModel(prog), tm.load(prog, device="cpu")
    for name, info in (("CH3CH2OH", {}), ("C6H6", {"total_charge": 1.0, "total_spin": 2.0}),
                       ("H2O", {"total_charge": -1.0, "total_spin": 2.0})):
        at = molecule(name)
        at.center(6.0)
        at.info.update(info)
        r, c = g.compute(at, stress=False), cpu.compute(at, stress=False)
        assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F


@pytest.mark.parametrize("name,C", [("residual", 64), ("corr2_lmax2", 64), ("scalar_only", None), ("embedding", 64),
                                    ("one_layer", None), ("gaussian_basis", 64), ("three_layers", 64)])
def test_skin_device_geometry_variants(name, C):
    """Skin lists with the edge geometry on the card (#167) against the host geometry path, on architectures with
    other harmonics orders, padded channels, joint embeddings and no Z path: MD at 1500 K across list rebuilds.
    corr2_lmax2 also covers the harmonic rows past lmax 2, which were left as stale device memory (NaN at random
    steps on the host path)."""
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet
    from support.helpers import sample_structures
    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi.model import GaudiModel

    prog = _program(name, C)
    dev, host = GaudiModel(prog), GaudiModel(prog)
    host.device_geometry = False
    at = next(a for a in sample_structures() if a.pbc.all())
    at = at.repeat((2, 2, 2)) if len(at) < 32 else at.copy()
    n = len(at)
    MaxwellBoltzmannDistribution(at, temperature_K=1500, rng=np.random.default_rng(7))
    at.calc = TurboMACECalculator(dev, skin=0.3)
    ref = at.copy()
    ref.calc = TurboMACECalculator(host, skin=0.3)
    dyn = VelocityVerlet(at, 2.0 * units.fs)
    for _ in range(20):
        dyn.run(1)
        ref.positions = at.positions
        assert abs(at.get_potential_energy() - ref.get_potential_energy()) <= max(1e-6 * n, 1e-6 * abs(ref.get_potential_energy()))
        assert np.abs(at.get_forces() - ref.get_forces()).max() <= max(2e-5, 1e-5 * np.abs(ref.get_forces()).max())
    assert at.calc.neighbors.n_builds >= 2
    assert dev._topo is not None and "dg" in dev._topo  # the card path ran


@pytest.mark.parametrize("name", ["density", "agnesi_zbl", "soft_transform", "no_apply_cutoff", "nonlinear"])
def test_device_geometry_off_for_host_terms(name):
    """Models whose host terms read the call's edge vectors (density sums, ZBL) or with element-pair radial rows keep
    the host geometry path (#167)."""
    from turbomace.gaudi.model import GaudiModel

    assert not GaudiModel(_program(name)).device_geometry


@pytest.mark.parametrize("name", ["soft_transform", "no_apply_cutoff", "density", "agnesi_zbl"])
def test_md_nve_without_device_geometry(name):
    """#168: the device-resident loop runs a model that cannot use the device geometry (soft_transform: element-pair
    radial rows) on the host-geometry path and follows ASE's VelocityVerlet with the same model across list rebuilds.
    Models with host terms (density and no_apply_cutoff: edge sums; agnesi_zbl: ZBL) are refused, since those forces
    are added outside the card's force buffer that the loop reads."""
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet
    from support.helpers import sample_structures
    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi.model import GaudiModel

    m = GaudiModel(_program(name))
    assert not m.device_geometry
    at = next(a for a in sample_structures() if a.pbc.all())
    at = at.repeat((2, 2, 2)) if len(at) < 32 else at.copy()
    MaxwellBoltzmannDistribution(at, temperature_K=1500, rng=np.random.default_rng(7))
    if m.host_ops or m.edge_sums:
        with pytest.raises(ValueError, match="host terms"):
            m.md_nve(at, 1)
        return
    ref = at.copy()
    m.md_nve(at, 30, timestep=2.0, skin=0.3)
    assert m.last_resident_stats["rebuilds"] > 0
    ref.calc = TurboMACECalculator(m, skin=0.3)
    VelocityVerlet(ref, 2.0 * units.fs).run(30)
    assert np.abs(at.positions - ref.positions).max() < 1e-4
    assert np.abs(at.get_velocities() - ref.get_velocities()).max() < 1e-4


def test_ase_calculator_passes_charge_and_spin():
    """The ASE calculator's path (_compute_built) reads charge and spin from atoms.info as compute() does: it used
    the features of the model's last compute() call, or the defaults, so a skin-list run ignored them."""
    from ase.build import bulk
    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi.model import GaudiModel

    prog = _program("embedding", 64)
    model, ref = GaudiModel(prog), GaudiModel(prog, plans=False)
    calc = TurboMACECalculator(model, skin=0.3)
    base = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    base.set_atomic_numbers(np.random.default_rng(3).choice((1, 6, 8), size=len(base)))
    rng = np.random.default_rng(0)
    for i in range(4):
        a = base.copy()
        a.positions += rng.normal(0, 0.02, a.positions.shape)
        a.info.update(total_charge=float(i % 3 - 1), total_spin=float(1 + i % 2))
        x = a.copy()
        x.calc = calc
        assert abs(x.get_potential_energy() - float(ref.compute(a)["energy"])) < 1e-5 * len(a), i


def test_per_atom_features_rejected():
    """A model with per-atom embedding features (#431, read from atoms.arrays) is refused before it touches the card:
    their rows come in input order, and the card's nodes are sorted by element, so they would reach the wrong atoms."""
    from copy import deepcopy

    from turbomace.gaudi.model import GaudiModel, check_program

    prog = _program("embedding", 64)
    assert not check_program(prog)
    atom = deepcopy(prog)
    for f in atom.meta["embedding"]["features"]:
        if f["name"] == "total_spin":
            f["per"] = "node"
    why = check_program(atom)
    assert any("per-atom embedding features (total_spin)" in w for w in why), why
    with pytest.raises(NotImplementedError, match="per-atom embedding features"):
        GaudiModel(atom)


def test_density_host_data_follows_the_replayed_plan():
    """Density normalisation (node_div) keeps host data per call; a replayed launch plan must use its own recording's,
    not the last forward's (#167): a padded batch, then a skin-list call of another size, raised a shape error."""
    import torch
    from ase.build import bulk
    from turbomace.ase import TurboMACECalculator
    from turbomace.gaudi.model import GaudiModel
    from turbomace.neighbors import build_graph

    prog = _program("density", 64)
    model, ref = GaudiModel(prog), GaudiModel(prog, plans=False)
    calc = TurboMACECalculator(model, skin=0.3)
    base = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    base.set_atomic_numbers(np.random.default_rng(3).choice((1, 6, 8), size=len(base)))
    rng = np.random.default_rng(0)
    t = lambda x, d: torch.from_numpy(np.array(x, dtype=d))  # noqa: E731
    version = [100]

    def skin(a):
        version[0] += 1
        g, _, _ = build_graph([a], model.r_max, model.species_of)
        return float(model.compute_torch(t(g.positions, np.float64), t(g.species, np.int32), t(g.system, np.int32),
                                         t(g.sender, np.int32), t(g.receiver, np.int32), t(g.shifts, np.float64), 1,
                                         version=version[0])["energy"][0])

    def ase(a):
        b = a.copy()
        b.calc = calc
        return b.get_potential_energy()

    modes = {"batch2": lambda a: float(model.compute([a, a.copy()])["energy"][0]), "ase": ase, "skin": skin,
             "compute": lambda a: float(model.compute(a)["energy"])}
    for name in ["batch2", "ase", "skin", "compute", "batch2", "skin", "ase", "batch2", "compute"]:
        a = base.copy()
        a.positions += rng.normal(0, 0.02, a.positions.shape)
        assert abs(modes[name](a) - float(ref.compute(a)["energy"])) < 1e-5 * len(a), name
