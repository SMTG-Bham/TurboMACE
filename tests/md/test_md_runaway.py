"""A structure that blows up in MD finishes as failed instead of stopping the run (validation).

Water at 2 fs without constraints with MACE-OFF threw its atoms so far that the neighbour search raised
``RuntimeError: neighbour list: periodic wrap count exceeds int32 range`` before any energy was computed, and the
whole ``MD.run`` stopped. Here a Lennard-Jones argon cell given absurd velocities does the same in its first step;
it must come back with ``failed=True`` while the structure batched with it runs to the end as it does alone, with one
sync per step and with speculative chunks.

the same for blow-ups whose positions stay finite and in range: an NpT cell that collapses (singular, or so thin
that the list cutoff spans more periodic images than the search takes), coincident atoms, and a barostat that raises
on a structure whose virial went non-finite.
"""

import contextlib

import numpy as np
import pytest
import torch

from support.relax_helpers import LJModel, thermal_argon
from support.devices import requires_cuda
from turbomace.md import MD, NPT, NVE, NVT, Langevin
from turbomace.md.component import Barostat, Stage, Thermostat

torch.set_default_dtype(torch.float64)


def _structures():
    ok = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    wild = thermal_argon((2, 2, 2), 40.0, 2, 5.26)
    wild.set_velocities(wild.get_velocities() * 1e12)  # one step moves the atoms ~1e11 cells away
    return [ok, wild]


@pytest.mark.parametrize("sync", ["1", "8"])
def test_runaway_structure_fails_alone(monkeypatch, sync):
    monkeypatch.setenv("TM_MD_SYNC", sync)
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=3, noise="hash")
    ok, wild = _structures()
    res = md.run([ok, wild], temperature=40.0, steps=20, structure_ids=[0, 1])
    assert not res[0].failed and res[0].steps == 20
    assert res[1].failed and res[1].steps < 20
    (alone,) = md.run([ok], temperature=40.0, steps=20, structure_ids=[0])
    assert np.abs(res[0].atoms.positions - alone.atoms.positions).max() < 1e-10


def test_other_errors_are_still_raised(monkeypatch):
    """Only a failed search on runaway positions is turned into a failed structure."""
    def boom(*a, **k):
        raise RuntimeError("something else")

    model = LJModel()
    monkeypatch.setattr(model, "compute_torch", boom)
    md = MD(model, ensemble=NVE(), timestep=4.0, seed=3)
    with pytest.raises(RuntimeError, match="something else"):
        md.run([_structures()[0]], temperature=40.0, steps=2)


@pytest.mark.cuda
@requires_cuda
def test_cuda_runaway_structure_fails_alone():
    """The same on a CUDA MACE engine (speculative chunks and step graphs, the defaults; the eager chunks run on the
    CPU above with TM_MD_SYNC=8)."""
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), device="cuda",
              precision="fp64")
    ok = [a for a in sample_structures() if a.pbc.all()][0] * (2, 2, 2)
    wild = ok.copy()
    md = MD(tm, ensemble=NVT(Langevin(0.02)), timestep=1.0, log_interval=5, seed=3, noise="hash")
    (ref,) = md.run([ok], temperature=300.0, steps=30, structure_ids=[0])
    wild.set_velocities(ref.atoms.get_velocities() * 1e12)
    res = md.run([ok, wild], temperature=300.0, steps=30, structure_ids=[0, 1])
    assert res[1].failed and not res[0].failed and res[0].steps == 30
    assert np.abs(res[0].atoms.positions - ref.atoms.positions).max() < 1e-9


def test_structure_blown_up_on_input_fails_alone(monkeypatch):
    """A structure whose positions are already astronomically far fails in the batch's first evaluation: it
    finishes as failed with a warning quoting the error, the other one runs to the end as it does alone."""
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=3, noise="hash")
    ok, wild = _structures()
    wild.set_velocities(wild.get_velocities() * 0)
    wild.positions[0] = [1e11, 0.0, 0.0]
    with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up"):
        res = md.run([ok, wild], temperature=40.0, steps=20, structure_ids=[0, 1])
    assert res[1].failed and res[1].steps == 0
    assert not res[0].failed and res[0].steps == 20
    (alone,) = md.run([ok], temperature=40.0, steps=20, structure_ids=[0])
    assert np.array_equal(res[0].atoms.positions, alone.atoms.positions)


@pytest.mark.parametrize("sync", ["1", "8"])
def test_runaway_mid_run_keeps_the_others_state(monkeypatch, sync):
    """A structure that runs away after several steps, beside one with a stateful thermostat: the survivor goes on
    from before the failing step (positions, velocities, Bussi state, step counter, hash noise) and ends where it
    ends alone, bit for bit; the failed one keeps its log up to its last completed step."""
    from turbomace.md import Bussi

    monkeypatch.setenv("TM_MD_SYNC", sync)
    # the velocity test would stop this structure at its first step; this test is about the neighbour search
    monkeypatch.setattr("turbomace.md.driver._RUNAWAY_STEP", float("inf"))
    md = MD(LJModel(), ensemble=NVT(Bussi(100.0)), timestep=4.0, log_interval=1, seed=3, noise="hash")
    from ase import units

    ok, wild = _structures()
    # the fastest atom moves an eighth of the neighbour search's int32 wrap range per step: the search fails some
    # steps in, not at the first
    v = thermal_argon((2, 2, 2), 40.0, 2, 5.26).get_velocities()
    per_step = np.abs(v).max() * 4.0 * units.fs
    wild.set_velocities(v * (2**31 * wild.cell.lengths().max() / 8) / per_step)
    with pytest.warns(UserWarning, match="blew up"):
        res = md.run([ok, wild], temperature=40.0, steps=20, structure_ids=[0, 1])
    assert res[1].failed and 1 < res[1].steps < 20, res[1].steps
    assert list(res[1].log["step"]) == list(range(0, res[1].steps + 1))
    assert not res[0].failed and res[0].steps == 20
    (alone,) = md.run([ok], temperature=40.0, steps=20, structure_ids=[0])
    # batched and alone agree to rounding (the per-system sums of a batch of two round differently); a survivor
    # restarted from a wrong state (a zero-force half kick, a stale Bussi state or step) would be far off
    assert np.abs(res[0].atoms.positions - alone.atoms.positions).max() < 1e-10
    assert np.abs(res[0].atoms.get_velocities() - alone.atoms.get_velocities()).max() < 1e-12
    assert np.allclose(res[0].log["temperature"], alone.log["temperature"], rtol=1e-10, atol=0)


# ---------------------------------------------------------------- blow-ups with finite positions

class _Collapse(Barostat):
    """Test barostat: after step ``at`` it squashes the cell of structure ``sid`` along c by ``factor`` (its atoms
    follow); every other cell stays as it is, so a structure batched with it runs as it does alone."""

    stages = (Stage.POST_STEP,)
    needs_virial = False
    params = ("at", "sid", "factor")

    def __init__(self, at=3, sid=1, factor=1e-16):
        self.at, self.sid, self.factor = at, sid, factor

    def apply(self, st, stage):
        hit = st.sys_keys == self.sid
        if st.nstep != self.at or not bool(hit.any()):
            return
        scale = torch.ones(st.S, dtype=st.cell.dtype, device=st.cell.device)
        scale[hit] = self.factor
        cell = st.cell.clone()
        cell[:, 2] *= scale[:, None]  # the c vector (the argon cells are cubic: c along z)
        st.pos[:, 2] *= scale[st.system]
        st.set_cell(cell, torch.linalg.det(cell).abs())


def _collapse_run(factor, monkeypatch, sync):
    monkeypatch.setenv("TM_MD_SYNC", sync)
    ens = NPT(Langevin(0.02), _Collapse(at=3, sid=1, factor=factor))
    md = MD(LJModel(), ensemble=ens, timestep=4.0, log_interval=1, seed=3, noise="hash")
    ok, wild = _structures()
    wild.set_velocities(ok.get_velocities())  # a calm second structure: only the cell collapse stops it
    with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up") as rec:
        res = md.run([ok, wild], temperature=40.0, steps=12, structure_ids=[0, 1])
    assert res[1].failed and res[1].steps == 3, res[1].steps
    assert not res[0].failed and res[0].steps == 12
    (alone,) = md.run([ok], temperature=40.0, steps=12, structure_ids=[0])
    # batched and alone agree to rounding (the per-system sums of a batch of two round differently)
    assert np.abs(res[0].atoms.positions - alone.atoms.positions).max() < 1e-10
    assert np.abs(res[0].atoms.get_velocities() - alone.atoms.get_velocities()).max() < 1e-12
    return " ".join(str(w.message) for w in rec if "blew up" in str(w.message))


@pytest.mark.parametrize("sync", ["1", "8"])
def test_singular_cell_fails_alone(monkeypatch, sync):
    """An NpT cell that collapses to a singular one (|det| below 1e-12, the searches' test) fails its structure; the
    neighbour search raised for the whole batch before."""
    msg = _collapse_run(1e-16, monkeypatch, sync)
    assert "singular cell" in msg, msg


@pytest.mark.parametrize("sync", ["1", "8"])
def test_collapsed_cell_image_count_fails_alone(monkeypatch, sync):
    """A cell squashed to a 1e-10 A plane spacing is not singular, but the list cutoff spans more periodic images
    than the search takes (int32 repeat counts on the CPU): its structure fails with that reason."""
    msg = _collapse_run(1e-11, monkeypatch, sync)
    assert "the cell collapsed" in msg and "periodic image count exceeds integer range" in msg, msg


def test_coincident_atoms_fail_alone_beside_an_open_singular_cell():
    """Beside a slab whose c vector is zero (periodic along a and b only), a structure with coincident atoms fails
    alone (the failure path judges the slab's cell by the search's frame); the slab runs to the end exactly as it does
    alone."""
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=3, noise="hash")
    ok, wild = _structures()
    slab = ok.copy()
    slab.pbc = (True, True, False)
    cell = slab.cell.array.copy()
    cell[2] = 0.0
    slab.set_cell(cell, scale_atoms=False)
    wild.set_velocities(ok.get_velocities())
    wild.positions[5] = wild.positions[0]
    with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up \(neighbour list: coincident atoms"):
        res = md.run([slab, wild], temperature=40.0, steps=20, structure_ids=[0, 1])
    assert res[1].failed and res[1].steps == 0
    assert not res[0].failed and res[0].steps == 20
    (alone,) = md.run([slab], temperature=40.0, steps=20, structure_ids=[0])
    assert np.array_equal(res[0].atoms.positions, alone.atoms.positions)
    assert np.array_equal(res[0].atoms.get_velocities(), alone.atoms.get_velocities())


def _cell_refusing_model(kind):
    """A synthetic model whose sums take images along all three cell vectors: polar (k-space) or MACE + D4 (charges)."""
    from turbomace import Dispersion, _core, load
    from turbomace._testing import make_model, make_polar_model
    from turbomace.export.mace_export import export_model

    if kind == "polar":
        try:
            return load(export_model(make_polar_model(num_interactions=1, recursion_steps=1)), radial="exact")
        except (ImportError, TypeError) as exc:  # graph_longrange / PolarMACE are optional
            pytest.skip(f"polar model unavailable ({exc})")
    if not getattr(_core, "has_host_dispersion", False):
        pytest.skip("needs the host dispersion component")
    d4 = Dispersion(model="d4", method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    return load(export_model(make_model()), radial="exact", dispersion=d4)


@pytest.mark.parametrize("kind", ["polar", "d4"])
def test_cell_refused_by_the_model_fails_alone(kind):
    """The searches take a slab whose c vector is zero, but polar k-space and D4's charge model need a cell of
    non-zero volume and raise. In a batch only that slab fails (as when the search refused it); the proper slab
    beside it runs to the end exactly as it does alone."""
    from support.helpers import open_cell_cases

    tm = _cell_refusing_model(kind)
    bad, _, good = open_cell_cases()["slab_zero_c"]
    ats = [good.copy(), bad.copy()]
    for a in ats:
        a.info.update(total_charge=0.0, total_spin=1.0)
    md = MD(tm, ensemble=NVT(Langevin(0.02)), timestep=0.5, log_interval=2, seed=3, noise="hash")
    with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up \(a cell singular along its non-periodic") as rec:
        res = md.run(ats, temperature=300.0, steps=6, structure_ids=[0, 1])
    # the warning says what to do, and for polar models quotes the engine's message, which says it too
    msg = " ".join(str(w.message) for w in rec if "blew up" in str(w.message))
    assert "give each non-periodic direction a cell vector with vacuum" in msg, msg
    assert "atoms.center(vacuum=10.0, axis=2)" in msg, msg
    if kind == "polar":
        assert "has a singular cell (periodic along x, y only; the cell spans no volume along z)" in msg, msg
    assert res[1].failed and res[1].steps == 0
    assert not res[0].failed and res[0].steps == 6
    (alone,) = md.run(ats[:1], temperature=300.0, steps=6, structure_ids=[0])
    assert np.array_equal(res[0].atoms.positions, alone.atoms.positions)
    assert np.array_equal(res[0].atoms.get_velocities(), alone.atoms.get_velocities())


def test_collapsed_cell_point_limit_fails_alone(monkeypatch):
    """Squashed to a 1.05e-6 A plane spacing, the cell spans about 1.7e7 images along c, within the CPU search's
    per-direction and total image limits, but 32 atoms in 9 x 1.7e7 images are about 5e9 candidate points, beyond its
    admission limit for a thin cell, 2^28. The search refuses it before allocating and
    the structure fails alone with that reason."""
    msg = _collapse_run(1e-7, monkeypatch, "1")
    assert "the cell collapsed" in msg and "more than the CPU search admits (268435456 image points)" in msg, msg
    assert "periodic image count exceeds the enumeration limit" in msg, msg


def test_collapsed_cell_thin_point_limit_fails_alone(monkeypatch):
    """Squashed to a 1.05e-5 A plane spacing, 32 atoms in 9 x 1.7e6 images are about 4.9e8 candidate points:
    below the 2^31 - 1 limit of a bulk cell (which would have admitted a search of tens of GB) but above the 2^28 of
    a thin one, so the structure fails alone before anything is allocated."""
    msg = _collapse_run(1e-6, monkeypatch, "1")
    assert "the cell collapsed" in msg and "more than the CPU search admits (268435456 image points)" in msg, msg
    assert "periodic image count exceeds the enumeration limit" in msg, msg


@pytest.mark.parametrize("image", [False, True])
def test_coincident_atoms_fail_alone(image):
    """Two atoms on the same point (or on each other's periodic image) fail their structure, which the neighbour
    search names; the other structure runs to the end exactly as it does alone."""
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=3, noise="hash")
    ok, wild = _structures()
    wild.set_velocities(ok.get_velocities())
    assert not wild.positions[0].any()  # atom 0 at the origin: atom 5 on its image across the a face, exactly
    wild.positions[5] = wild.cell[0] if image else wild.positions[0]
    with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up \(neighbour list: coincident atoms"):
        res = md.run([ok, wild], temperature=40.0, steps=20, structure_ids=[0, 1])
    assert res[1].failed and res[1].steps == 0
    assert not res[0].failed and res[0].steps == 20
    (alone,) = md.run([ok], temperature=40.0, steps=20, structure_ids=[0])
    assert np.array_equal(res[0].atoms.positions, alone.atoms.positions)
    assert np.array_equal(res[0].atoms.get_velocities(), alone.atoms.get_velocities())


def test_unattributed_search_error_is_still_raised(monkeypatch):
    """A neighbour-search error that no structure's geometry explains (every structure passes the search alone) is
    raised as before."""
    import turbomace._evaluation as ev

    def failing(*a, **k):
        raise RuntimeError("neighbour list: something unexpected")

    monkeypatch.setattr(ev, "build_graph", failing)
    md = MD(LJModel(), ensemble=NVE(), timestep=4.0, seed=3)
    ok, other = _structures()
    other.set_velocities(ok.get_velocities())
    with pytest.raises(RuntimeError, match="something unexpected"):
        md.run([ok, other], temperature=40.0, steps=2)


class _InverseCell(Thermostat):
    """Test thermostat (no thermostatting): takes the inverse of every cell before each step, as the anisotropic
    Langevin piston does; ``torch.linalg.inv`` raises on an exactly singular cell."""

    stages = (Stage.PRE_STEP,)

    def apply(self, st, stage):
        torch.linalg.inv(st.cell)


@pytest.mark.parametrize("sync", ["1", "8"])
def test_component_raising_before_the_forces_fails_it_alone(monkeypatch, sync):
    """A component that raises before the forces (here on a cell squashed to exactly zero along c) fails only that
    structure; the other ends where it ends alone."""
    monkeypatch.setenv("TM_MD_SYNC", sync)
    md = MD(LJModel(), ensemble=NPT(_InverseCell(), _Collapse(at=3, sid=1, factor=0.0)), timestep=4.0,
            log_interval=1, seed=3, noise="hash")
    ok, wild = _structures()
    wild.set_velocities(ok.get_velocities())
    with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up \(its state is non-finite or its cell "
                                         r"singular, and a thermostat or barostat raised"):
        res = md.run([ok, wild], temperature=40.0, steps=12, structure_ids=[0, 1])
    assert res[1].failed and res[1].steps == 3, res[1].steps
    assert not res[0].failed and res[0].steps == 12
    (alone,) = md.run([ok], temperature=40.0, steps=12, structure_ids=[0])
    assert np.abs(res[0].atoms.positions - alone.atoms.positions).max() < 1e-10
    assert np.abs(res[0].atoms.get_velocities() - alone.atoms.get_velocities()).max() < 1e-12


class _PoisonedVirial(LJModel):
    """LJ, but from evaluation ``after`` on, the second system of a batch of two gets a NaN energy and virial (as a
    structure that blew up inside the model would)."""

    def __init__(self, after):
        super().__init__()
        self.after = after

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True):
        out = super().compute_torch(positions, species, system, sender, receiver, shifts, n_systems, version,
                                    forces, virial)
        if n_systems == 2 and self.calls > self.after:
            out["energy"] = out["energy"].clone()
            out["energy"][1] = float("nan")
            if out.get("dE_dstrain") is not None:
                out["dE_dstrain"] = out["dE_dstrain"].clone()
                out["dE_dstrain"][1] = float("nan")
        return out


@pytest.mark.parametrize("sync", ["1", "8"])
@pytest.mark.parametrize("raises", [False, True])
def test_barostat_raising_on_a_broken_structure_fails_it_alone(monkeypatch, sync, raises):
    """The anisotropic Berendsen barostat rotates each cell back (unrotate). On HIP and Metal it takes an SVD, which
    raises on a non-finite cell: a structure whose virial went NaN stopped the whole NpT run in the barostat, before the
    step's non-finite check could drop it. Now that structure fails alone and the other runs to the end, also where the
    engine's matrix functions pass the NaN on."""
    from turbomace.md import BerendsenBarostat, _mat3

    monkeypatch.setenv("TM_MD_SYNC", sync)
    if raises:
        monkeypatch.setattr(_mat3, "_native", lambda *args: None)
    ens = NPT(Langevin(0.02), BerendsenBarostat(pressure=0.0, compressibility=0.01, tau=200.0, mode="anisotropic"))
    md = MD(_PoisonedVirial(after=4), ensemble=ens, timestep=4.0, log_interval=1, seed=3, noise="hash")
    ok, other = _structures()
    other.set_velocities(ok.get_velocities())
    warns = pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up \(its state is non-finite .* raised ")
    with warns if raises else contextlib.nullcontext():
        res = md.run([ok, other], temperature=40.0, steps=10, structure_ids=[0, 1])
    assert res[1].failed and res[1].steps < 10
    assert not res[0].failed and res[0].steps == 10 and np.isfinite(res[0].log["energy"]).all()
