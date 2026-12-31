"""The md ensemble, thermostat and barostat classes and the relax optimiser and cell-filter classes:
validation, repr, to_dict/from_dict, the extension point (a new thermostat is one class), the Berendsen step,
per-system component state across requeues, and the ExpCell constraints.

Bit-for-bit agreement with the string API they replaced is in tests/md/test_ensembles_golden.py.
"""

import math

import numpy as np
import pytest
import torch
from ase import units
from ase.build import bulk

from support.devices import requires_cuda
from support.relax_helpers import LJModel, thermal_argon as argon
from turbomace._segsum import Segments
from turbomace.md import _couple, integrators
from turbomace.md import (MD, MTK, NPT, NVE, NVT, Berendsen, Bussi, CRescale, Ensemble, IsotropicMTK, Langevin,
                          LangevinPiston, MaskedMTK, Melchionna, MelchionnaThermostat, NoseHooverChain, Stage,
                          Thermostat, ensemble_from_dict)
from turbomace.md.stepper import MDState
from turbomace.relax import FIRE, FIRE2, LBFGS, CellFilter, ExpCell, Optimizer, Relaxation

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------- md classes

ENSEMBLES = [NVT(Berendsen(tau=20.0)),
             NPT(Bussi(), CRescale(pressure=1.5, compressibility=0.01, tau=300.0, anisotropic=True))]


@pytest.mark.parametrize("ens", ENSEMBLES, ids=repr)
def test_ensembles_round_trip_and_repr(ens):
    d = ens.to_dict()
    assert ensemble_from_dict(d) == ens and Ensemble.from_dict(d) == ens
    assert eval(repr(ens)) == ens  # the repr is the constructor call
    assert ensemble_from_dict(d).to_dict() == d


@pytest.mark.parametrize("make", [lambda: Langevin(friction=0),
                                  lambda: CRescale(anisotropic=1), lambda: NVT(CRescale()), lambda: NVT("langevin"),
                                  lambda: NPT(Bussi(), Bussi()), lambda: NPT(CRescale(), CRescale()),
                                  lambda: ensemble_from_dict({"type": "NVT", "thermostat": {"type": "Nope"}}),
                                  lambda: ensemble_from_dict({"type": "NPH"}),
                                  lambda: ensemble_from_dict({"type": "NVT", "thermostat": CRescale().to_dict()})])
def test_invalid_components_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_npt_rejects_a_non_periodic_structure():
    at = argon()
    at.pbc = (True, True, False)
    with pytest.raises(ValueError, match="periodic"):
        MD(LJModel(), ensemble=NPT(Bussi(), CRescale())).run([argon(), at], steps=1)


def test_berendsen_scaling_factor():
    """One step rescales by sqrt(1 + dt/tau (T0/T - 1)) (Berendsen et al. 1984, eq. 11); tau = dt hits T0."""
    at = argon(temperature=40.0, seed=3)
    dof = 3 * len(at) - 3
    for tau, temp in ((4.0, 80.0), (40.0, 80.0), (40.0, 10.0)):
        r = MD(LJModel(), ensemble=NVT(Berendsen(tau=tau)), timestep=4.0, log_interval=1).run([at], temperature=temp, steps=1)[0]
        nve = MD(LJModel(), ensemble=NVE(), timestep=4.0, log_interval=1).run([at], steps=1)[0]
        k_nve = nve.log["kinetic"][-1]
        lam2 = 1 + 4.0 / tau * (0.5 * dof * units.kB * temp / k_nve - 1)
        assert np.allclose(r.atoms.get_velocities(), nve.atoms.get_velocities() * math.sqrt(lam2), rtol=0, atol=1e-14)
        assert np.allclose(r.atoms.positions, nve.atoms.positions, rtol=0, atol=1e-13)
        if tau == 4.0:
            assert abs(r.log["temperature"][-1] - temp) < 1e-9


@pytest.mark.parametrize("cubic", [False, True], ids=["full", "cubic"])
def test_full_cell_rescaling_samples_the_ideal_gas_volume(cubic):
    """``P <V> / kT = N + 1`` for free atoms; symmetrised noise with the full noise's drift gave ``N`` (#1083).
    ``cubic``: the noise projected on a cubic group, as with ``FixSymmetry``."""
    from turbomace.md.integrators import crescale_mu_aniso

    n, runs, burn, steps = 4, 4000, 500, 3500
    gen = torch.Generator().manual_seed(1)
    kt = torch.ones(runs, dtype=torch.float64)
    volume, total = torch.full((runs,), n + 1.0, dtype=torch.float64), 0.0
    zero, eye = torch.zeros((runs, 3, 3), dtype=torch.float64), torch.eye(3, dtype=torch.float64)
    for step in range(steps):
        v = torch.randn((runs, n, 3), dtype=torch.float64, generator=gen)
        k = 0.5 * v.transpose(1, 2) @ v
        r = torch.randn((runs, 3, 3), dtype=torch.float64, generator=gen)
        if cubic:
            k, r = (x.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * eye for x in (k, r))
        volume = volume * torch.linalg.det(crescale_mu_aniso(k, zero, volume, kt, 1.0, 0.02, 1.0, 1.0, r))
        if step >= burn:
            total = total + volume / (steps - burn)
    assert float(total.std()) / runs**0.5 < 0.015
    assert float(total.mean()) == pytest.approx(n + 1, abs=0.06)


class CountingThermostat(Thermostat):
    """A toy component with per-system and per-atom state: counts the steps each system took and scales nothing."""

    stages = (Stage.PRE_STEP, Stage.POST_STEP)
    params = ("tag",)
    state_tags = {"count": "sys", "seen": "atom"}

    def __init__(self, tag: str = "x"):
        self.tag = tag

    def init_state(self, st):
        return {"count": torch.zeros(st.S, dtype=torch.int64, device=st.vel.device),
                "seen": torch.zeros(len(st.vel), dtype=torch.float64, device=st.vel.device)}

    def apply(self, st, stage):
        if stage is Stage.POST_STEP:
            st.cstate["count"] += 1
            st.cstate["seen"] += 1.0


class _Gas(MDState):
    """Systems of 1 to 600 atoms with given forces, virials and cells, moved by a component alone."""

    counts = [1, 2, 5, 600, 256, 257, 3, 40]
    dt, timestep, seed, nstep = 2.0 * units.fs, 2.0, 11, 1

    def __init__(self, device, noise, only=None):
        rng, S = np.random.default_rng(3), len(self.counts)
        system = np.repeat(np.arange(S), self.counts)
        n, first = len(system), np.concatenate([[0], np.cumsum(self.counts)[:-1]])
        dof = np.maximum(3.0 * np.array(self.counts) - 3, 0)  # (none for the single atom)
        arrays = dict(system=system, pos=rng.normal(size=(n, 3)) * 5, vel=rng.normal(size=(n, 3)) * 0.02,
                      forces=rng.normal(size=(n, 3)), mass=rng.uniform(1, 200, n),
                      keys=(system << 32) + np.arange(n) - first[system], flat=np.arange(n) - first[system],
                      n_per_atom=np.array(self.counts)[system], dof_per_atom=dof[system].astype(int),
                      chi_mask=integrators.chi_square_mask(self.counts, dof))
        cell = np.eye(3) * np.cbrt(20.0 * np.array(self.counts))[:, None, None] + rng.normal(size=(S, 3, 3)) * 0.3
        w = rng.normal(size=(S, 3, 3)) * np.sqrt(self.counts)[:, None, None]
        systems = dict(cell=cell, cell_ref=cell, volume=np.abs(np.linalg.det(cell)), W=w + w.transpose(0, 2, 1),
                       kt=units.kB * rng.uniform(100, 900, S), dof=dof, sys_keys=np.arange(S))
        if only is not None:
            arrays = {k: v[system == only] for k, v in arrays.items()}
            arrays["system"] = arrays["system"] * 0
            systems = {k: v[only:only + 1] for k, v in systems.items()}
        for k, v in {**arrays, **systems}.items():
            setattr(self, k, torch.as_tensor(np.array(v), device=device))
        self.S = len(self.kt)
        self._segments = Segments(self.system, self.S, sorted=True)  # (as the driver's)
        self.hash_noise, self.gen = noise == "hash", torch.Generator(device).manual_seed(5)

    def set_cell(self, cell, volume):
        self.cell, self.volume = cell, volume


BATHS = {"bussi": Bussi(tau=20.0, track_heat=True), "chain": NoseHooverChain(20.0, n_respa=2),
         "volume": CRescale(1.0, 0.05, 50.0), "full-cell": CRescale(1.0, 0.05, 50.0, anisotropic=True),
         "mtk-volume": IsotropicMTK(1.0, 100.0), "mtk-full-cell": MTK(1.0, 100.0, chain_length=2),
         "piston-volume": LangevinPiston(1.0, 0.01, 1000.0, track_heat=True),
         "piston-lengths": LangevinPiston(1.0, 0.01, 1000.0, anisotropic=True),
         "mtk-lengths": MaskedMTK((False, True, True), 1.0, 100.0), "mtk-length": MaskedMTK(pressure=1.0, tau=100.0),
         "friction": MelchionnaThermostat(20.0), "frame": Melchionna(1.0, 0.05, 1000.0),
         "frame-length": Melchionna(1.0, 0.05, 1000.0, mask=(0, 0, 1))}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
@pytest.mark.parametrize("noise", ["hash", "torch"])
@pytest.mark.parametrize("bath", BATHS)
def test_native_baths_match_the_tensor_operations(bath, noise, device, monkeypatch):
    """The CPU loop and the CUDA kernel give the values of the PyTorch operations to rounding, with the same noise,
    and a system's values do not depend on the batch."""
    bath = BATHS[bath]

    def run(only=None):
        st = _Gas(device, noise, only)
        if not isinstance(bath, (Bussi, CRescale)):
            st.dof.clamp_(min=3)
        if isinstance(bath, MaskedMTK):  # the third cell vector is orthogonal to the others, or all are
            st.cell[:, 2, :2] = st.cell[:, :2, 2] = 0
            if sum(bath.mask) > 1:
                st.cell = torch.diag_embed(st.cell.diagonal(dim1=1, dim2=2))
        st.cstate = bath.init_state(st)
        for st.nstep in range(1, 31):
            for stage in bath.stages:
                bath.apply(st, stage)
        return {"cell": st.cell, "volume": st.volume, **st.cstate}, dict(pos=st.pos, vel=st.vel, forces=st.forces), st

    calls, native_step = [], _couple._run
    monkeypatch.setattr(_couple, "_run", lambda *a: calls.append(1) or native_step(*a))
    systems, atoms, st = run()
    assert len(calls) == 30 * len(bath.stages)
    if noise == "hash":
        for s in (3, 7):
            alone = run(s)
            for k, v in systems.items():
                assert torch.equal(v[s], alone[0][k][0]), k
            for k, v in atoms.items():
                assert torch.equal(v[st.system == s], alone[1][k]), k
    monkeypatch.setattr(_couple, "_begin", lambda *a: None)
    tensor, start = run(), _Gas(device, noise)
    assert not (torch.equal(st.pos, start.pos) and torch.equal(st.vel, start.vel))
    for native, other in zip((systems, atoms), tensor):
        for k, v in native.items():
            torch.testing.assert_close(v, other[k], rtol=1e-10, atol=1e-11, msg=lambda m, k=k: f"{k}: {m}")


def test_native_baths_leave_other_states_to_the_tensor_operations():
    """Systems whose atoms are mixed or lie on several devices have no loop, and a loop takes only arrays it can
    walk."""
    st = _Gas("cpu", "hash")
    a, arrays = _couple._begin(st, _couple._BUSSI)
    with pytest.raises(ValueError, match="vel of a thermostat or barostat step must be contiguous"):
        _couple._run(st, a, dict(arrays, vel=st.vel.T))
    st.whole = False
    assert _couple._begin(st, _couple._BUSSI) is None
    mixed, start = _Gas("cpu", "hash"), _Gas("cpu", "hash")
    order = torch.randperm(len(start.system), generator=torch.Generator().manual_seed(0))
    for name in ("system", "vel", "mass", "keys", "flat", "n_per_atom", "dof_per_atom"):
        setattr(mixed, name, getattr(start, name)[order])
    mixed._segments = Segments(mixed.system, mixed.S)
    assert _couple._begin(mixed, _couple._BUSSI) is None
    bath = BATHS["bussi"]
    for st in (mixed, start):
        st.cstate = bath.init_state(st)
        for stage in bath.stages:
            bath.apply(st, stage)
    torch.testing.assert_close(mixed.vel, start.vel[order], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
def test_carried_reference_fills_given_arrays(device):
    """The step graphs keep the list check's arrays: the same values as in new ones."""
    from turbomace.neighbors import carried_reference

    st = _Gas(device, "hash")
    cinv = torch.linalg.inv(st.cell)
    frac, cell = torch.einsum("ni,nij->nj", st.pos, cinv[st.system]), st.cell * 1.01
    new = carried_reference(frac, st.system, cinv, st.cell, cell, 6.0)
    torch.testing.assert_close(new[0], st.pos * 1.01)
    assert new[1].item() == pytest.approx(0.06 * 3**0.5)
    out = torch.empty_like(new[0]), torch.empty_like(new[1])
    kept = carried_reference(frac, st.system, cinv, st.cell, cell, 6.0, out=out)
    assert all(k is o and torch.equal(o, n) for k, o, n in zip(kept, out, new))


def test_a_new_thermostat_is_one_class_and_its_state_survives_requeueing(monkeypatch):
    """The extension point: a Thermostat subclass runs without driver changes, registers for from_dict, and its
    per-system state follows its structures when a failed structure sends the others back to the queue."""
    ens = NVT(CountingThermostat("a"))
    assert ensemble_from_dict(ens.to_dict()) == ens
    seen = {}
    from turbomace.md import driver

    orig = driver._Batch.save_comp_state

    def spy(self, j):
        out = orig(self, j)
        seen.setdefault(self.items[j].index, []).append(int(out[0]["count"]))
        return out

    monkeypatch.setattr(driver._Batch, "save_comp_state", spy)
    bad = argon(seed=3)
    bad.numbers[0] = 36  # the model returns NaN for systems containing Kr
    out = MD(LJModel(nan_element=36), ensemble=ens).run([argon(seed=1), bad, argon(seed=2)], steps=12)
    assert out[1].failed and not out[0].failed and out[0].steps == 12
    assert seen[0] == [0, 12]  # requeued before any step completed, then 12 counted steps
    ref = MD(LJModel(), ensemble=NVE()).run([argon(seed=1)], steps=12)[0]
    assert np.array_equal(out[0].atoms.positions, ref.atoms.positions)  # the toy changes nothing


def test_shared_component_object_is_not_modified():
    ens = NPT(Langevin(friction=0.02), CRescale(pressure=0.1, compressibility=0.3, tau=200.0))
    before = repr(ens), ens.to_dict()
    MD(LJModel(), ensemble=ens).run([argon()], steps=3)
    assert (repr(ens), ens.to_dict()) == before
    assert vars(ens.thermostat) == {"friction": 0.02}


# ---------------------------------------------------------------- relax classes

@pytest.mark.parametrize("obj", [FIRE2(abc=True), LBFGS(maxstep=0.1, memory=7, alpha=50.0),
                                 ExpCell(pressure=0.01, mask=[1, 1, 1, 0, 0, 0])], ids=repr)
def test_relax_objects_round_trip_and_repr(obj):
    base = Optimizer if isinstance(obj, Optimizer) else CellFilter
    assert base.from_dict(obj.to_dict()) == obj
    assert eval(repr(obj)) == obj


@pytest.mark.parametrize("make", [lambda: FIRE(n_min=1.5), lambda: FIRE2(abc="yes"),
                                  lambda: ExpCell(mask=[1, 0]), lambda: ExpCell(mask=[0] * 6),
                                  lambda: ExpCell(hydrostatic_strain=True, constant_volume=True),
                                  lambda: ExpCell(constant_volume=1),
                                  lambda: Optimizer.from_dict({"type": "SGD"})])
def test_invalid_relax_objects_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_optimizer_object_is_not_modified_by_a_run():
    opt = LBFGS(memory=3)
    structures = [bulk("Ar", "fcc", a=5.4, cubic=True) for _ in range(2)]
    for s in structures:
        s.rattle(0.05, seed=1)
    before = dict(vars(opt))
    a = Relaxation(LJModel(), optimizer=opt).run(structures, fmax=1e-4)
    assert vars(opt) == before
    b = Relaxation(LJModel(), optimizer=opt).run(structures, fmax=1e-4)
    assert [r.steps for r in a] == [r.steps for r in b]
    assert np.array_equal(a[0].atoms.positions, b[0].atoms.positions)


def _strained():
    a = bulk("Ar", "fcc", a=5.5, cubic=True) * (1, 1, 2)
    a.rattle(0.03, seed=2)
    a.set_cell(a.cell @ (np.eye(3) + np.array([[0.03, 0.01, 0], [0.01, -0.02, 0], [0, 0, 0.04]])),
               scale_atoms=True)
    return a


def test_exp_cell_constraints():
    """hydrostatic_strain keeps the shape, constant_volume the volume, a mask the masked strain components."""
    a = _strained()
    c0 = a.cell.array
    r = Relaxation(LJModel(), cell=ExpCell(hydrostatic_strain=True)).run(a, fmax=1e-4, steps=3000)
    f = np.linalg.solve(c0, r.atoms.cell.array)
    assert r.converged and abs(np.linalg.det(f) - 1) > 1e-3
    assert np.allclose(f, np.eye(3) * np.cbrt(np.linalg.det(f)), atol=1e-12)
    r = Relaxation(LJModel(), cell=ExpCell(constant_volume=True)).run(a, fmax=1e-4, steps=3000)
    assert r.converged and abs(r.atoms.get_volume() / a.get_volume() - 1) < 1e-12
    assert np.abs(r.atoms.cell.array - c0).max() > 1e-3
    r = Relaxation(LJModel(), cell=ExpCell(mask=[1, 1, 0, 0, 0, 0])).run(a, fmax=1e-4, steps=3000)
    f = np.linalg.solve(c0, r.atoms.cell.array)  # F^T in row convention: the c axis and the shears stay
    assert r.converged and np.allclose(f[2], [0, 0, 1], atol=1e-12) and np.allclose(f[:, 2], [0, 0, 1], atol=1e-12)
    assert np.allclose(f[0, 1], f[1, 0], atol=1e-12) and abs(f[0, 1]) < 1e-12
    free = Relaxation(LJModel()).run(a, fmax=1e-4, steps=3000)
    assert free.energy < r.energy - 1e-6  # the full relaxation goes lower
