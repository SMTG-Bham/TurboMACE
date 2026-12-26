"""Float64 electrostatic readouts and their contribution to the card's backward pass (#190)."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from support.polar_cases import structures, with_inputs
from support.synthetic_polar import make_synthetic_polar_program
from turbomace import load
from turbomace.gaudi import GaudiModel, GaudiPolarModel
from turbomace.gaudi._polar import _HostStage, _split
from turbomace.gaudi.model import check_program
from turbomace.model import Graph
from turbomace.neighbors import build_graph
from turbomace.polar import inputs_from_atoms
from turbomace.reference.executor import ReferenceExecutor


class _Local(ReferenceExecutor):
    """Stand in for the local card program, exposing its actual intermediate activations."""

    def op_energy(self, op, V, **kw):
        self.values = V
        return super().op_energy(op, V, **kw)

    def run(self, g):
        self.pos = torch.tensor(g.positions, dtype=torch.float64, requires_grad=True)
        self.eps = torch.zeros(g.n_systems, 3, 3, dtype=torch.float64, requires_grad=True)
        sym = .5 * (self.eps + self.eps.transpose(1, 2))
        batch = torch.as_tensor(g.system, dtype=torch.long)
        edges = torch.as_tensor(np.stack([g.sender, g.receiver]), dtype=torch.long)
        shift = torch.as_tensor(g.shifts, dtype=torch.float64)
        p = self.pos + torch.einsum("ni,nij->nj", self.pos, sym[batch])
        sh = shift + torch.einsum("ni,nij->nj", shift, sym[batch[edges[0]]])
        self.local = self.energy(p, torch.as_tensor(g.species, dtype=torch.long), edges, sh, batch, g.n_systems)

    def backward(self, seeds):
        loss = self.local.sum()
        for name, blocks in seeds.items():
            for x, grad in zip(self.values[name], blocks):
                loss = loss + (x * torch.from_numpy(grad)).sum()
        pos, eps = torch.autograd.grad(loss, [self.pos, self.eps])
        return dict(energy=self.local.detach().numpy(), node_energy=self.aux["node_energy"].detach().numpy(),
                    forces=-pos.numpy(), dE_dstrain=eps.numpy())


def _comparison(p, atoms, roundtrip=False):
    base, tail, layout = _split(p)
    assert check_program(base) == []
    ref = load(p, device="cpu", precision="fp64", radial="exact")
    g, cells, pbc = build_graph(atoms, ref.r_max, ref.species_of)
    inputs = inputs_from_atoms(atoms)
    expected = ref.compute_graph(g, cells=cells, pbc=pbc, total_charges=inputs["total_charge"],
                                 total_spins=inputs["total_spin"], external_fields=inputs["external_field"],
                                 node_energy=True)
    stage = _HostStage(tail, layout)
    card = _Local(base, node_energy=True)
    card.run(g)
    dtype = np.float32 if roundtrip else np.float64
    rows = {name: [t.detach().numpy().astype(dtype) for t in card.values[name]] for name in layout}
    args = rows, g.positions, g.species, g.system, np.asarray(cells), np.asarray(pbc), inputs
    with torch.inference_mode():
        out, seeds = stage.evaluate(*args, True)
        plain, empty = stage.evaluate(*args, False)
    assert set(seeds) == set(layout) and not empty
    assert "forces" not in plain and "dE_dstrain" not in plain
    for k, v in plain.items():
        np.testing.assert_allclose(v, out[k], atol=1.e-12, rtol=1.e-13)
    for k, v in card.backward({key: [a.astype(dtype) for a in seq] for key, seq in seeds.items()}).items():
        out[k] += v
    return out, expected


@pytest.fixture(scope="module")
def program():
    return make_synthetic_polar_program()


@pytest.mark.parametrize("local_energy", [False, True])
def test_polar_split_full_chain_rule(program, local_energy):
    if not local_energy:
        program = make_synthetic_polar_program(local_energy=False)
    original = list(program.ops)
    actual, expected = _comparison(program, with_inputs(structures()))
    assert original == program.ops
    assert set(actual) == set(expected)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1.e-9, atol=1.e-9, err_msg=key)


def test_polar_split_float32_transfers(program):
    actual, expected = _comparison(program, with_inputs(structures()), roundtrip=True)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=2.e-5, atol=2.e-5, err_msg=key)


def test_split_needs_a_polar_program(program):
    base, _, _ = _split(program)
    with pytest.raises(ValueError, match="MACE-POLAR"):
        _split(base)


class _StandIn(GaudiModel):
    """Run GaudiModel's host paths with a differentiable local calculation in place of device kernels."""

    def __init__(self, program, *, plans, card, n_int):
        assert not plans
        self.program = program
        self.card, self.r_max = card, program.meta["r_max"]
        self._z2idx = np.full(119, -1, np.int32)
        self._z2idx[program.meta["atomic_numbers"]] = np.arange(len(program.meta["atomic_numbers"]))
        self._shift_cache = self._node_sel = self._halo = self._polar_call = self.dispersion = None
        self._oom_depth = self._pin_gen = 0
        self.oom_retry = False
        self._pin, self.node_inputs = {}, {}
        self.rt = SimpleNamespace(pinned=np.empty, sync=lambda: None,
                                  d2h_async=lambda src, dst: np.copyto(dst, src) or dst)

    def _graph_edges_host(self, positions, species, sender, receiver, shifts, version):
        perm = np.argsort(species, kind="stable")
        return perm, species[perm], (sender, receiver, shifts)

    def _put_async(self, name, arr):
        assert name.startswith("polar_seed:")
        return arr.copy()

    @torch.inference_mode(False)
    @torch.enable_grad()
    def _step(self, up, species, need_grad):
        call = self._polar_call
        perm, pos, sp, batch = call.geometry
        graph = Graph(pos, sp, batch, *up, len(call.cells))
        card = _Local(self.program, node_energy=True)
        card.run(graph)
        n = len(pos)
        self.g, self.bmeta, vals = {"N": n}, {}, {}
        for name, blocks in call.stage.layout.items():
            self.bmeta[name] = [((c + 63) // 64 * 64, l) for c, l in blocks]
            vals[name] = np.full(self._size(name), np.nan, np.float32)
            for dst, x in zip(self._halo_blocks(name, vals[name]), card.values[name]):
                dst[:, :, :x.shape[2]] = x.detach().numpy()[perm]
        seeds = {}
        for name, raw in call(self, vals, need_grad).items():
            seeds[name] = []
            for src, (c, _) in zip(self._halo_blocks(name, raw), call.stage.layout[name]):
                assert (src[:, :, c:] == 0).all()
                rows = np.empty((n, src.shape[1], c), np.float32)
                rows[perm] = src[:, :, :c]
                seeds[name].append(rows)
        node = card.aux["node_energy"].detach().numpy()[perm]
        if not need_grad:
            assert not seeds
            return node, None, None
        out = card.backward(seeds)
        # Give the strain derivative to the first atom of each system to test reduction in input order.
        w = np.zeros((n, 6))
        w[np.unique(batch, return_index=True)[1]] = out["dE_dstrain"][:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        return node, out["forces"][perm], w[perm]


@pytest.fixture
def models(monkeypatch, program):
    monkeypatch.setattr("turbomace.gaudi.model.GaudiModel", _StandIn)
    with torch.inference_mode():
        model = GaudiPolarModel(program)
    return model, load(program, device="cpu", precision="fp64", radial="exact")


def _matches(actual, expected, atol=2.e-5):
    assert set(actual) == set(expected)
    for name in actual:
        np.testing.assert_allclose(actual[name], expected[name], atol=atol, rtol=2.e-5, err_msg=name)


@pytest.mark.parametrize("forces,stress", [(False, False), (True, False), (False, True), (True, True)])
def test_polar_card_boundary(models, forces, stress):
    model, ref = models
    atoms = with_inputs(structures())
    kw = dict(forces=forces, stress=stress, node_energy=stress)
    with torch.inference_mode():
        result = model.compute(iter(atoms), **kw)
    _matches(result, ref.compute(atoms, **kw))
    stats = model.last_polar_stats
    assert stats["host_seconds"] > 0 and stats["download_bytes"] > 0
    assert stats["upload_bytes"] == (stats["download_bytes"] if forces or stress else 0)


def test_polar_card_torch(models):
    model, ref = models
    atoms = with_inputs(structures())[1:3]
    g, cells, pbc = build_graph(atoms, model.r_max, model.species_of, images=True)
    args = [torch.as_tensor(x) for x in (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)]
    inputs = inputs_from_atoms(atoms)
    kw = dict(cells=torch.tensor(np.asarray(cells)), pbc=torch.tensor(np.asarray(pbc)), node_energy=True,
              total_charges=torch.tensor(inputs["total_charge"]), total_spins=torch.tensor(inputs["total_spin"]),
              external_fields=torch.tensor(inputs["external_field"]))
    out = model.compute_torch(*args, g.n_systems, **kw)
    expected = ref.compute_torch(*args, g.n_systems, **kw)
    assert all(torch.is_tensor(v) and v.device.type == "cpu" for v in out.values())
    _matches(out, expected)


def test_polar_card_response(models):
    model, ref = models
    a = with_inputs(structures())[1]
    out = model.compute(a, response=True)
    # Use the same field step for the CPU difference and on the two sides of the split.
    from turbomace.response import DEFAULT_STEP, compute_with_response

    expected = compute_with_response(ref, [a], True, step=DEFAULT_STEP["fp32"])
    _matches(out, expected, atol=2.e-4)


def test_polar_card_ase(models):
    from turbomace.ase import TurboMACECalculator

    model, ref = models
    a = with_inputs(structures())[1]
    a.calc = TurboMACECalculator(model, skin=.3)
    for charge in (0., 1.):
        a.info["total_charge"] = charge
        expected = ref.compute(a, node_energy=True)
        np.testing.assert_allclose(a.get_charges(), expected["charges"], atol=2.e-5)
        np.testing.assert_allclose(a.get_forces(), expected["forces"], atol=2.e-5)
        np.testing.assert_allclose(a.get_potential_energies(), expected["node_energy"], atol=2.e-5)
        np.testing.assert_allclose(a.get_dipole_moment(), expected["dipole"], atol=2.e-5)


def test_polar_card_recovers_after_failure(models, monkeypatch):
    model, ref = models
    a = with_inputs(structures())[1]
    g, cells, _ = build_graph([a], model.r_max, model.species_of)
    with pytest.raises(ValueError, match="periodic flags"):
        model.compute_graph(g, cells=cells)

    def fail(*args):
        raise RuntimeError("readout error")

    with monkeypatch.context() as m:
        m.setattr(model._stage, "evaluate", fail)
        with pytest.raises(RuntimeError, match="readout error"):
            model.compute(a)
    assert not model.last_polar_stats and model.engine._polar_call is None
    _matches(model.compute(a), ref.compute(a))


@pytest.mark.gaudi
@pytest.mark.skipif(not (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("HABANA_VISIBLE_MODULES")),
                    reason="no Gaudi card assigned")
def test_polar_on_card():
    """Optionally set TM_GAUDI_POLAR_MODEL to an exported POLAR-1-S program for the trained gate."""
    from turbomace.program import Program

    path = os.environ.get("TM_GAUDI_POLAR_MODEL")
    p = Program.load(path) if path else make_synthetic_polar_program()
    model = GaudiPolarModel(p)
    ref = load(p, device="cpu", precision="fp64", radial="exact")
    atoms = with_inputs(structures())
    for batch in [[at] for at in atoms] + [atoms]:
        out, expected = model.compute(batch), ref.compute(batch)
        counts = np.array([len(a) for a in batch])
        np.testing.assert_allclose(out["energy"] / counts, expected["energy"] / counts, atol=2.e-5, rtol=0)
        for name, tol in (("forces", 2.e-4), ("stress", 2.e-5), ("charges", 1.e-4), ("dipoles", 1.e-4),
                          ("dipole", 1.e-3)):
            np.testing.assert_allclose(out[name], expected[name], atol=tol, rtol=0, err_msg=name)
