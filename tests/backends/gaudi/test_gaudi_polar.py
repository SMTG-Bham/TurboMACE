"""Float64 electrostatic readouts and their contribution to the card's backward pass (#190)."""
import numpy as np
import pytest
import torch

from support.polar_cases import structures, with_inputs
from support.synthetic_polar import make_synthetic_polar_program
from turbomace import load
from turbomace.gaudi._polar import _HostStage, _split
from turbomace.gaudi.model import check_program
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


@pytest.mark.parametrize("local_energy", [False, True])
def test_polar_split_full_chain_rule(local_energy):
    program = make_synthetic_polar_program(local_energy=local_energy)
    original = list(program.ops)
    actual, expected = _comparison(program, with_inputs(structures()))
    assert original == program.ops
    assert set(actual) == set(expected)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1.e-9, atol=1.e-9, err_msg=key)


def test_polar_split_float32_transfers():
    actual, expected = _comparison(make_synthetic_polar_program(), with_inputs(structures()), roundtrip=True)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=2.e-5, atol=2.e-5, err_msg=key)


def test_split_needs_a_polar_program():
    base, _, _ = _split(make_synthetic_polar_program())
    with pytest.raises(ValueError, match="MACE-POLAR"):
        _split(base)
