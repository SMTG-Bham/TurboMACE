from types import SimpleNamespace
import numpy as np
import torch
import pytest
from turbomace.md import GridMetadynamics
from turbomace.cv import Distance


@pytest.mark.parametrize("d", [1, 2, 3])
def test_grid_derivative_and_rollback(d):
    axes = [np.linspace(0, 2, 41)] * d
    bias = GridMetadynamics(
        [Distance(0, 1, mic=False)] * d,
        [0.2] * d,
        0.1,
        300.0,
        5.0,
        2,
        axes=axes,
        capacity=4,
    )
    bias.start(1, 0, 8, 1.0)
    b = SimpleNamespace(
        pos=torch.zeros(2, 3, dtype=torch.float64),
        items=[SimpleNamespace(index=0, pbc=[False] * 3)],
        S=1,
        offsets=[0, 2],
        cell=torch.eye(3, dtype=torch.float64)[None],
    )
    b.comp_state = [bias.init_state(b)]
    bound = bias.bind(b)
    state = b.comp_state[0]

    def add(step, loc):
        row = b.pos.new_tensor([[step, *([loc] * d), *([0.2] * d), 0.1, 5.0]])
        bound.append(state, row, torch.tensor([True]))

    add(2, 1.0)
    old = bound.table.clone()
    add(4, 1.1)
    state["count"].fill_(1)
    bound.restore_grid()
    assert torch.equal(old, bound.table)
    x = b.pos.new_full((1, 1, d), 1.07, requires_grad=True)
    v, grad = bound.potential(x, state, 3)
    torch.testing.assert_close(torch.autograd.grad(v.sum(), x)[0], grad)
    assert v.item() == pytest.approx(
        0.1
        * (np.exp(-0.5 * d * (0.07 / 0.2) ** 2) - np.exp(-6.25))
        / (1 - np.exp(-6.25)),
        abs=1e-4,
    )


def test_overlap_and_skipped_grid_deposits(monkeypatch):
    monkeypatch.setenv("TM_MD_SYNC", "6")
    bias = GridMetadynamics(
        Distance(0, 1, mic=False),
        0.1,
        0.01,
        300.0,
        4.0,
        2,
        axes=[np.linspace(0, 3, 101)],
        capacity=16,
    )
    bias.start(2, 0, 20, 1.0)
    b = SimpleNamespace(
        pos=torch.zeros(4, 3, dtype=torch.float64),
        S=2,
        offsets=[0, 2, 4],
        items=[SimpleNamespace(index=i, pbc=[False] * 3) for i in range(2)],
        cell=torch.eye(3, dtype=torch.float64)[None].repeat(2, 1, 1),
    )
    state = bias.init_state(b)
    b.comp_state = [state]
    bound = bias.bind(b)
    assert bound.undo_index.shape[1] == 3

    def apply(k):
        row = b.pos.new_tensor(
            [
                [2 * k, 1 + 0.01 * k, 0.1, 0.01, 4.0],
                [2 * k, 1.1 if k % 2 else 4.0, 0.1, 0.01, 4.0],
            ]
        )
        bound.append(state, row, torch.ones(2, dtype=torch.bool))

    for k in range(1, 7):
        apply(k)
    saved = bound.table.clone()
    count = state["count"].clone()
    for k in range(7, 10):
        apply(k)
    state["count"].copy_(count)
    bound.restore_grid()
    assert torch.equal(bound.table, saved)
    assert torch.equal(bound.cursor, count)
