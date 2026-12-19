"""Set PLUMED_MPI_DRIVER to a wrapper executing mpirun -np 2 plumed driver "$@"."""

import os
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.units import kB
from support.relax_helpers import LJModel, thermal_argon
from turbomace.cv import Distance
from turbomace.md import MD, NVE, OPES, Metadynamics


def _bias(method, labels, adaptive=0, compression=1, **kwargs):
    cv = Distance(0, 1)
    if method == "METAD":
        return Metadynamics(cv, 0.2, 0.01, 300, 5, 2, walkers=labels, **kwargs)
    return OPES(
        cv,
        0.2,
        300,
        5,
        0.3,
        2,
        walkers=labels,
        adaptive=adaptive,
        minimum=0.025,
        compression=compression,
        explore=method.endswith("EXPLORE"),
        **kwargs,
    )


def _native(x, bias):
    n = x.shape[1]
    pos = torch.zeros((len(x), 2 * n, 3), dtype=torch.float64)
    pos[:, 1::2, 0] = torch.from_numpy(x)
    batch = SimpleNamespace(
        S=n,
        pos=pos[0],
        cell=torch.eye(3, dtype=torch.float64).repeat(n, 1, 1),
        offsets=np.arange(0, 2 * n + 1, 2),
        system=torch.arange(n).repeat_interleave(2),
        items=[SimpleNamespace(index=i, pbc=np.zeros(3, dtype=bool)) for i in range(n)],
    )
    bias.start(n, 0, len(x) - 1, 1.0)
    state = bias.init_state(batch)
    batch.comp_state = [state]
    bound = bias.bind(batch)
    trace = []
    for step, frame in enumerate(pos):
        batch.step, batch.pos = step, frame
        bound.apply(
            batch,
            step,
            frame.new_zeros(n),
            torch.zeros_like(frame),
            None,
            initial=step == 0,
        )
        trace.append(torch.stack([state[k] for k in bias.fields], dim=1))
    bound.save(batch)
    bias.write(0)
    return torch.stack(trace).numpy()


@pytest.mark.skipif(not os.getenv("PLUMED_MPI_DRIVER"), reason="requires two MPI ranks")
@pytest.mark.parametrize(
    "method,adaptive,compression",
    [
        ("METAD", 0, 0),
        ("OPES_METAD", 0, 0),
        ("OPES_METAD", 0, 1),
        ("OPES_METAD", 6, 1),
        ("OPES_METAD_EXPLORE", 6, 1),
    ],
)
def test_walkers_mpi(method, adaptive, compression, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t = np.arange(33)
    x = np.column_stack((2 + 0.32 * np.sin(0.43 * t), 2.1 + 0.14 * np.cos(0.75 * t)))
    if method == "METAD":
        bias = _bias(method, [0, 0], hills="native", capacity=32)
        action = "metad: METAD HEIGHT=0.01 SIGMA=0.2"
    else:
        bias = _bias(
            method, [0, 0], adaptive, compression, kernels="native", capacity=32
        )
        sigma = "ADAPTIVE_SIGMA_STRIDE=6" if adaptive else "SIGMA=0.2"
        action = f"opes: {method} BARRIER=0.3 COMPRESSION_THRESHOLD={compression} SIGMA_MIN=0.025 {sigma}"
    for i in range(2):
        (tmp_path / f"frames.{i}.xyz").write_text(
            "".join(f"2\n10 10 10\nH 0 0 0\nH {r:.17g} 0 0\n" for r in x[:, i])
        )
    (tmp_path / "plumed.dat").write_text(
        "cv: DISTANCE ATOMS=1,2 NOPBC\n"
        f"{action} ARG=cv PACE=2 BIASFACTOR=5 FILE=history FMT=%26.17g WALKERS_MPI\n"
        f"PRINT ARG={','.join(bias.fields)} FILE=trace FMT=%26.17g STRIDE=1\n"
    )
    subprocess.run(
        [
            os.environ["PLUMED_MPI_DRIVER"],
            "--multi",
            "2",
            "--ixyz",
            "frames.xyz",
            "--kt",
            str(300 * kB),
            "--timestep",
            "1",
        ],
        check=True,
        timeout=90,
    )
    actual = _native(x, bias)
    history = np.loadtxt("history")
    np.testing.assert_allclose(np.loadtxt("native"), history, atol=2e-13, rtol=1e-10)
    if compression:
        assert 0 < actual[-1, 0, -1] < len(history)
    for i in range(2):
        trace = np.loadtxt(f"trace.{i}")[:, 1:]
        for j, field in enumerate(bias.fields):
            np.testing.assert_allclose(
                actual[:, i, j], trace[:, j], atol=2e-13, rtol=1e-10, err_msg=field
            )


@pytest.mark.parametrize("method", ["METAD", "OPES_METAD"])
def test_group_placement(method, tmp_path):
    atoms = [thermal_argon((2, 2, 2), 40, i, 5.26) for i in range(4)]

    def sample(order, labels, limit):
        colvar = [tmp_path / f"cv{i}" for i in order]
        history = [tmp_path / f"group{i}" for i in dict.fromkeys(labels or [0])]
        paths = {"hills" if method == "METAD" else "kernels": history}
        bias = _bias(method, labels, adaptive=4, capacity=16, colvar=colvar, **paths)
        md = MD(
            LJModel(), ensemble=NVE(), timestep=1, max_systems=limit, log_interval=1
        )
        out = md.run([atoms[i].copy() for i in order], steps=10, bias=bias)
        assert all(not r.failed for r in out)
        return {
            i: (
                colvar[j].read_bytes(),
                history[bias.group_of[j]].read_bytes(),
                bias.rows[j][2].tobytes(),
                out[j].log["bias"].tobytes(),
            )
            for j, i in enumerate(order)
        }

    single = sample([0], None, 1)
    assert single == sample([0], [7], 1)
    group = sample([1, 2], [5, 5], 1)
    for limit in (1, 4):
        placed = sample([3, 1, 0, 2], [8, 5, 7, 5], limit)
        for i, expected in {**single, **group}.items():
            assert placed[i] == expected


@pytest.mark.parametrize("method", ["METAD", "OPES_METAD"])
def test_nan_at_second_deposition(method, monkeypatch):
    # The fifth force call is step four, after the initial evaluation at zero.
    monkeypatch.setenv("TM_MD_SYNC", "1")

    class FailOnFour(LJModel):
        def compute_torch(self, *args, **kwargs):
            if self.calls == 4:
                self.nan_element = 36
            return super().compute_torch(*args, **kwargs)

    good, bad, other = [thermal_argon((2, 2, 2), 40, i, 5.26) for i in range(3)]
    bad.numbers[0] = 36
    records = []
    for atoms, labels, survivor in [
        ([bad, good], [0, 0], 1),
        ([bad, other, good], [0, 1, 0], 2),
        ([other, good, bad], [1, 0, 0], 1),
    ]:
        bias = _bias(method, labels, capacity=8)
        md = MD(FailOnFour(), ensemble=NVE(), timestep=1, log_interval=1)
        out = md.run([a.copy() for a in atoms], steps=8, bias=bias)
        assert [r.failed for r in out] == [a is bad for a in atoms]
        history = bias.rows[survivor][2]
        np.testing.assert_array_equal(history[:, 0], [2, 2, 4, 6, 8])
        np.testing.assert_array_equal(history[2:, 1], out[survivor].log["cv"][4::2])
        records.append(history)
    np.testing.assert_array_equal(records[0], records[1])
    # The first deposit follows the original order in each group.
    np.testing.assert_array_equal(records[0][:2, 1], records[2][1::-1, 1])
