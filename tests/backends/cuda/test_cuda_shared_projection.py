"""Numerical guard for CUDA single-species sibling projections."""

import os

import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import python_env, run_python

pytestmark = pytest.mark.cuda

_SCRIPT = r"""
from dataclasses import replace
import sys

import numpy as np
import torch
from ase.build import bulk

from turbomace import load
from turbomace.neighbors import build_graph

tm = load(sys.argv[1], device="cuda", precision=sys.argv[2], elements=[13, 14, 32])
rng = np.random.default_rng(683)
streams = (torch.cuda.default_stream(), torch.cuda.Stream())
for i, n in enumerate((64, 512, 513, 768, 769, 500, 512)):
    if n == 500:
        atoms = bulk("Al", "fcc", cubic=True, a=3.02) * 5
    else:
        atoms = (bulk("Si", "diamond", a=5.43, cubic=True) * (2 if n == 64 else 4 if n == 512 else 6))[:n]
        atoms.positions += rng.uniform(-0.02, 0.02, atoms.positions.shape)
        if i == 2:
            atoms.numbers[::7] = 32
    g, *_ = build_graph([atoms], tm.r_max + 0.02, tm.species_of)
    # Adding an empty system leaves all node rows, edges and matrix shapes
    # unchanged while taking the independent projection path.
    extra = replace(g, n_systems=2, version=-1)
    with torch.cuda.stream(streams[i % 2]):
        ref = tm.compute_graph(extra, forces=True, virial=True, node_energy=True)
        ref = {k: np.array(v, copy=True) for k, v in ref.items() if v is not None}
        for grad in (True, False, True):
            got = tm.compute_graph(g, forces=grad, virial=grad, node_energy=True)
            np.testing.assert_allclose(got["energy"][0] / n, ref["energy"][0] / n, rtol=0, atol=5e-7)
            np.testing.assert_allclose(got["node_energy"], ref["node_energy"], rtol=0, atol=2e-6)
            if grad:
                np.testing.assert_allclose(got["forces"], ref["forces"], rtol=0, atol=1e-5)
                np.testing.assert_allclose(got["dE_dstrain"][0] / atoms.get_volume(),
                                           ref["dE_dstrain"][0] / atoms.get_volume(), rtol=0, atol=5e-8)
        torch.cuda.synchronize()
"""


@pytest.mark.parametrize("precision", ("fp32", "mixed"))
@pytest.mark.parametrize("checkpoint", ("TM_REPEATED_MP0", "TM_REPEATED_MPA0"))
def test_shared_projection_matches_independent(precision, checkpoint):
    skip_unless_cuda()
    path = os.getenv(checkpoint)
    if not path or not os.path.isfile(path):
        pytest.skip(f"requires {checkpoint}")
    env = python_env({"TM_DETERMINISTIC": "0"})
    run_python(_SCRIPT, path, precision, env=env)
