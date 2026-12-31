"""SM80 and SM100 fused density locations, including skin slots and long individual rows."""

import os
import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import os
import sys
import numpy as np
from ase import Atoms
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

m = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=sys.argv[2])
out = {}
for n, cutoff in ((63, 6.45), (64, 6.45), (65, 6.45), (512, 6.66), (512, 6.80), (512, 8.1),
                  (513, 6.45), (768, 6.45), (769, 6.45),
                  (1023, 6.80), (1024, 6.80), (1024, 6.45), (1025, 6.45), (2048, 6.45), (2049, 6.45),
                  (2048, 6.80), (2048, 8.1),
                  (1535, 6.45), (1536, 6.45), (4096, 6.45), (4097, 6.45), (4097, 6.8),
                  (4099, 6.45), (64, 6.45)):
    print("LOC CASE", n, cutoff, file=sys.stderr, flush=True)
    count = n - 1 if n in (513, 4099) else n
    reps = (2, 2, (count + 31) // 32) if count <= 65 else (4, 4, (count + 127) // 128)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * reps
    if len(a) > count:
        del a[count:]
    a.rattle(.025, seed=24)
    a.positions[1] = a.positions[0] + 1.1
    if n == 4099:
        # A second species exercises the packed per-pair grid. The final
        # partial block contains a row that must keep its input order.
        a.numbers[::13] = 8
    structures = [a]
    if n in (513, 4099):
        # Many images in one row. The mean degree still permits fusion.
        structures.append(Atoms("Si", positions=[[0., 0., 0.]], cell=[1.5]*3, pbc=True))
    g, *_ = build_graph(structures, cutoff, m.species_of)
    degree = np.bincount(g.sender, minlength=n)
    if n in (513, 4099):
        assert 32 <= degree.mean() <= 64 < 256 < degree.max()
    elif cutoff == 6.66:
        assert 32 <= degree.mean() <= 64 < degree.max()
    elif cutoff == 6.80:
        assert 64 < degree.mean() <= 96
    elif cutoff == 8.1:
        assert degree.mean() > 96
    else:
        assert 32 <= degree.mean() <= 64
    d = m.device_graph(g, repeated=False)
    for step in (0, 1, 0):
        xyz = g.positions.copy()
        xyz[1] += .20 * step  # cross the Si covalent cutoff
        d.positions = xyz
        result = m.compute_graph(d, forces=True, virial=True, node_energy=True)
        for key, val in result.items():
            out[f"{n}/{len(out)}/{key}"] = np.copy(val)
    out[f"{n}/{len(out)}/energy"] = np.copy(m.compute_graph(d, forces=False, virial=False)["energy"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_density_conv_locations(tmp_path, precision):
    import torch
    arch = torch.cuda.get_device_capability()
    if arch not in ((8, 0), (10, 0)) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 or SM100 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    remove = ("TM_ZBL_BLOCK", "TM_ZBL_ES", "TM_ZBL_BWD_ES", "TM_EDGE_SUM2", "TM_ZBL_DV",
              "TM_ZBL_DV_WARP", "TM_ZBL_SKIP", "TM_ZBL_FAST", "TM_ZBL_F32", "TM_ZBL_TABLE", "TM_NODE_DIV",
              "TM_CONV_LOC", "TM_CONV_ORDER", "TM_FUSE", "TM_CONV_BASIS", "TM_CONV_BASIS_MIN",
              "TM_MX_BASIS_MIN", "TM_PAIR_GRID", "TM_PAIR_DEDUP")
    for tag, switches in (("reference", {"TM_CONV_ORDER": "1"}), ("auto", {})):
        # TM_CONV_ORDER also opts out of automatic forward schedules.
        # Pin prefetch on both sides so the energy comparison isolates
        # location reuse and keeps the same forward reduction order. The
        # limits count stored edges, so the inactive ones stay in the rows.
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0",
                          "TM_FWD_PF": "0", **switches}, remove=remove)
        child = run_python(_RUN, tmp_path / f"{tag}.npz", precision, cwd=ROOT, env=env)
        cases = child.stderr.split("LOC CASE ")[1:]
        assert len(cases) == 24
        for case in cases:
            n, cutoff = case.splitlines()[0].split()
            n, cutoff = int(n), float(cutoff)
            # The fixture verifies 64 to 96 neighbours per receiver on average
            # at 6.80 and more at 8.1. SM80 takes up to 96 of them in fp32 and
            # mixed up to 768 atoms, and up to 64 in fp64 and on larger graphs.
            extended = 1536 <= n <= 4096 and cutoff < 6.80
            if precision == "fp64" and arch == (8, 0):
                paired = 384 <= n <= 768 and cutoff < 6.80
                if tag == "auto":
                    paired = paired or extended
                assert ("two warps per density pair on SM80" in case) == paired, (n, cutoff)
            active = (tag == "auto" and precision != "fp64" and (
                (64 <= n <= 768 and cutoff <= 6.80) or extended
            ))
            if arch == (10, 0):
                eligible = (3 * sms <= n <= 4 * sms if precision == "fp64" else
                            64 <= n <= (1024 if precision == "mixed" else 2048))
                wide = 1024 <= n <= 4096 and cutoff == 6.80 and precision != "fp64"
                paired = tag == "auto" and eligible and (cutoff < 6.80 or wide)
                assert ("two warps per density pair on SM100" in case) == paired, (n, cutoff)
                active = paired and precision != "fp64"
            # Below the first-layer basis threshold the first convolution
            # already filled the location cache. Only density backward reads it.
            writes = active and n >= (300 if precision == "mixed" else 200)
            # On a full A100 the geometry pass of a single fp32 system fills it
            # up to 768 atoms (short_geometry). The graph of 513 has two.
            if arch == (8, 0) and sms == 108 and precision == "fp32" and n <= 768 and n != 513:
                writes = False
            # SM100 can also fill the cache in the packed forward pass.
            # Its one-warp backward continues to evaluate its own locations.
            if arch == (10, 0):
                # The small packed pass handles dense skin lists in all three
                # precisions and fp64 below the two-warp threshold.
                compact = 64 <= n < 1024 and (cutoff == 6.80 or (cutoff < 6.80 and precision == "fp64" and n < 3 * sms))
                if n >= 4096 or compact:
                    writes = tag == "auto"
            assert ("density writes convolution locations" in case) == writes, (n, cutoff)
            assert ("density reads convolution locations" in case) == active, (n, cutoff)
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "reference.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                tol = 1e-11 if precision == "fp64" else 2e-5
                assert np.abs(got[key] - ref[key]).max() <= tol * max(1., np.abs(ref[key]).max()), key
