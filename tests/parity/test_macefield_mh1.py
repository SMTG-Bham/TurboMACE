"""The MACEField-MH-1 foundation checkpoint (mace-field release 1.1.0, #641) against mace-field's own calculator, for
each of its four heads: energy, forces, stress and polarisation at zero and at a general field on the CPU engine
(fp64 and fp32, one program with every head) and the CUDA engine (fp64 and fp32, one program per head), and the Born
effective charges and susceptibility in fp64.

MH-1's hidden features are ``512x0e+512x1o`` (then ``512x0e``) and its field block couples 0e and 1o only, so it runs
on the field ops of #545; it is the real-model check of the exporter's multi-head field programs (#675), the CUDA
field path (#676) and the 512-channel interaction and readout blocks.

Slow (a foundation model). Set ``TM_MACEFIELD_MH1`` to the checkpoint (``MACEField-MH-1.model``, sha256 3e654f1c...;
its e3nn TorchScript needs an NVIDIA driver to unpickle, so on a machine without one point it to a copy re-saved with
``torch.save(torch.load(path, map_location="cpu"))`` on a GPU machine), plus ``TM_MACEFIELD_OVERLAY`` and
``TM_MACEFIELD_DIR`` as for ``test_macefield.py`` (the structure is the tutorial's BaTiO3 sample, 135 atoms).
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_CKPT = os.environ.get("TM_MACEFIELD_MH1", "")
_DIR = os.environ.get("TM_MACEFIELD_DIR", "")
_OVERLAY = os.environ.get("TM_MACEFIELD_OVERLAY", "")
_SKIP = None if (Path(_CKPT).is_file() and _DIR and _OVERLAY and Path(_DIR).is_dir() and Path(_OVERLAY).is_dir()) \
    else ("set TM_MACEFIELD_MH1 (the MACEField-MH-1 checkpoint), TM_MACEFIELD_OVERLAY (mace-field's package "
          "directory) and TM_MACEFIELD_DIR (the tutorial's tutorials/macefield/data directory)")
pytestmark = [pytest.mark.slow, pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")]

FIELD = (0.125, -0.25, 0.375)  # exactly representable in float32, as in test_macefield.py
HEADS = ["pt_head", "MP-ferroelectric", "MP-Dielectric", "Pheasy-MP-Phonon-v1.1"]


@pytest.fixture(scope="module")
def mh1(tmp_path_factory):
    from ase import Atoms

    out = tmp_path_factory.mktemp("mh1")
    script = Path(__file__).resolve().parents[1] / "support" / "macefield_mh1_oracle.py"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [_OVERLAY, os.environ.get("PYTHONPATH", "")])))
    run = subprocess.run([sys.executable, "-W", "ignore", str(script), _CKPT,
                          str(Path(_DIR) / "batio3" / "batio3_qe_train_sample.extxyz"), str(out), *map(str, FIELD)],
                         env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    ref = np.load(out / "oracle.npz")
    at = Atoms(numbers=ref["numbers"], positions=ref["positions"], cell=ref["cell"], pbc=True)
    return dict(ref=ref, at=at, out=out)


def _atoms(at, head, field):
    a = at.copy()
    a.info["external_field"] = list(field)
    a.info["head"] = head
    return a


def _load(mh1, name, device, precision):
    from turbomace import load

    if device == "cuda":
        from support.devices import cuda_available

        if not cuda_available():
            pytest.skip("needs a CUDA build and device")
    return load(str(mh1["out"] / f"program_{name}.tmace"), device=device, precision=precision, radial="exact")


def test_checkpoint_and_guard(mh1):
    """The checkpoint is the one described above (four heads, 0e+1o hidden features), and the field and the head
    both change the oracle's energy, so a program that ignored either would fail below."""
    ref = mh1["ref"]
    assert [str(h) for h in ref["heads"]] == HEADS
    assert [str(h) for h in ref["hidden"]] == ["512x0e+512x1o", "512x0e"]
    n = len(mh1["at"])
    for h in HEADS:
        assert abs(float(ref[f"{h}|field|energy"] - ref[f"{h}|zero|energy"])) > 1.0
        assert np.abs(ref[f"{h}|field|forces"] - ref[f"{h}|zero|forces"]).max() > 1e-3
    e = [float(ref[f"{h}|zero|energy"]) for h in HEADS]
    assert min(abs(a - b) for i, a in enumerate(e) for b in e[i + 1:]) > 1e-3 * n


@pytest.mark.parametrize("device,precision", [
    ("cpu", "fp64"), ("cpu", "fp32"),
    pytest.param("cuda", "fp64", marks=pytest.mark.cuda), pytest.param("cuda", "fp32", marks=pytest.mark.cuda)])
def test_against_mace_field(mh1, device, precision):
    """Every head at zero and at a general field: energy, forces, stress and the polarisation ``-dE/dE / V`` from the
    backward pass. The CPU engine runs the program with every head (each structure's head from ``atoms.info``); the
    CUDA engine, which takes one head per program, the program of each head."""
    from ase.stress import full_3x3_to_voigt_6_stress

    ref, at = mh1["ref"], mh1["at"]
    n, vol = len(at), abs(np.linalg.det(at.cell.array))
    fp64 = precision == "fp64"
    every_head = _load(mh1, "all", device, precision) if device == "cpu" else None
    for h in HEADS:
        tm = every_head if every_head is not None else _load(mh1, h, device, precision)
        assert tm.is_field
        for tag, field in (("zero", (0.0, 0.0, 0.0)), ("field", FIELD)):
            k = f"{h}|{tag}|"
            res = tm.compute(_atoms(at, h, field), forces=True, stress=True)
            de = abs(float(res["energy"]) - float(ref[k + "energy"]))
            df = np.abs(res["forces"] - ref[k + "forces"]).max()
            ds = np.abs(full_3x3_to_voigt_6_stress(res["stress"]) - ref[k + "stress"]).max()
            dp = np.abs(res["dipole"] / vol - ref[k + "polarization"]).max()
            pscale = max(np.abs(ref[k + "polarization"]).max(), 1e-3)
            if fp64:
                assert de <= 1e-9 * n and df <= 1e-8 and ds <= 1e-8 and dp <= 1e-8, (h, tag, de, df, ds, dp)
            else:
                assert de <= 2e-5 * n and df <= 2e-3 and ds <= 2e-4 and dp <= 2e-4 * pscale, (h, tag, de, df, ds, dp)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_response_against_mace_field(mh1, device):
    """Born effective charges and susceptibility of every head in fp64 (central differences in the field) against
    mace-field's autograd, and the BEC sum rule."""
    from turbomace.response import compute_with_response

    ref, at = mh1["ref"], mh1["at"]
    n = len(at)
    for h in HEADS:
        tm = _load(mh1, "all" if device == "cpu" else h, device, "fp64")
        res = compute_with_response(tm, [_atoms(at, h, FIELD)], True, step=1e-4)
        bec = ref[f"{h}|field|becs"].reshape(n, 3, 3)
        chi = ref[f"{h}|field|polarizability"].reshape(3, 3)
        assert np.abs(res["becs"] - bec).max() <= 1e-5 * max(1.0, np.abs(bec).max()), h
        assert np.abs(res["susceptibility"] - chi).max() <= 1e-5 * max(1.0, np.abs(chi).max()), h
        assert np.abs(res["becs"].sum(0)).max() <= 1e-6 * max(1.0, np.abs(bec).max()), h
