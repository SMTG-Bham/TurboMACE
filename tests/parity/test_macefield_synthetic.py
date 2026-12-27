"""Synthetic MACEField models against mace-field's own forward pass: shapes that the tutorial checkpoints of
``test_macefield.py`` do not cover.

- Several heads: a two-head ``MACEField`` built through mace-field's public constructor (the field blocks are shared by
  the heads, which differ in their readouts, E0 and scale/shift). One program with every head (the head from
  ``atoms.info["head"]``) and a program exported for one named head give each head's energy, forces, stress and dipole
  ``-dE/dE`` at zero and at a general field.
- LAMMPS: the one-head program in ``pair_style turbomace`` with ``efield``, on the CUDA and the CPU engine, against
  ``compute`` (needs the LAMMPS variables of ``tests/interfaces/test_lammps.py``).

The oracle runs in a subprocess (``tests/support/macefield_oracle.py synthetic``) with mace-field's package first on
the path, as in ``test_macefield.py``; set ``TM_MACEFIELD_OVERLAY`` (``TM_MACEFIELD_DIR`` is not needed here).
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_OVERLAY = os.environ.get("TM_MACEFIELD_OVERLAY", "")
_SKIP = None if (_OVERLAY and Path(_OVERLAY).is_dir()) else "set TM_MACEFIELD_OVERLAY (mace-field's package directory)"
needs_oracle = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")


@pytest.fixture(scope="module")
def oracle(tmp_path_factory):
    if _SKIP:
        pytest.skip(_SKIP)
    from ase import Atoms

    out = tmp_path_factory.mktemp("macefield_synthetic")
    script = Path(__file__).resolve().parents[1] / "support" / "macefield_oracle.py"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [_OVERLAY, os.environ.get("PYTHONPATH", "")])))
    r = subprocess.run([sys.executable, "-W", "ignore", str(script), "synthetic", str(out)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    ref = np.load(out / "oracle.npz")
    at = Atoms(numbers=ref["numbers"], positions=ref["positions"], cell=ref["cell"], pbc=True)
    return dict(ref=ref, at=at, all=str(out / "program.tmace"), b=str(out / "program_b.tmace"))


def _at(at, head, field):
    a = at.copy()
    a.info["head"] = head
    a.info["external_field"] = list(field)
    return a


def _check(res, ref, key, n):
    assert abs(float(res["energy"]) - float(ref[key + "_energy"])) <= 1e-10 * n, key
    assert np.abs(res["forces"] - ref[key + "_forces"]).max() <= 1e-9, key
    assert np.abs(res["stress"] - ref[key + "_stress"]).max() <= 1e-9, key
    assert np.abs(res["dipole"] - ref[key + "_dipole"]).max() <= 1e-9 * max(1.0, np.abs(ref[key + "_dipole"]).max()), key


@needs_oracle
def test_oracle_guards(oracle):
    """The field and the head both matter in the fixture, so a program that ignored either would fail below."""
    ref = oracle["ref"]
    for h in ("a", "b"):
        assert abs(float(ref[f"{h}_field_energy"]) - float(ref[f"{h}_zero_energy"])) > 1e-4
        assert np.abs(ref[f"{h}_field_dipole"]).max() > 1e-4
    assert abs(float(ref["a_field_energy"]) - float(ref["b_field_energy"])) > 1e-4


@needs_oracle
def test_two_head_program(oracle):
    """One program with both heads: each structure's head from ``atoms.info["head"]``, also two heads in one batch."""
    from turbomace import load

    ref, at = oracle["ref"], oracle["at"]
    tm = load(oracle["all"], radial="exact")
    assert tm.is_field and sorted(tm.available_heads) == ["a", "b"]
    # 0e + 1o hidden features keep the dot_uvu / scale_uvu lowering (no field_tp), so Metal runs them
    assert "field_tp" not in [op.op for op in tm.program.ops]
    field = tuple(ref["field"])
    for h in ("a", "b"):
        for tag, f in (("zero", (0.0, 0.0, 0.0)), ("field", field)):
            _check(tm.compute(_at(at, h, f)), ref, f"{h}_{tag}", len(at))
    both = tm.compute([_at(at, "a", field), _at(at, "b", field)])
    for s, h in enumerate(("a", "b")):
        assert abs(both["energy"][s] - float(ref[f"{h}_field_energy"])) <= 1e-10 * len(at)
        assert np.abs(both["dipole"][s] - ref[f"{h}_field_dipole"]).max() <= 1e-9 * max(
            1.0, np.abs(ref[f"{h}_field_dipole"]).max())


@needs_oracle
def test_one_named_head(oracle):
    """``export_model(model, head="b")``: a one-head program of head b."""
    from turbomace import load

    ref, at = oracle["ref"], oracle["at"]
    tm = load(oracle["b"], radial="exact")
    assert tm.available_heads == ["b"]
    a = at.copy()
    a.info["external_field"] = list(ref["field"])
    _check(tm.compute(a), ref, "b_field", len(at))


@needs_oracle
def test_response_of_a_head(oracle):
    """``compute(response=True)`` on head a: the Born charges obey the sum rule and the polarisability is symmetric
    within the central difference's error (no oracle values: mace-field's model forward gives no second derivatives
    here; the dipole itself is checked above)."""
    from turbomace import load

    ref, at = oracle["ref"], oracle["at"]
    tm = load(oracle["all"], radial="exact")
    res = tm.compute(_at(at, "a", tuple(ref["field"])), response=True)
    assert res["becs"].shape == (len(at), 3, 3)
    assert np.abs(res["becs"].sum(0)).max() <= 1e-6 * max(1.0, np.abs(res["becs"]).max())
    alpha = res["polarizability"]
    assert np.abs(alpha - alpha.T).max() <= 1e-5 * max(1.0, np.abs(alpha).max())


@needs_oracle
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("variant", [pytest.param("staged", marks=pytest.mark.cuda), "cpu"])
@pytest.mark.parametrize("field", [(0.0, 0.0, 0.0), (0.125, -0.25, 0.375)], ids=["nofield", "field"])
def test_lammps_matches_turbomace(oracle, tmp_path, field, variant, ranks):
    """pair_style turbomace with a one-head program and the ``efield`` keyword, on the CUDA engine (halo staged through
    the host) and on the CPU engine, on one and two ranks: total and per-atom energies, forces and pressure equal
    ``compute`` on the same device (``test_macefield.py``'s LAMMPS check, without the tutorial checkpoints)."""
    from parity.test_macefield import _lammps_single_point
    from support.lammps_helpers import reference_device
    from turbomace import load

    case = dict(tm=load(oracle["b"], precision="fp64"), at=oracle["at"].repeat((2, 2, 2)))
    _lammps_single_point(case, tmp_path, field, ranks, variant, "fp64", dict(device=reference_device(variant)),
                         tol_e=1e-9, tol_f=1e-8, tol_p=(1e-6, 1e-8))


@needs_oracle
@pytest.mark.parametrize("budget", [None, 9])
def test_ring_beads_match_the_field_and_head_of_each_walker(oracle, budget):
    from support.pimd_helpers import state_from
    from turbomace import load
    from turbomace.pimd.forces import BeadForces, bead_inputs

    model = load(oracle["all"], device="cpu", precision="fp64", radial="exact")
    ref = oracle["ref"]
    items = [_at(oracle["at"], "a", (0., 0., 0.)), _at(oracle["at"], "b", ref["field"])]
    state = state_from(items, 3)
    adapter = BeadForces(model, state, max_atoms=budget, **bead_inputs(model, items))
    energy, forces, strain = adapter(state, virial=True)
    for walker, key in enumerate(("a_zero", "b_field")):
        row = slice(state.offsets[walker], state.offsets[walker + 1])
        for bead in range(3):
            result = dict(energy=energy[bead, walker], forces=forces[bead, row].numpy(),
                          dipole=adapter.field_dipoles[bead, walker].numpy(),
                          stress=strain[bead, walker].numpy() / items[walker].get_volume())
            _check(result, ref, key, len(items[walker]))
        np.testing.assert_allclose(adapter.centroid_dipole(state)[walker], ref[key + "_dipole"],
                                   atol=1.e-9, rtol=1.e-9)

    # Move one bead only. The dipole is a mean over configurations.
    state.q[1, 0, 0] += .03
    adapter(state, rebuild=True)
    moved = items[0].copy()
    moved.positions[0, 0] += .03
    expected = model.compute([items[0], moved, items[0]])["dipole"]
    np.testing.assert_allclose(adapter.centroid_dipole(state)[0], expected.mean(0), atol=1.e-9, rtol=1.e-9)
