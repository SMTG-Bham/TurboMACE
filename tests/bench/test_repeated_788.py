"""CPU checks for reporting errors in the CUDA grouping benchmark."""

import numpy as np
import pytest

from bench.repeated_788 import _errors, structure


def test_repeated_error_units():
    atoms = structure(1, "perfect")
    ref = dict(energy=np.zeros(1), node_energy=np.zeros(len(atoms)),
               forces=np.zeros((len(atoms), 3)), dE_dstrain=np.zeros((1, 3, 3)))
    trial = {k: v.copy() for k, v in ref.items()}
    # Energy and strain derivative are extensive. Report the raw differences.
    trial["energy"][0] = 5e-11 * len(atoms)
    trial["dE_dstrain"][0, 1, 2] = 5e-11 * atoms.get_volume()
    errors = _errors(ref, trial, atoms, "fp64", "repeated")
    assert errors["energy"] == trial["energy"][0]
    assert errors["dE_dstrain"] == trial["dE_dstrain"][0, 1, 2]
    trial["node_energy"][-1] = 2e-10
    with pytest.raises(AssertionError, match="node_energy"):
        _errors(ref, trial, atoms, "fp64", "repeated")


@pytest.mark.parametrize("bad", ["nan", "missing", "broadcast", "force"])
def test_repeated_rejects_invalid_automatic_output(bad):
    atoms = structure(1, "perfect")
    ref = {"forces": np.zeros((len(atoms), 3))}
    automatic = {"forces": ref["forces"].copy()}
    if bad == "nan":
        automatic["forces"][-1, -1] = np.nan
    elif bad == "missing":
        del automatic["forces"]
    elif bad == "broadcast":
        automatic["forces"] = automatic["forces"][:1]
    else:
        automatic["forces"][-1, -1] = 3e-5
    with pytest.raises(AssertionError, match="automatic"):
        _errors(ref, automatic, atoms, "mixed", ("automatic", 3))
