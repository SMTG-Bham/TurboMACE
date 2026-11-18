"""The exporter warns about the energy step at r_max of NonLinear/attention blocks with apply_cutoff=True (#385)."""

import warnings

import pytest

from support.helpers import make_model
from turbomace import TurboMACEWarning
from turbomace.export.mace_export import export_model

NONLINEAR = "RealAgnosticResidualNonLinearInteractionBlock"
ATTENTION = "RealAgnosticAttResidualInteractionBlock"


def _export_warnings(model):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        export_model(model)
    return [w for w in rec if issubclass(w.category, TurboMACEWarning) and "apply_cutoff=True" in str(w.message)]


@pytest.mark.parametrize("block", [NONLINEAR, ATTENTION])
def test_block_with_apply_cutoff_warns(block):
    found = _export_warnings(make_model(block=block, apply_cutoff=True))
    assert len(found) == 1
    assert block in str(found[0].message) and "ACEsuit/mace#1784" in str(found[0].message)


@pytest.mark.parametrize("block", [NONLINEAR, ATTENTION])
def test_block_without_apply_cutoff_is_silent(block):
    assert not _export_warnings(make_model(block=block, apply_cutoff=False))


@pytest.mark.parametrize("block", ["RealAgnosticResidualInteractionBlock", "RealAgnosticInteractionBlock"])
def test_other_blocks_are_silent(block):
    assert not _export_warnings(make_model(block=block, apply_cutoff=True))


def test_mixed_first_block_still_warns():
    found = _export_warnings(make_model(block=NONLINEAR, first_block="RealAgnosticResidualInteractionBlock"))
    assert len(found) == 1
