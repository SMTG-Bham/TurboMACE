"""Shared scalar conversion must not homogenize distinct public argument policies."""

import pytest

from turbomace._validation import number as shared_number
from turbomace.constraints.base import _number as constraint_number
from turbomace.md.component import finite, positive
from turbomace.relax.optimizers import _positive as optimizer_positive

VALIDATORS = [finite, positive, optimizer_positive, shared_number, constraint_number]


@pytest.mark.parametrize("validate", VALIDATORS)
def test_numeric_scalars_remain_convertible(validate):
    result = validate("x", "2.5")
    assert type(result) is float and result == 2.5


@pytest.mark.parametrize("validate", VALIDATORS)
def test_scalar_conversion_errors_keep_the_public_message(validate):
    with pytest.raises(ValueError) as exc:
        validate("x", None)
    assert str(exc.value) == "x must be a number, got None"


def test_boolean_and_lower_bound_policies_remain_distinct():
    assert finite("x", True) == positive("x", True) == 1.0
    for validate in (optimizer_positive, shared_number, constraint_number):
        with pytest.raises(ValueError):
            validate("x", True)
    assert optimizer_positive("x", 0, minimum=0) == 0.0
    with pytest.raises(ValueError, match="must be positive"):
        shared_number("x", 0, minimum=0)
    assert shared_number("x", 0, positive=False, minimum=0) == 0.0
    assert finite("x", -2) == constraint_number("x", -2) == -2.0
    assert type(optimizer_positive("x", "2", integer=True)) is int
    assert type(shared_number("x", "2", integer=True)) is int


@pytest.mark.parametrize("validate", VALIDATORS)
def test_nonfinite_values_remain_invalid(validate):
    with pytest.raises(ValueError, match="finite"):
        validate("x", float("inf"))
