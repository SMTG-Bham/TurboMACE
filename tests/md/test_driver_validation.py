"""Shared scalar conversion must not homogenize distinct public argument policies."""

import pytest

from turbomace.constraints.base import _number as constraint_number
from turbomace.md.component import finite, positive
from turbomace.relax.optimizers import _positive as optimizer_positive
from turbomace.search.base import number as search_number


@pytest.mark.parametrize("validate", [finite, positive, optimizer_positive, search_number, constraint_number])
@pytest.mark.parametrize("value", ["2.5", 2.5])
def test_numeric_scalars_remain_convertible(validate, value):
    result = validate("x", value)
    assert type(result) is float and result == 2.5


@pytest.mark.parametrize("validate", [finite, positive, optimizer_positive, search_number, constraint_number])
@pytest.mark.parametrize("value", [None, "bad"])
def test_scalar_conversion_errors_keep_the_public_message(validate, value):
    with pytest.raises(ValueError) as exc:
        validate("x", value)
    assert str(exc.value) == f"x must be a number, got {value!r}"


def test_boolean_and_lower_bound_policies_remain_distinct():
    assert finite("x", True) == positive("x", True) == 1.0
    for validate in (optimizer_positive, search_number, constraint_number):
        with pytest.raises(ValueError):
            validate("x", True)
    assert optimizer_positive("x", 0, minimum=0) == 0.0
    with pytest.raises(ValueError, match="must be positive"):
        search_number("x", 0, minimum=0)
    assert search_number("x", 0, positive=False, minimum=0) == 0.0
    assert finite("x", -2) == constraint_number("x", -2) == -2.0
    assert type(optimizer_positive("x", "2", integer=True)) is int
    assert type(search_number("x", "2", integer=True)) is int


@pytest.mark.parametrize("validate", [finite, positive, optimizer_positive, search_number, constraint_number])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_values_remain_invalid(validate, value):
    with pytest.raises(ValueError, match="finite"):
        validate("x", value)
