from services.addition.domain import add_operands
import pytest


def test_add_simple():
    assert add_operands([1, 2, 3]) == 6


def test_add_floats():
    res = add_operands([1.5, 2.25])
    assert abs(res - 3.75) < 1e-9


def test_add_empty_raises():
    with pytest.raises(ValueError):
        add_operands([])


def test_add_non_numeric_raises():
    with pytest.raises(ValueError):
        add_operands([1, 'a', 3])
