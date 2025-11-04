from typing import Iterable, Union, List


Number = Union[int, float]


def add_operands(operands: Iterable[Number]) -> Number:
    """Add a list/iterable of numbers and return the numeric result.

    Raises ValueError for empty input or non-numeric values.
    """
    ops = list(operands)
    if not ops:
        raise ValueError("operands must be a non-empty list")

    total: Number = 0
    for i, v in enumerate(ops):
        if not isinstance(v, (int, float)):
            # allow numeric strings? no — be strict here
            raise ValueError(f"operand at index {i} is not numeric: {v!r}")
        total += v
    return total
