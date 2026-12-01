"""Fleet: many identical spacecraft, with learning curves on cost.

Wright's law: the n-th unit costs first-unit cost × n^b, with b = log2(rate).
A rate of 0.85 means each doubling of the number built cuts unit cost by 15 %.
"""
import numpy as np

from .core import safe_divide


def average_learning_factor(count, rate):
    """Mean of n^b over units n = 1 … count (1 for a single unit or rate 1).

    Euler–Maclaurin approximation of the sum, exact at count = 1 and accurate
    to well under 0.1 % for the rates used here.
    """
    count = np.maximum(np.asarray(count, dtype=float), 1)
    b = np.log2(rate)
    integral = (count ** (b + 1) - 1) / (b + 1)
    total = integral + (1 + count ** b) / 2 + b * (count ** (b - 1) - 1) / 12
    return total / count


def launches_needed(fleet_size, spacecraft_per_launch):
    """Whole launches for the fleet (the last may be part-empty)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.ceil(safe_divide(fleet_size, spacecraft_per_launch))
