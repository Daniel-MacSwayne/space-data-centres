"""Fleet: many identical spacecraft, with learning curves on cost.

Wright's law: the n-th unit costs first-unit cost × n^b, with b = log2(rate).
A rate of 0.85 means each doubling of the number built cuts unit cost by 15 %.
"""
import numpy as np

from .core import safe_divide


def _learning_sum(m, b):
    """Sum of k^b for k = 1 … m (Euler–Maclaurin; exact at m = 1)."""
    m = np.maximum(m, 1)
    integral = (m ** (b + 1) - 1) / (b + 1)
    return integral + (1 + m ** b) / 2 + b * (m ** (b - 1) - 1) / 12


def average_learning_factor(count, rate, floor=0.0):
    """Mean unit cost / first-unit cost over units 1 … count.

    Unit k costs k^b of the first (b = log2 rate) but never less than `floor`.
    Units after k* = floor^(1/b) all cost `floor`.
    """
    count = np.maximum(np.asarray(count, dtype=float), 1)
    b = np.asarray(np.log2(rate), dtype=float)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        k_floor = np.where((b < 0) & (floor > 0), np.asarray(floor, float) ** (1 / b), np.inf)
    learning_units = np.minimum(count, np.maximum(k_floor, 1))
    total = _learning_sum(learning_units, b) + floor * np.maximum(count - learning_units, 0)
    return total / count


def launches_needed(fleet_size, spacecraft_per_launch):
    """Whole launches for the fleet (the last may be part-empty)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.ceil(safe_divide(fleet_size, spacecraft_per_launch))


def cumulative_learning(count, rate, floor=0.0):
    """Σ unit cost factors for the first `count` units (fractional counts allowed).

    Below one unit the factor is 1, so cost is linear in the count."""
    count = np.asarray(count, dtype=float)
    whole = np.maximum(count, 1)
    return np.where(count < 1, count, whole * average_learning_factor(whole, rate, floor))
