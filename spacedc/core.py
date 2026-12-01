"""Shared helpers: labelled output fields and flattening results to names."""
from dataclasses import dataclass, field, fields, is_dataclass

import numpy as np

HOURS_PER_YEAR = 8760.0
HOURS_PER_MONTH = HOURS_PER_YEAR / 12
T_CELSIUS_TO_KELVIN = 273.15
SIGMA_SB = 5.670374419e-8          # Stefan-Boltzmann constant, W m^-2 K^-4


def out(label, unit='', description=''):
    """A dataclass field that carries its label, unit and description, so
    every result can be shown in the interface without a separate table."""
    return field(metadata={'label': label, 'unit': unit,
                           'description': description})


def result(cls):
    """Decorator for result dataclasses (keeps component code short)."""
    return dataclass(cls)


def flatten(obj, prefix=''):
    """Flatten nested result dataclasses into {'a.b.c': (value, meta)}."""
    items = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        name = f'{prefix}{f.name}'
        if is_dataclass(value):
            items.update(flatten(value, name + '.'))
        elif f.metadata:
            items[name] = (value, dict(f.metadata))
    return items


def safe_divide(a, b):
    """a / b, giving inf or NaN instead of warnings for faulty samples."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.divide(a, b)
