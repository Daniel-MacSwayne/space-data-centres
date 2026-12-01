"""Normalising any result: per spacecraft, per kg, per $, per GW, per launch ...

Every result is stored per spacecraft. A normaliser divides it by another
per-spacecraft quantity, e.g. capital cost per kg = capital cost / mass.
"""
import numpy as np

from .core import safe_divide

# key: (label, unit, function of Results -> per-spacecraft divisor)
NORMALISERS = {
    'spacecraft': ('per spacecraft', '', lambda r: 1.0),
    'kg': ('per kg of spacecraft', 'kg', lambda r: r.value('spacecraft.totals.mass')),
    'capital': ('per $ of capital cost', '$', lambda r: r.value('capital.space.total')),
    'GW': ('per GW of compute', 'GW', lambda r: r.value('spacecraft.compute.power') / 1e9),
    'launch': ('per launch', 'launch',
               lambda r: safe_divide(1.0, r.value('launch.spacecraft_per_launch'))),
    'rack': ('per rack', 'rack', lambda r: r.value('spacecraft.compute.racks')),
    'GPU': ('per GPU', 'GPU', lambda r: r.value('spacecraft.compute.gpus')),
    'GPU_hour': ('per GPU-hour sold', 'GPU-h', lambda r: r.value('finance.space.gpu_hours')),
    'solar_m2': ('per m² of solar panel', 'm²', lambda r: r.value('spacecraft.solar.area')),
}


def divide_units(unit, per_unit):
    """'$' per 'kg' -> '$/kg'; '' per 'GW' -> '/GW'."""
    if not per_unit:
        return unit
    if not unit:
        return f'/{per_unit}'
    if '/' in unit:
        return f'{unit}/{per_unit}'
    return f'{unit}/{per_unit}'


def normalise(results, name, per='spacecraft'):
    """Return (values, label, unit) for a result divided by a normaliser."""
    var = results.variables[name]
    per_label, per_unit, divisor = NORMALISERS[per]
    values = safe_divide(var['value'], divisor(results))
    label = var['label'] if per == 'spacecraft' else f"{var['label']} {per_label}"
    return values, label, divide_units(var['unit'], per_unit)


def normalise_series(results, series, per='spacecraft'):
    """Monthly series (months × samples) divided per sample."""
    per_label, per_unit, divisor = NORMALISERS[per]
    values = safe_divide(results.history.series[series], np.asarray(divisor(results)))
    meta = results.history.meta(series)
    label = meta['label'] if per == 'spacecraft' else f"{meta['label']} {per_label}"
    return values, label, divide_units(meta['unit'], per_unit)
