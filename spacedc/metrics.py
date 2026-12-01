"""Normalising any result: fleet total, or per spacecraft, kg, $, GW, launch ...

Every result has a basis:
  spacecraft  value for one (average) spacecraft; fleet total = value × fleet size
  fleet       already a fleet total (e.g. number of launches)
  rack        a property of one rack (not normalised)
  intensive   a rate, ratio or price; the same however it is counted, so it is
              never normalised
'None' (the default) gives the fleet total. Other normalisers divide the fleet
total by a fleet-total quantity, e.g. capital cost per kg = fleet capital /
fleet mass.
"""
import numpy as np

from .core import safe_divide


def _fleet(r, name):
    """Fleet total of a per-spacecraft result (fleet actually built)."""
    return r.value(name) * r.value('deployment.built')


# key: (label, unit, function of Results -> fleet-total divisor)
NORMALISERS = {
    'none': ('Fleet Total', '', lambda r: 1.0),
    'spacecraft': ('per Spacecraft', '', lambda r: r.value('deployment.built')),
    'kg': ('per kg of Spacecraft', 'kg', lambda r: _fleet(r, 'spacecraft.totals.mass')),
    'capital': ('per $ of Capital', '$', lambda r: _fleet(r, 'capital.space.total')),
    'GW': ('per GW of Compute', 'GW', lambda r: _fleet(r, 'spacecraft.compute.power') / 1e9),
    'launch': ('per Launch', 'launch', lambda r: r.value('deployment.launches')),
    'rack': ('per Rack', 'rack', lambda r: _fleet(r, 'spacecraft.compute.racks')),
    'GPU': ('per GPU', 'GPU', lambda r: _fleet(r, 'spacecraft.compute.gpus')),
    'GPU_hour': ('per GPU-hour Sold', 'GPU-h', lambda r: r.value('finance.space.gpu_hours')),
    'solar_m2': ('per m² of Solar Panel', 'm²', lambda r: _fleet(r, 'spacecraft.solar.area')),
}


def divide_units(unit, per_unit):
    """'$' per 'kg' -> '$/kg'; '' per 'GW' -> '/GW'."""
    if not per_unit:
        return unit
    return f'{unit}/{per_unit}' if unit else f'/{per_unit}'


def fleet_total(results, values, basis):
    if basis == 'spacecraft':
        return values * results.value('deployment.built')
    return values


def _apply(results, values, meta, per):
    basis = meta.get('basis', 'intensive')
    if basis not in ('spacecraft', 'fleet') or per not in NORMALISERS:
        return values, meta['label'], meta['unit']
    total = fleet_total(results, values, basis)
    per_label, per_unit, divisor = NORMALISERS[per]
    if per == 'none':                      # 'Fleet …' labels already say so
        label = meta['label'] if meta['label'].startswith('Fleet') else f"{meta['label']}, Fleet Total"
    else:
        label = f"{meta['label']} {per_label}"
    return safe_divide(total, divisor(results)), label, divide_units(meta['unit'], per_unit)


def normalise(results, name, per='none'):
    """Return (values, label, unit) for a result, normalised."""
    var = results.variables[name]
    return _apply(results, var['value'], var, per)


def normalise_series(results, series, per='none'):
    """Monthly series (months × samples), normalised per sample."""
    return _apply(results, results.history.series[series], results.history.meta(series), per)


def can_normalise(meta):
    return meta.get('basis', 'intensive') in ('spacecraft', 'fleet')
