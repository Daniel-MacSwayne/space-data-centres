"""The functions the website calls (through Pyodide).

The latest run is kept in memory; plots then ask for the data they need.
Everything returned is plain Python (dicts, lists, floats) so it converts
cleanly to JavaScript.
"""
import numpy as np

from . import metrics
from .config import build_tree, load_config, parameter_specs
from .history import GROUPS as SERIES_GROUPS
from .results import GROUP_LABELS
from .simulation import run, simulate

STATE = {'config': None, 'results': None}
TARGET = 'finance.space.cost_per_gpu_hour'


def _list(a):
    return np.asarray(a, dtype=float).tolist()


def catalogue(config_text=None):
    """Everything the interface needs to build itself."""
    import yaml
    from .config import to_numbers
    config = to_numbers(yaml.safe_load(config_text)) if config_text else load_config()
    STATE['config'] = config
    r = run(config, n=8, seed=0)
    groups = {}
    for name in r.variables:
        parts = name.split('.')
        for i in range(1, len(parts)):
            path = '.'.join(parts[:i])
            groups.setdefault(path, r.group_label(path))
    return {
        'parameters': [dict(name=name, **spec) for name, spec in parameter_specs(config)],
        'variables': [dict(name=name, label=v['label'], unit=v['unit'],
                           description=v['description'], input=v['input'],
                           basis=v.get('basis', 'intensive'),
                           normalisable=metrics.can_normalise(v))
                      for name, v in r.variables.items()],
        'groups': groups,
        'normalisers': {k: {'label': v[0], 'unit': v[1]} for k, v in metrics.NORMALISERS.items()},
        # Every monthly series the simulation records, for plots over time
        'series': {name: {'label': r.history.meta(name)['label'], 'unit': r.history.meta(name)['unit'],
                          'description': r.history.meta(name).get('description', ''),
                          'normalisable': r.history.meta(name).get('basis') != 'intensive'}
                   for name in r.history.names},
        'series_groups': SERIES_GROUPS,
        'target': TARGET,
    }


def simulate_run(overrides, n, seed):
    """Run with the interface's settings. Returns a short status."""
    r = run(STATE['config'], n=int(n), seed=int(seed), overrides=overrides)
    STATE['results'] = r
    return {'n': r.n, 'valid': int(r.valid.sum()), 'months': len(r.history.months)}


def points(axes):
    """Scatter data. axes: {'x': {'name':..., 'per':...}, 'y': ..., ...}.
    Returns values for valid samples only, with their sample indices."""
    r = STATE['results']
    keep = r.valid.copy()
    out = {}
    for axis, spec in axes.items():
        values, label, unit = metrics.normalise(r, spec['name'], spec.get('per', 'none'))
        values = np.broadcast_to(values, (r.n,))
        keep &= np.isfinite(values)
        if spec.get('log'):
            keep &= values > 0
        out[axis] = {'values': values, 'label': label, 'unit': unit}
    index = np.flatnonzero(keep)
    for axis in out:
        out[axis]['values'] = _list(out[axis]['values'][index])
    return {'index': index.tolist(), 'axes': out, 'n': r.n}


def fan(series, per='none', yearly=False):
    f = STATE['results'].fan(series, per, yearly=bool(yearly))
    return {'quantiles': f['quantiles'], 'bands': [_list(b) for b in f['bands']],
            'time': _list(f['time'] / (1 if yearly else 12)),
            'label': f['label'], 'unit': f['unit']}


def histogram(name, per='none'):
    r = STATE['results']
    values, label, unit = metrics.normalise(r, name, per)
    values = np.broadcast_to(values, (r.n,))[r.valid]
    values = values[np.isfinite(values)]
    return {'values': _list(values), 'label': label, 'unit': unit, 'n': int(r.valid.sum())}


def sample(index):
    """Every variable for one sample, plus its monthly path."""
    r = STATE['results']
    index = int(index)
    values = {name: float(np.asarray(v['value'])[index]) for name, v in r.variables.items()}
    path = {name: _list(r.history.column(name, index)) for name in r.history.names}
    return {'values': values, 'path': path, 'months': _list(r.history.months / 12)}


def sensitivity(index, step=0.1):
    """% change in the target when each input moves by ±step on its own.

    All cases run as one vectorised simulation: row 0 is the sample itself,
    then a −step and a +step row for every input.
    """
    r = STATE['results']
    index = int(index)
    base = {k: float(np.broadcast_to(v, (r.n,))[index]) for k, v in r.params.flat.items()}
    names = [k for k, v in base.items() if v != 0]
    rows = 1 + 2 * len(names)
    flat = {k: np.full(rows, v) for k, v in base.items()}
    # Moves are clipped to each parameter's physical bounds (e.g. a learning
    # rate cannot go above 1), so a side can be smaller than ±step, or zero.
    bounds = {name: spec.get('bounds', [-np.inf, np.inf])
              for name, spec in parameter_specs(r.config)}
    for i, name in enumerate(names):
        lo, hi = bounds.get(name, [-np.inf, np.inf])
        flat[name][1 + 2 * i] = np.clip(base[name] * (1 - step), lo, hi)
        flat[name][2 + 2 * i] = np.clip(base[name] * (1 + step), lo, hi)
    out = simulate(build_tree(flat, rows), r.config, record=False)
    target = out.value(TARGET)
    if not np.isfinite(target[0]):
        return []
    change = (target / target[0] - 1) * 100
    result = [{'name': name, 'down': float(change[1 + 2 * i]), 'up': float(change[2 + 2 * i])}
              for i, name in enumerate(names)]
    size = lambda d: max(abs(d['down']) if np.isfinite(d['down']) else 1e9,   # noqa: E731
                         abs(d['up']) if np.isfinite(d['up']) else 1e9)
    result = [d for d in result if size(d) > 0.05]
    return sorted(result, key=size, reverse=True)


def cheapest():
    """Index of the sample with the lowest target among valid samples."""
    r = STATE['results']
    t = np.where(r.valid, r.value(TARGET), np.inf)
    return int(np.argmin(t)) if np.isfinite(t.min()) else -1


def drivers():
    """Global sensitivity: share of the spread in log(target) explained by
    each sampled input (log-linear least squares over valid samples)."""
    r = STATE['results']
    y = r.value(TARGET)
    ok = r.valid & (y > 0)
    sampled = [k for k, v in r.params.flat.items() if np.ndim(v) and np.ptp(v) > 0]
    if ok.sum() < len(sampled) + 10:
        return {'r2': None, 'drivers': []}
    X = np.column_stack([np.log(np.asarray(r.params.flat[k])[ok]) for k in sampled])
    ly = np.log(y[ok])
    A = np.column_stack([np.ones(len(ly)), X])
    coef = np.linalg.lstsq(A, ly, rcond=None)[0]
    fit = A @ coef
    r2 = 1 - np.var(ly - fit) / np.var(ly)
    share = coef[1:] ** 2 * X.var(0) / ly.var()
    lo, hi = X.min(0), X.max(0)
    out = [{'name': k, 'share': float(s), 'elasticity': float(b),
            'range_factor': float(np.exp(b * (h - l)))}
           for k, s, b, l, h in zip(sampled, share, coef[1:], lo, hi)]
    return {'r2': float(r2), 'drivers': sorted(out, key=lambda d: -d['share'])}


def views(text=None):
    """Preset views from config/views.yaml."""
    import yaml
    if text is None:
        from .config import DEFAULT_CONFIG
        text = (DEFAULT_CONFIG.parent / 'views.yaml').read_text(encoding='utf-8')
    return yaml.safe_load(text)


def export_csv(axes):
    """CSV of the plotted points: sample index, plotted values, then every input."""
    r = STATE['results']
    pts = points(axes)
    idx = np.asarray(pts['index'], dtype=int)
    columns = [('sample', idx)]
    for axis, data in pts['axes'].items():
        heading = f"{data['label']} ({data['unit']})" if data['unit'] else data['label']
        columns.append((heading, np.asarray(data['values'])))
    for name, value in r.params.flat.items():
        columns.append((name, np.broadcast_to(value, (r.n,))[idx]))
    lines = [','.join(f'"{h}"' for h, _ in columns)]
    for row in zip(*(c for _, c in columns)):
        lines.append(','.join(repr(float(x)) if i else str(int(x)) for i, x in enumerate(row)))
    return '\n'.join(lines)
