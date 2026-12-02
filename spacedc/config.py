"""Load parameters from config/parameters.yaml and draw Monte Carlo samples.

A parameter is a YAML mapping with either `value` (fixed) or `range` (sampled).
Sampled parameters have a distribution:
  uniform (default)  range: [min, max], scale: lin (uniform) or log (log-uniform)
  normal             range: [mean, standard deviation]
Optional: `bounds: [min, max]` clips samples; `integer: true` rounds them.
Every other mapping is a group. Sampled parameters
become nested attribute groups, e.g. params.spacecraft.solar.area.
"""
import copy
import zlib
from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / 'config' / 'parameters.yaml'


class Group:
    """Attribute access to a group of parameters (or sub-groups)."""

    def __init__(self, **items):
        self.__dict__.update(items)

    def __repr__(self):
        return f'Group({", ".join(self.__dict__)})'

    def select(self, index):
        """The same tree for one sample (arrays become length 1)."""
        out = Group()
        for key, value in self.__dict__.items():
            if isinstance(value, Group):
                value = value.select(index)
            elif key == 'flat':
                value = {k: (v[index:index + 1] if isinstance(v, np.ndarray) else v)
                         for k, v in value.items()}
            elif isinstance(value, np.ndarray):
                value = value[index:index + 1]
            setattr(out, key, value)
        out.n = 1
        return out


def load_config(path=None):
    """Read the YAML config as a nested dict, with numbers as floats.

    (PyYAML reads 1.0e6 as text because YAML 1.1 wants 1.0e+6; we accept both.)
    """
    with open(path or DEFAULT_CONFIG, encoding='utf-8') as f:
        return to_numbers(yaml.safe_load(f))


def to_numbers(node):
    for name, spec in parameter_specs(node):
        if 'value' in spec:
            spec['value'] = float(spec['value'])
        if 'range' in spec:
            spec['range'] = [float(x) for x in spec['range']]
        if 'bounds' in spec:
            spec['bounds'] = [float(x) for x in spec['bounds']]
    return node


def is_parameter(node):
    return isinstance(node, dict) and ('value' in node or 'range' in node)


def parameter_specs(config, prefix=''):
    """Yield (dotted name, spec) for every parameter, in file order."""
    for key, node in config.items():
        if is_parameter(node):
            yield prefix + key, node
        elif isinstance(node, dict):
            yield from parameter_specs(node, f'{prefix}{key}.')


def apply_overrides(config, overrides):
    """Return a copy of the config with some parameters replaced.

    overrides: {'spacecraft.solar.area': {'range': [500, 5000], 'scale': 'log'}}
               or {'spacecraft.reliability.mean_satellite_lifetime': {'value': 5}}
    """
    config = copy.deepcopy(config)
    for name, spec in (overrides or {}).items():
        node = config
        for key in name.split('.'):
            node = node[key]
        for key in ('value', 'range', 'scale', 'distribution', 'bounds'):
            node.pop(key, None)
        node.update(spec)
    return to_numbers(config)


def validate(spec, name):
    if 'value' in spec:
        return
    distribution = spec.get('distribution', 'uniform')
    if distribution not in ('uniform', 'normal'):
        raise ValueError(f'{name}: distribution must be uniform or normal')
    if distribution == 'normal':
        if spec['range'][1] < 0:
            raise ValueError(f'{name}: standard deviation must be ≥ 0')
        return
    lo, hi = spec['range']
    scale = spec.get('scale', 'lin')
    if scale not in ('lin', 'log'):
        raise ValueError(f'{name}: scale must be lin or log')
    if lo > hi:
        raise ValueError(f'{name}: min is above max')
    if scale == 'log' and lo <= 0:
        raise ValueError(f'{name}: log scale needs min > 0')


def uniforms(name, seed, n):
    """n uniform numbers for one parameter, from its own random stream.

    Each parameter's stream depends only on the seed and its name, so fixing,
    changing or adding another parameter never changes this one's samples.
    """
    return stream(name, seed).random(n)


def stream(name, seed):
    """The random number generator for one parameter."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def draw(spec, name, seed, n):
    """Fixed value, or n samples: uniform in x (lin), uniform in log x (log),
    or normal with the given mean and standard deviation."""
    if 'value' in spec:
        return float(spec['value'])
    a, b = (float(x) for x in spec['range'])
    if spec.get('distribution', 'uniform') == 'normal':
        x = a + b * stream(name, seed).standard_normal(n)
    elif spec.get('scale', 'lin') == 'log':
        x = np.exp(np.log(a) + uniforms(name, seed, n) * (np.log(b) - np.log(a)))
    else:
        x = a + uniforms(name, seed, n) * (b - a)
    if 'bounds' in spec:
        x = np.clip(x, *spec['bounds'])
    return np.round(x) if spec.get('integer') else x


def sample_parameters(config=None, n=None, seed=None, overrides=None):
    """Sample every parameter. Returns a nested Group with attribute `n`."""
    config = apply_overrides(config or load_config(), overrides)
    sim = config.get('simulation', {})
    n = int(n or sim.get('samples', {}).get('value', 10000))
    seed = int(seed if seed is not None else sim.get('seed', {}).get('value', 0))

    flat = {}
    for name, spec in parameter_specs(config):
        if name.startswith('simulation.'):
            continue
        validate(spec, name)
        flat[name] = draw(spec, name, seed, n)
    return build_tree(flat, n, seed)


def build_tree(flat, n, seed=0):
    """Nested Group from {'spacecraft.solar.area': values, ...}."""
    root = Group()
    for name, value in flat.items():
        group = root
        *path, leaf = name.split('.')
        for key in path:
            if not hasattr(group, key):
                setattr(group, key, Group())
            group = getattr(group, key)
        setattr(group, leaf, value)
    root.n, root.seed, root.flat = n, seed, dict(flat)
    return root
