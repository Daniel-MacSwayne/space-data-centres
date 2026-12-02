"""The config file, its parameters, and the Monte Carlo samples drawn from it.

config/parameters.yaml mirrors the model's class tree: Spacecraft:
Solar_Panels: Area: is the input Spacecraft.Solar_Panels.Area. Capitalised
keys are model names; lowercase keys are metadata.

A parameter has `value` (fixed) or `range` (sampled):
  uniform (default)  range: [min, max], scale: lin (uniform) or log (log-uniform)
  normal             distribution: normal, range: [mean, standard deviation]
Optional: `bounds: [min, max]` clips samples; `integer: true` rounds them.
"""
import copy
import zlib
from pathlib import Path

import numpy as np
import yaml

CONFIG_FOLDER = Path(__file__).resolve().parent.parent / 'config'
SPEC_KEYS = ('value', 'range', 'scale', 'distribution', 'bounds')


class Parameter_:
    """One input: fixed, or drawn afresh for every Monte Carlo sample."""

    def __init__(self, Name, Spec):
        self.Name, self.Spec = Name, Spec
        for key in ('value',):
            if key in Spec:
                Spec[key] = float(Spec[key])
        for key in ('range', 'bounds'):
            if key in Spec:
                Spec[key] = [float(x) for x in Spec[key]]

    @staticmethod
    def Is_(node):
        return isinstance(node, dict) and ('value' in node or 'range' in node)

    @property
    def Meta(self):
        s = self.Spec
        return {'label': s['label'], 'unit': s.get('unit', ''), 'description': s.get('description', ''),
                'basis': s.get('basis', 'intensive'), 'input': True}

    @property
    def Bounds(self):
        return self.Spec.get('bounds', [-np.inf, np.inf])

    def Check_(self):
        s = self.Spec
        if 'value' in s:
            return
        distribution = s.get('distribution', 'uniform')
        if distribution not in ('uniform', 'normal'):
            raise ValueError(f'{self.Name}: distribution must be uniform or normal')
        if distribution == 'normal':
            if s['range'][1] < 0:
                raise ValueError(f'{self.Name}: standard deviation must be ≥ 0')
            return
        low, high = s['range']
        scale = s.get('scale', 'lin')
        if scale not in ('lin', 'log'):
            raise ValueError(f'{self.Name}: scale must be lin or log')
        if low > high:
            raise ValueError(f'{self.Name}: min is above max')
        if scale == 'log' and low <= 0:
            raise ValueError(f'{self.Name}: log scale needs min > 0')

    def Draw_(self, n, seed):
        """n values. Each parameter has its own random stream (from the seed
        and its name), so changing one parameter never changes another's."""
        s = self.Spec
        if 'value' in s:
            return np.full(n, s['value'])
        self.Check_()
        a, b = s['range']
        stream = np.random.default_rng([seed, zlib.crc32(self.Name.encode())])
        if s.get('distribution', 'uniform') == 'normal':
            x = a + b * stream.standard_normal(n)
        elif s.get('scale', 'lin') == 'log':
            x = np.exp(np.log(a) + stream.random(n) * (np.log(b) - np.log(a)))
        else:
            x = a + stream.random(n) * (b - a)
        x = np.clip(x, *self.Bounds)
        return np.round(x) if s.get('integer') else x


class Config_:
    """The parsed config file."""

    def __init__(self, Tree):
        self.Tree = Tree
        self.Parameters = {name: Parameter_(name, spec) for name, spec in self.Specs_(Tree)}

    @classmethod
    def Load_(cls, path=None):
        return cls.From_Text_(Path(path or CONFIG_FOLDER / 'parameters.yaml').read_text(encoding='utf-8'))

    @classmethod
    def From_Text_(cls, text):
        return cls(yaml.safe_load(text))

    @classmethod
    def Specs_(cls, node, prefix=''):
        """(dotted name, spec) for every parameter, in file order."""
        for key, child in node.items():
            if Parameter_.Is_(child):
                yield prefix + key, child
            elif isinstance(child, dict) and key[:1].isupper():
                yield from cls.Specs_(child, f'{prefix}{key}.')

    def Node_(self, path):
        """The config section at a dotted path ({} if there is none)."""
        node = self.Tree
        for key in path.split('.') if path else []:
            node = node.get(key, {}) if isinstance(node, dict) else {}
        return node

    def With_(self, overrides):
        """A copy with some parameters replaced, e.g.
        {'Spacecraft.Solar_Panels.Area': {'range': [500, 5000], 'scale': 'log'}}."""
        changed = Config_(copy.deepcopy(self.Tree))
        for name, spec in (overrides or {}).items():
            node = changed.Node_(name)
            for key in SPEC_KEYS:
                node.pop(key, None)
            node.update(spec)
        return Config_(changed.Tree)        # re-read the changed parameters

    @property
    def Duration_Months(self):
        return int(round(self.Tree['Simulation']['Duration']['value'] * 12))

    @property
    def Samples(self):
        return int(self.Tree['Simulation']['Samples']['value'])

    @property
    def Seed(self):
        return int(self.Tree['Simulation']['Seed']['value'])

    @property
    def Model_Parameters(self):
        """Every parameter the model samples (the Simulation settings are not)."""
        return {k: p for k, p in self.Parameters.items() if not k.startswith('Simulation.')}

    def Sample_(self, n=None, seed=None):
        """Draw every parameter: the Inputs_ tree for n samples."""
        n = int(n or self.Samples)
        seed = int(self.Seed if seed is None else seed)
        values = {name: p.Draw_(n, seed) for name, p in self.Model_Parameters.items()}
        return Inputs_.From_Values_(self, values, n, seed)


class Inputs_:
    """Sampled input values for one section of the config (and its
    sub-sections as attributes), e.g. Inputs.Spacecraft.Solar_Panels."""

    def __init__(self, Config, Path=''):
        self.Config, self.Path = Config, Path
        self.Label = Config.Node_(Path).get('label', '')
        self.Values, self.Parameters = {}, {}

    @classmethod
    def From_Values_(cls, config, values, n, seed=0):
        """The tree from {dotted name: array of n values}."""
        root = cls(config)
        root.N, root.Seed, root.Flat = n, seed, dict(values)
        for name, value in values.items():
            node, path = root, ''
            *groups, leaf = name.split('.')
            for key in groups:
                path = f'{path}.{key}' if path else key
                if not hasattr(node, key):
                    setattr(node, key, cls(config, path))
                node = getattr(node, key)
            node.Values[leaf] = np.broadcast_to(np.asarray(value, float), (n,)).copy()
            node.Parameters[leaf] = config.Parameters[name]
        return root

    def Select_(self, index):
        """The same inputs for one sample."""
        return Inputs_.From_Values_(self.Config, {k: v[index:index + 1] for k, v in self.Flat.items()},
                                    1, self.Seed)

    def __getattr__(self, name):
        # A section with no sampled parameters (e.g. only output components)
        if name[:1].isupper():
            empty = Inputs_(self.Config, f'{self.Path}.{name}' if self.Path else name)
            setattr(self, name, empty)
            return empty
        raise AttributeError(name)
