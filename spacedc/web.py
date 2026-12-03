"""What the website calls (through Pyodide): the Explorer object.

The latest run is kept; plots then ask for the data they need. Everything
returned is plain Python (dicts, lists, floats) so it converts cleanly to
JavaScript.
"""
import gc

import numpy as np
import yaml

from .config import CONFIG_FOLDER, Config_, Inputs_
from .results import NORMALISERS, Normaliser_, Results_
from .simulation import History_, Simulation_


def To_List_(values):
    return np.asarray(values, dtype=float).tolist()


class Explorer_:
    TARGET = Results_.TARGET

    def __init__(self):
        self.Config = None
        self.Results = None

    # ---- Setting up ----

    def Catalogue_(self, config_text=None):
        """Everything the interface needs to build itself."""
        self.Config = Config_.From_Text_(config_text) if config_text else Config_.Load_()
        sample = Simulation_(self.Config.Sample_(n=8, seed=0)).Run_()
        folders = self.Folders_(sample)
        inputs = sorted(self.Config.Model_Parameters.values(), key=lambda p: self.Order_(folders[p.Name]))
        variables = [dict(name=p.Name, folder=folders[p.Name], **self.Describe_(sample.Variables[p.Name]))
                     for p in inputs]
        variables += [dict(name=name, folder=self.Result_Folder_(name), **self.Describe_(v))
                      for name, v in sample.Variables.items() if not v['input']]
        history = sample.History
        return {
            'parameters': [dict(name=p.Name, folder=folders[p.Name], **p.Spec) for p in inputs],
            'variables': variables,
            'groups': self.Folder_Labels_(sample, folders),
            'normalisers': {k: {'label': n.Label, 'unit': n.Unit} for k, n in NORMALISERS.items()},
            'series': {name: dict(label=m['label'], unit=m['unit'], description=m['description'],
                                  group=m['group'], normalisable=m['basis'] != 'intensive')
                       for name, m in history.Meta.items()},
            'series_groups': History_.GROUPS,
            'target': self.TARGET,
        }

    @staticmethod
    def Describe_(variable):
        """Name, unit and the normalisation chosen when it is picked: its own
        for a shortcut, per spacecraft for spacecraft properties, else none."""
        per = variable.get('per') or ('spacecraft' if variable['basis'] == 'spacecraft' else 'none')
        return dict(label=variable['label'], unit=variable['unit'], description=variable['description'],
                    input=variable['input'], basis=variable['basis'],
                    normalisable=Normaliser_.Applies_(variable), per=per)

    def Folders_(self, sample):
        """Website folder path of every input. Costs live with their component in
        the code but are shown under Economics (`website_folder` in the config)."""
        folders = {}
        for name, parameter in self.Config.Model_Parameters.items():
            folders[name] = name
            *groups, leaf = name.split('.')
            if 'website_folder' in parameter.Spec:
                folders[name] = f"{parameter.Spec['website_folder']}.{leaf}"
                continue
            for i in range(len(groups), 0, -1):       # a moved section takes its sub-sections along
                group = self.Config.Node_('.'.join(groups[:i]))
                if 'website_folder' in group:
                    folders[name] = '.'.join([group['website_folder'], *groups[i:], leaf])
                    break
        return folders

    def Result_Folder_(self, name):
        """Website folder path of a result: moved by the config's website.results
        (longest matching code path), e.g. Fleet.Finance.NPV -> Economics.Space.NPV.
        A moved section keeps each result's own name; a single moved result is
        given its full new path."""
        moves = self.Config.Tree['website'].get('results', {})
        for path in sorted(moves, key=len, reverse=True):
            if name == path:
                return moves[path]
            if name.startswith(path + '.'):
                return moves[path] + name[len(path):]
        return name

    def Order_(self, folder):
        order = self.Config.Tree['website']['order']
        return next((i for i, prefix in enumerate(order) if folder == prefix or folder.startswith(prefix + '.')),
                    len(order))

    def Folder_Labels_(self, sample, folders):
        """{folder path: label} for every folder on the website."""
        code = sample.Simulation.Folders_()
        labels = dict(code)
        for folder in [*folders.values(), *(self.Result_Folder_(n) for n in sample.Variables)]:
            parts = folder.split('.')[:-1]
            for i in range(1, len(parts) + 1):
                path = '.'.join(parts[:i])
                if path not in labels:
                    tail = '.'.join(parts[1:i])          # e.g. Economics.Operations -> Operations
                    labels[path] = code.get(tail) or path.split('.')[-1].replace('_', ' ')
        labels.update(self.Config.Tree['website']['labels'])
        return labels

    def Views_(self, text=None):
        """Preset views from config/views.yaml."""
        return yaml.safe_load(text if text is not None else (CONFIG_FOLDER / 'views.yaml').read_text(encoding='utf-8'))

    # ---- Running ----

    def Simulate_(self, overrides, n, seed):
        """Run with the interface's settings. Returns a short status."""
        self.Results = self.Sorted = None          # free the last run before the next
        gc.collect()
        inputs = self.Config.With_(overrides).Sample_(n=int(n), seed=int(seed))
        self.Results = Simulation_(inputs).Run_()
        self.Sorted = None
        return {'n': self.Results.N, 'valid': int(self.Results.Valid.sum()),
                'months': len(self.Results.History.Months)}

    # ---- Plot data ----

    def Points_(self, axes):
        """Scatter data. axes: {'x': {'name':..., 'per':..., 'log':...}, ...}.
        Values for valid samples only, with their sample indices."""
        r = self.Results
        keep = r.Valid.copy()
        found = {}
        for axis, spec in axes.items():
            values, label, unit = r.Normalised_(spec['name'], spec.get('per', 'none'))
            values = np.broadcast_to(values, (r.N,))
            keep &= np.isfinite(values)
            if spec.get('log'):
                keep &= values > 0
            found[axis] = {'values': values, 'label': label, 'unit': unit}
        index = np.flatnonzero(keep)
        for axis in found:
            found[axis]['values'] = To_List_(found[axis]['values'][index])
        return {'index': index.tolist(), 'axes': found, 'n': r.N}

    def Fan_(self, series, per='none', yearly=False):
        f = self.Results.Fan_(series, per, yearly=bool(yearly))
        return {'quantiles': f['quantiles'], 'bands': [To_List_(b) for b in f['bands']],
                'time': To_List_(f['time'] / (1 if yearly else 12)), 'label': f['label'], 'unit': f['unit']}

    def Histogram_(self, name, per='none'):
        r = self.Results
        values, label, unit = r.Normalised_(name, per)
        values = np.broadcast_to(values, (r.N,))[r.Valid]
        return {'values': To_List_(values[np.isfinite(values)]), 'label': label, 'unit': unit,
                'n': int(r.Valid.sum())}

    # ---- One sample ----

    def Sample_(self, index):
        """Every variable for one sample, plus its monthly path."""
        r, index = self.Results, int(index)
        h = r.History
        values = {name: float(r.Normalised_(name, v['per'])[0][index] if 'of' in v else v['value'][index])
                  for name, v in r.Variables.items()}
        return {'values': values,
                'path': {name: To_List_(series[:, index]) for name, series in h.Series.items()},
                'months': To_List_(h.Months / 12)}

    def Percentiles_(self, index):
        """Where one sample's results sit among all valid samples:
        {name: {'percentile': 0-100, 'p10': ..., 'p90': ...}} (shortcuts at
        their own normalisation, as Sample_ gives them)."""
        r, index = self.Results, int(index)
        if getattr(self, 'Sorted', None) is None or self.Sorted[0] is not r:
            self.Sorted = (r, {})
            for name, v in r.Variables.items():
                if v['input']:
                    continue
                values = r.Normalised_(name, v['per'])[0] if 'of' in v else v['value']
                values = np.broadcast_to(values, (r.N,))
                finite = np.sort(values[r.Valid & np.isfinite(values)])
                self.Sorted[1][name] = (values, finite)
        found = {}
        for name, (values, finite) in self.Sorted[1].items():
            x = values[index]
            if not len(finite) or not np.isfinite(x):
                continue
            below = np.searchsorted(finite, x, 'left')
            same = np.searchsorted(finite, x, 'right') - below
            found[name] = {'percentile': float(100 * (below + same / 2) / len(finite)),
                           'p10': float(np.percentile(finite, 10)), 'p90': float(np.percentile(finite, 90))}
        return found

    def Best_(self):
        """Index of the valid sample where space does best against the ground:
        the lowest cost per GPU-hour ratio, space / ground."""
        r = self.Results
        ratio = np.where(r.Valid, r.Value_('Comparison.Cost_Ratio'), np.inf)
        return int(np.argmin(ratio)) if np.isfinite(ratio.min()) else -1

    def Cheapest_(self):
        """Index of the valid sample with the lowest GPU-hour cost."""
        r = self.Results
        cost = np.where(r.Valid, r.Value_(self.TARGET), np.inf)
        return int(np.argmin(cost)) if np.isfinite(cost.min()) else -1

    def Sensitivity_(self, index, step=0.1):
        """% change in the GPU-hour cost when each input moves by ±step on its own.

        Every case runs in one vectorised simulation: row 0 is the sample
        itself, then a −step and a +step row for every input. Moves stop at
        each parameter's physical bounds (a learning rate cannot exceed 1)."""
        r, index = self.Results, int(index)
        base = {name: float(values[index]) for name, values in r.Inputs.Flat.items()}
        names = [name for name, value in base.items() if value != 0]
        rows = 1 + 2 * len(names)
        values = {name: np.full(rows, value) for name, value in base.items()}
        for i, name in enumerate(names):
            low, high = r.Config.Parameters[name].Bounds
            values[name][1 + 2 * i] = np.clip(base[name] * (1 - step), low, high)
            values[name][2 + 2 * i] = np.clip(base[name] * (1 + step), low, high)
        moved = Simulation_(Inputs_.From_Values_(r.Config, values, rows), Record=False).Run_()
        target = moved.Value_(self.TARGET)
        if not np.isfinite(target[0]):
            return []
        change = (target / target[0] - 1) * 100
        found = [{'name': name, 'down': float(change[1 + 2 * i]), 'up': float(change[2 + 2 * i])}
                 for i, name in enumerate(names)]
        size = lambda d: max(abs(d['down']) if np.isfinite(d['down']) else 1e9,   # noqa: E731
                             abs(d['up']) if np.isfinite(d['up']) else 1e9)
        return sorted([d for d in found if size(d) > 0.05], key=size, reverse=True)

    # ---- All samples ----

    def Drivers_(self):
        """Share of the spread in log(GPU-hour cost) explained by each sampled
        input (log-linear least squares over valid samples)."""
        r = self.Results
        y = r.Value_(self.TARGET)
        ok = r.Valid & (y > 0)
        sampled = [name for name, values in r.Inputs.Flat.items() if np.ptp(values) > 0]
        if ok.sum() < len(sampled) + 10:
            return {'r2': None, 'drivers': []}
        X = np.column_stack([np.log(r.Inputs.Flat[name][ok]) for name in sampled])
        log_y = np.log(y[ok])
        A = np.column_stack([np.ones(len(log_y)), X])
        coefficients = np.linalg.lstsq(A, log_y, rcond=None)[0]
        r2 = 1 - np.var(log_y - A @ coefficients) / np.var(log_y)
        share = coefficients[1:] ** 2 * X.var(0) / log_y.var()
        found = [{'name': name, 'share': float(s), 'elasticity': float(b),
                  'range_factor': float(np.exp(b * (high - low)))}
                 for name, s, b, low, high in zip(sampled, share, coefficients[1:], X.min(0), X.max(0))]
        return {'r2': float(r2), 'drivers': sorted(found, key=lambda d: -d['share'])}

    def Export_CSV_(self, axes):
        """CSV of the plotted points: sample index, plotted values, then every input."""
        r = self.Results
        points = self.Points_(axes)
        index = np.asarray(points['index'], dtype=int)
        columns = [('sample', index)]
        for data in points['axes'].values():
            heading = f"{data['label']} ({data['unit']})" if data['unit'] else data['label']
            columns.append((heading, np.asarray(data['values'])))
        for name, values in r.Inputs.Flat.items():
            columns.append((name, values[index]))
        lines = [','.join(f'"{heading}"' for heading, _ in columns)]
        for row in zip(*(column for _, column in columns)):
            lines.append(','.join(repr(float(x)) if i else str(int(x)) for i, x in enumerate(row)))
        return '\n'.join(lines)


Explorer = Explorer_()
