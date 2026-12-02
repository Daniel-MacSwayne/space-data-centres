"""Results of one simulation run, flattened to named, labelled variables."""
import numpy as np

from . import metrics
from .config import parameter_specs
from .core import flatten

# Labels for result groups (input groups take their labels from the config)
GROUP_LABELS = {
    'spacecraft.totals': 'Totals',
    'spacecraft.end_of_life': 'End of life',
    'capital': 'Spacecraft and launch cost',
    'costs': 'Fleet costs',
    'costs.space': 'Space',
    'costs.ground': 'Ground',
    'steady_state': 'Steady state',
    'capital.space': 'Space',
    'capital.ground': 'Ground',
    'finance': 'Lifetime finance',
    'finance.space': 'Space',
    'finance.ground': 'Ground',
    'finance.comparison': 'Space vs ground',
    'breakdown': 'GPU-hour cost breakdown',
    'breakdown.space': 'Space',
    'breakdown.ground': 'Ground',
}


class Results:
    def __init__(self, params, config, spacecraft, launch, deployment, end_of_life, capital,
                 finance, breakdown, history, costs=None, steady_state=None):
        self.params, self.config = params, config
        self.spacecraft, self.launch, self.capital = spacecraft, launch, capital
        self.deployment = deployment
        self.end_of_life = end_of_life
        self.costs, self.steady_state = costs, steady_state
        self.finance, self.breakdown, self.history = finance, breakdown, history
        self._variables = None

    @property
    def n(self):
        return self.params.n

    # ---- All variables, inputs and results, by dotted name ----

    @property
    def variables(self):
        if self._variables is None:
            self._variables = self._collect()
        return self._variables

    def _collect(self):
        n = self.n
        variables = {}
        specs = dict(parameter_specs(self.config))
        for name, value in self.params.flat.items():
            spec = specs[name]
            variables[name] = dict(value=np.broadcast_to(value, (n,)), input=True,
                                   label=spec['label'], unit=spec.get('unit', ''),
                                   description=spec.get('description', ''),
                                   basis=spec.get('basis', 'intensive'))
        for prefix, obj in [('spacecraft.', self.spacecraft), ('launch.', self.launch),
                            ('deployment.', self.deployment),
                            ('spacecraft.end_of_life.', self.end_of_life),
                            ('capital.', self.capital), ('costs.', self.costs),
                            ('finance.', self.finance), ('steady_state.', self.steady_state),
                            ('breakdown.', self.breakdown)]:
            for name, (value, meta) in flatten(obj, prefix).items():
                if name in variables:
                    raise ValueError(f'Result {name} clashes with an input')
                if name.startswith('finance.ground.'):        # same fields as space
                    meta = dict(meta, label=meta['label'] + ' (ground)')
                variables[name] = dict(value=np.broadcast_to(value, (n,)), input=False, **meta)
        return variables

    def value(self, name):
        return self.variables[name]['value']

    @property
    def valid(self):
        """Samples with at least one rack, that fit on a launch, with a finite cost."""
        return (np.isfinite(self.value('finance.space.cost_per_gpu_hour'))
                & (self.value('spacecraft.compute.racks') > 0))

    # ---- Normalised values and fan charts ----

    def normalised(self, name, per='none'):
        return metrics.normalise(self, name, per)

    def fan(self, series, per='none', quantiles=(10, 25, 50, 75, 90),
            yearly=False, valid_only=True):
        """Percentiles across samples for each month (or year) from the first launch."""
        values, label, unit = metrics.normalise_series(self, series, per)
        values = np.broadcast_to(values, (len(self.history.months), self.n))
        if valid_only:
            values = values[:, self.valid]
        if yearly:
            starts = np.arange(0, len(values), 12)
            values = values[np.minimum(starts + 11, len(values) - 1)]
        with np.errstate(all='ignore'):
            bands = np.nanpercentile(np.where(np.isfinite(values), values, np.nan),
                                     quantiles, axis=1)
        return dict(quantiles=list(quantiles), bands=bands, label=label, unit=unit,
                    time=(np.arange(bands.shape[1]) + (1 if yearly else 0)))

    # ---- Folder tree for the interface ----

    def group_label(self, path):
        node = self.config
        for key in path.split('.'):
            node = node.get(key, {}) if isinstance(node, dict) else {}
        return node.get('label') if isinstance(node, dict) and node.get('label') \
            else GROUP_LABELS.get(path, path.split('.')[-1].replace('_', ' ').capitalize())
