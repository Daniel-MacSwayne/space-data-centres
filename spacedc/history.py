"""Monthly time series for every sample, for fan charts and path views."""
import numpy as np

# name: (label, unit, how to read it each month)
SERIES = {
    'space.cash': ('Cash position, space', '$',
                   lambda r: r['space'].cumulative_net - r['space'].capital),
    'ground.cash': ('Cash position, ground', '$',
                    lambda r: r['ground'].cumulative_net - r['ground'].capital),
    'space.npv': ('NPV to date, space', '$',
                  lambda r: r['space'].pv_net - r['space'].capital),
    'ground.npv': ('NPV to date, ground', '$',
                   lambda r: r['ground'].pv_net - r['ground'].capital),
    'space.gpu_hours': ('GPU-hours sold per month, space', 'GPU-h',
                        lambda r: r['ops'].gpu_hours),
    'space.running_fraction': ('Fraction of GPUs running, space', '',
                               lambda r: r['ops'].running_fraction),
    'market.gpu_hour_price': ('Market GPU-hour price', '$/GPU-h',
                              lambda r: r['market'].gpu_hour_price),
}


class History:
    """series[name] has shape (months, samples), stored as float32."""

    def __init__(self, n_months, n_samples, record=None):
        self.months = np.arange(n_months)
        self.names = list(record or SERIES)
        self.series = {name: np.zeros((n_months, n_samples), np.float32)
                       for name in self.names}

    def record(self, month, **state):
        for name in self.names:
            self.series[name][month] = SERIES[name][2](state)

    def meta(self, name):
        label, unit, _ = SERIES[name]
        return {'label': label, 'unit': unit}

    def yearly(self, name, how='last'):
        """Aggregate a monthly series to years: value at year end ('last'),
        or total over the year ('sum')."""
        x = self.series[name]
        starts = np.arange(0, len(x), 12)
        if how == 'sum':
            return np.add.reduceat(x, starts, axis=0)
        return x[np.minimum(starts + 11, len(x) - 1)]
