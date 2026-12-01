"""Monthly series for every sample, recorded as the simulation runs.

Every field of the monthly records (fleet, market, space and ground finance)
is kept, so any of them can be plotted over time.
"""
from dataclasses import fields

import numpy as np

# group: (label, which record it comes from)
GROUPS = {
    'fleet': 'Fleet',
    'market': 'Market',
    'space': 'Finance, space',
    'ground': 'Finance, ground',
}


class History:
    def __init__(self, n_months, n_samples):
        self.months = np.arange(n_months)
        self.series = {}
        self.meta_ = {}
        self.n_months, self.n = n_months, n_samples

    def record(self, month, **records):
        """records: {'fleet': FleetMonth, 'space': FinanceMonth, ...}"""
        for group, rec in records.items():
            for f in fields(rec):
                name = f'{group}.{f.name}'
                if name not in self.series:
                    self.series[name] = np.zeros((self.n_months, self.n), np.float32)
                    meta = dict(f.metadata)
                    if group == 'ground':
                        meta['label'] = meta['label'] + ', ground'
                    elif group == 'space':
                        meta['label'] = meta['label'] + ', space'
                    self.meta_[name] = meta
                self.series[name][month] = getattr(rec, f.name)

    @property
    def names(self):
        return list(self.series)

    def meta(self, name):
        return self.meta_[name]

    def column(self, name, index):
        return self.series[name][:, index]
