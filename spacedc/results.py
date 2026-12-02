"""The results of a run: every input and output by dotted name, and ways to
look at them (normalised, as percentiles over time)."""
import numpy as np


class Normaliser_:
    """Divides a fleet total by a fleet-total quantity, e.g. capital per kg =
    fleet capital / fleet mass. 'none' gives the fleet total itself.

    Only values with basis 'spacecraft' or 'fleet' are normalised; rates,
    ratios, prices and rack properties are the same however they are counted."""

    def __init__(self, Key, Label, Unit, Divisor):
        self.Key, self.Label, self.Unit, self.Divisor = Key, Label, Unit, Divisor

    @staticmethod
    def Applies_(meta):
        return meta.get('basis', 'intensive') in ('spacecraft', 'fleet')

    def Apply_(self, results, values, meta):
        """(values, label, unit) normalised. A shortcut entry (e.g. Average
        Spacecraft Cost = Total Fleet Cost per spacecraft) keeps its own label
        at its own normalisation."""
        if not self.Applies_(meta):
            return values, meta['label'], meta['unit']
        total = values * results.Value_('Fleet.Built') if meta['basis'] == 'spacecraft' else values
        base = meta.get('base_label', meta['label'])
        if meta.get('per') == self.Key and 'of' in meta:
            label = meta['label']
        elif self.Key == 'none':               # 'Fleet …' and 'Total …' labels already say so
            label = base if base.startswith(('Fleet', 'Total')) else f'{base}, Fleet Total'
        else:
            label = f'{base} {self.Label}'
        unit = meta['unit']
        if self.Unit:
            unit = f'{unit}/{self.Unit}' if unit else f'/{self.Unit}'
        with np.errstate(all='ignore'):
            return total / self.Divisor(results), label, unit


def Fleet_Total_(name):
    """Divisor: the fleet total of a per-spacecraft result."""
    return lambda r: r.Value_(name) * r.Value_('Fleet.Built')


NORMALISERS = {n.Key: n for n in [
    Normaliser_('none', 'Fleet Total', '', lambda r: 1.0),
    Normaliser_('spacecraft', 'per Spacecraft', '', lambda r: r.Value_('Fleet.Built')),
    Normaliser_('kg', 'per kg of Spacecraft', 'kg', Fleet_Total_('Spacecraft.Mass')),
    Normaliser_('capital', 'per $ of Capital', '$', lambda r: r.Value_('Fleet.Finance.Capital')),
    Normaliser_('GW', 'per GW of Compute', 'GW', lambda r: Fleet_Total_('Spacecraft.Compute_Racks.Power')(r) / 1e9),
    Normaliser_('launch', 'per Launch', 'launch', lambda r: r.Value_('Fleet.Launches')),
    Normaliser_('rack', 'per Rack', 'rack', Fleet_Total_('Spacecraft.Compute_Racks.Count')),
    Normaliser_('GPU', 'per GPU', 'GPU', Fleet_Total_('Spacecraft.Compute_Racks.GPUs')),
    Normaliser_('GPU_hour', 'per GPU-hour Sold', 'GPU-h', lambda r: r.Value_('Fleet.Finance.GPU_Hours')),
    Normaliser_('solar_m2', 'per m² of Solar Panel', 'm²', Fleet_Total_('Spacecraft.Solar_Panels.Area')),
]}


class Results_:
    TARGET = 'Fleet.Finance.Cost_Per_GPU_Hour'

    def __init__(self, Simulation):
        self.Simulation = Simulation
        self.Config, self.Inputs, self.N = Simulation.Config, Simulation.Sampled, Simulation.N
        self.History = Simulation.History
        self.Variables = {}
        for name, (value, meta) in Simulation.Variables_().items():
            self.Variables[name] = dict(meta, input=meta.get('input', False),
                                        value=np.broadcast_to(value, (self.N,)))
        for name, shortcut in self.Config.Tree.get('website', {}).get('shortcuts', {}).items():
            base = self.Variables[shortcut['of']]
            self.Variables[name] = dict(base, label=shortcut['label'], base_label=base['label'],
                                        description=shortcut.get('description', base['description']),
                                        of=shortcut['of'], per=shortcut['per'])

    def Value_(self, name):
        """A variable by dotted name; values that are not listed as results
        (e.g. Spacecraft.Cost) are read from the model itself."""
        if name in self.Variables:
            return self.Variables[name]['value']
        node = self.Simulation
        for key in name.split('.'):
            node = getattr(node, key)
        return np.broadcast_to(node, (self.N,))

    @property
    def Valid(self):
        """Samples with at least one rack, that fit on a launch, with a finite cost."""
        return np.isfinite(self.Value_(self.TARGET)) & (self.Value_('Spacecraft.Compute_Racks.Count') > 0)

    def Normalised_(self, name, per='none'):
        """(values, label, unit) for a variable, normalised."""
        variable = self.Variables[name]
        return NORMALISERS.get(per, NORMALISERS['none']).Apply_(self, variable['value'], variable)

    def Fan_(self, series, per='none', quantiles=(10, 25, 50, 75, 90), yearly=False):
        """Percentiles across valid samples for each month (or year) from the first launch."""
        meta = self.History.Meta[series]
        values, label, unit = NORMALISERS.get(per, NORMALISERS['none']).Apply_(self, self.History.Series[series], meta)
        values = np.broadcast_to(values, (len(self.History.Months), self.N))[:, self.Valid]
        if yearly:
            ends = np.minimum(np.arange(0, len(values), 12) + 11, len(values) - 1)
            values = values[ends]
        with np.errstate(all='ignore'):
            bands = np.nanpercentile(np.where(np.isfinite(values), values, np.nan), quantiles, axis=1)
        return dict(quantiles=list(quantiles), bands=bands, label=label, unit=unit,
                    time=np.arange(bands.shape[1]) + (1 if yearly else 0))
