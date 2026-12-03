"""The simulation: every sample's spacecraft, fleet and books, month by month.

    for month in months:
        fleet = Fleet.Step_(month)                 # age, retire, launch; book costs
        Ground_Data_Centre.Step_(month, fleet)     # the same compute on the ground
    settle both books (cost-plus pricing)

Usage:
    inputs = Config_.Load_().Sample_(n=1000, seed=1)
    results = Simulation_(inputs).Run_()
    results.Value_('Fleet.Finance.Breakeven_Price')
"""
import numpy as np

from .component import Component_
from .economics import Market_, Operations_, Scale_Efficiency_
from .finance import Comparison_, Market_Month_
from .fleet import Fleet_
from .ground import Ground_Data_Centre_
from .launch import Deployment_, Launch_Vehicle_
from .results import Results_
from .spacecraft import Spacecraft_
from .steady_state import Steady_State_


class History_:
    """Every monthly series for every sample, recorded as the simulation runs."""
    GROUPS = {'Fleet': 'Fleet', 'Market': 'Market',
              'Fleet.Finance': 'Finance, space', 'Ground_Data_Centre.Finance': 'Finance, ground'}

    def __init__(self, n_months, n):
        self.Months = np.arange(n_months)
        self.N = n
        self.Series, self.Meta = {}, {}

    def Record_(self, month, group, record, suffix=''):
        """Store a record's fields for one month, or (month None) whole series."""
        for output in record.Outputs_():
            name = f'{group}.{output.Name}'
            if name not in self.Series:
                self.Series[name] = np.zeros((len(self.Months), self.N), np.float32)
                self.Meta[name] = dict(output.Meta_(suffix), group=group)
            value = getattr(record, output.Name)
            if month is None:
                self.Series[name][:] = np.broadcast_to(value, self.Series[name].shape)
            else:
                self.Series[name][month] = value


class Simulation_(Component_):
    Children = ('Environment', 'Spacecraft', 'Launch_Vehicle', 'Deployment', 'Fleet', 'Scale_Efficiency',
                'Operations', 'Market', 'Ground_Data_Centre', 'Comparison', 'Steady_State')

    def __init__(self, Inputs, Record=True):
        """Inputs: the sampled config (Config_.Sample_). Record: keep the
        monthly series (needed for plots over time)."""
        super().__init__()
        self.Sampled, self.Config, self.N = Inputs, Inputs.Config, Inputs.N
        self.Months = range(self.Config.Duration_Months)
        n_months = len(self.Months)
        with np.errstate(all='ignore'):           # faulty samples give inf / NaN on purpose
            self.Environment = Component_(Inputs.Environment)
            self.Spacecraft = Spacecraft_(Inputs.Spacecraft, self.Environment)
            self.Launch_Vehicle = Launch_Vehicle_(Inputs.Launch_Vehicle, self.Spacecraft)
            self.Deployment = Deployment_(Inputs.Deployment, self.Launch_Vehicle)
            self.Market = Market_(Inputs.Market)
            self.Operations = Operations_(Inputs.Operations, self.Spacecraft)
            self.Scale_Efficiency = Scale_Efficiency_(Inputs.Scale_Efficiency, self.Spacecraft, self.Launch_Vehicle)
            self.Fleet = Fleet_(Inputs.Fleet, self.Spacecraft, self.Deployment, self.Scale_Efficiency,
                                self.Operations, self.Market, n_months)
            self.Ground_Data_Centre = Ground_Data_Centre_(Inputs.Ground_Data_Centre, self.Spacecraft,
                                                          self.Scale_Efficiency, self.Operations, self.Market,
                                                          n_months)
            self.Comparison = Comparison_(self.Fleet.Finance, self.Ground_Data_Centre.Finance)
            self.Steady_State = Steady_State_(self.Fleet, self.Ground_Data_Centre, self.Launch_Vehicle,
                                              self.Operations)
        self.History = History_(n_months, self.N) if Record else None

    def Run_(self):
        with np.errstate(all='ignore'):
            for month in self.Months:
                fleet = self.Fleet.Step_(month)
                self.Ground_Data_Centre.Step_(month, fleet)
                if self.History:
                    self.History.Record_(month, 'Fleet', fleet)

            # Cost-plus pricing, now that every cost is known
            space = self.Fleet.Settle_()
            ground = self.Ground_Data_Centre.Settle_()
            if self.History:
                price = Market_Month_(GPU_Hour_Price=space.Revenue / self.Fleet.Finance.Monthly_Hours)
                self.History.Record_(None, 'Market', price)
                self.History.Record_(None, 'Fleet.Finance', space)
                self.History.Record_(None, 'Ground_Data_Centre.Finance', ground, ' (ground)')
            self.Fleet.Finance.Free_()
            self.Ground_Data_Centre.Finance.Free_()
            return Results_(self)
