"""The ground data centre the space fleet is compared with.

It is built on the same schedule as the fleet, with the same racks per
spacecraft-equivalent (on the same learning curve), and sells into the same
market. Failed GPUs are
replaced, so everything runs until the end of its life.
"""
import numpy as np

from .component import HOURS_PER_MONTH, Component_, Value_
from .finance import Finance_, Ground_Breakdown_, Ground_Costs_


class Ground_Capital_(Component_):
    """What it costs to build the ground equivalent of one spacecraft,
    averaged over every one built. Used by the steady state."""

    def __init__(self, Ground, Scale_Efficiency):
        super().__init__()
        self.Ground, self.Scale_Efficiency = Ground, Scale_Efficiency

    @Value_
    def Racks(self):
        """The same racks as one spacecraft, after the same scale efficiency."""
        factor = self.Scale_Efficiency.Manufacturing_Factor
        return self.Ground.Racks.Cost * np.where(np.isfinite(factor), factor, 1)    # 1 if none built

    @Value_
    def Facility(self):
        """Facility cost per GW × compute power."""
        return self.Ground.Facility_Cost * self.Ground.Racks.Power / 1e9

    @Value_
    def Total(self):
        """Racks + facility for the same compute as one spacecraft."""
        return self.Racks + self.Facility


class Ground_Data_Centre_(Component_):
    Children = ('Costs', 'Finance', 'Breakdown')
    Suffix = ' (ground)'

    def __init__(self, Inputs, Spacecraft, Scale_Efficiency, Operations, Market, n_months):
        super().__init__(Inputs)
        self.Racks, self.Operations, self.Market = Spacecraft.Compute_Racks, Operations, Market
        self.Scale_Efficiency = Scale_Efficiency
        self.Capital = Ground_Capital_(self, Scale_Efficiency)
        self.Finance = Finance_(Market, n_months)

    def Running_Costs_(self, count):
        """One month of running `count` spacecraft-equivalents."""
        kwh = self.Racks.Power / 1e3 * HOURS_PER_MONTH * self.PUE
        return {'Ground_Control': self.Operations.Ground_Control_(count),
                'Electricity': kwh * self.Electricity_Price * count}

    def GPU_Hours_(self, count):
        return self.Racks.GPUs * HOURS_PER_MONTH * self.Market.Utilisation * count

    def Step_(self, month, fleet):
        """Build and run the ground equivalent of this month's fleet."""
        self.Finance.Record_(
            month,
            capital={'Racks': self.Racks.Cost * self.Scale_Efficiency.Month_Factor,
                     'Facility': fleet.Launched * self.Capital.Facility},
            operations=self.Running_Costs_(fleet.Active),
            gpu_hours=self.GPU_Hours_(fleet.Active), priced_hours=fleet.Priced_Ground_Hours)

    def Settle_(self):
        """Price the GPU-hours (cost-plus) and total up. Returns the monthly cash flows."""
        monthly = self.Finance.Settle_()
        self.Costs = Ground_Costs_(self.Finance)
        self.Breakdown = Ground_Breakdown_(self.Finance)
        return monthly
