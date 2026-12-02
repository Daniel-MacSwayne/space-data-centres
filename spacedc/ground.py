"""The ground data centre the space fleet is compared with.

It is built on the same schedule as the fleet, with the same racks per
spacecraft-equivalent, and sells into the same market. Failed GPUs are
replaced, so everything runs until the end of its life.
"""
from .component import HOURS_PER_MONTH, Component_, Output_
from .finance import Finance_, Ground_Breakdown_, Ground_Costs_


class Ground_Capital_(Component_):
    """What it costs to build the ground equivalent of one spacecraft."""
    Label = 'Capital per spacecraft-equivalent'

    def __init__(self, Ground):
        super().__init__()
        self.Ground = Ground

    @Output_('Rack cost', '$')
    def Racks(self):
        """The same racks as one spacecraft, at list price (no learning)."""
        return self.Ground.Racks.Cost

    @Output_('Facility cost', '$')
    def Facility(self):
        """Facility cost per GW × compute power."""
        return self.Ground.Facility_Cost * self.Ground.Racks.Power / 1e9

    @Output_('Capital per spacecraft-equivalent', '$')
    def Total(self):
        """Racks + facility for the same compute as one spacecraft."""
        return self.Racks + self.Facility


class Ground_Data_Centre_(Component_):
    Children = ('Capital', 'Costs', 'Finance', 'Breakdown')
    Suffix = ' (ground)'

    def __init__(self, Inputs, Spacecraft, Operations, Market, n_months):
        super().__init__(Inputs)
        self.Racks, self.Operations, self.Market = Spacecraft.Compute_Racks, Operations, Market
        self.Capital = Ground_Capital_(self)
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
            capital={'Racks': fleet.Launched * self.Capital.Racks, 'Facility': fleet.Launched * self.Capital.Facility},
            operations=self.Running_Costs_(fleet.Active),
            gpu_hours=self.GPU_Hours_(fleet.Active), priced_hours=fleet.Priced_Ground_Hours)

    def Settle_(self):
        """Price the GPU-hours (cost-plus) and total up. Returns the monthly cash flows."""
        monthly = self.Finance.Settle_()
        self.Costs = Ground_Costs_(self.Finance)
        self.Breakdown = Ground_Breakdown_(self.Finance)
        return monthly
