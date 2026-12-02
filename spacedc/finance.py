"""Money: cash flows month by month, and what they add up to.

Costs come in two kinds:
  capital     making and launching (racks and facility on the ground), paid
              as each spacecraft launches
  operations  running: launch insurance (one-off), in-orbit insurance and
              ground control (electricity on the ground)
Total cost of ownership = capital + operations, over the simulation.

Pricing is cost-plus: the loop records costs and GPU-hours; at the end the
break-even price is found (NPV is linear in price) and the GPU-hour price is
set to break-even × Market.Price_Multiple. Revenue, cash, NPV and payback
follow, so every valid sample makes a profit.

Two discounting conventions are reported:
  monthly  revenue and operations at the end of each month, capital at the
           start of its launch month
  yearly   each year's cash at the end of the year, capital at the start of
           its launch year
"""
import numpy as np

from .component import Component_, Output_, Record_


class Finance_Month_(Record_):
    Capital = Output_('Capital this month', '$', "Making and launching this month's spacecraft.", 'fleet')
    Revenue = Output_('Revenue', '$', "GPU-hours sold × this month's GPU-hour price.", 'fleet')
    Operations = Output_('Operations cost', '$', 'Insurance and ground control (and electricity on the ground).',
                         'fleet')
    Net_Cash = Output_('Net cash flow', '$', 'Revenue − operations − capital.', 'fleet')
    Cash = Output_('Cash position', '$', 'Cumulative net cash; crosses zero at payback.', 'fleet')
    NPV = Output_('NPV to date', '$', 'Cumulative discounted net cash.', 'fleet')


class Market_Month_(Record_):
    GPU_Hour_Price = Output_('Average GPU-hour price', '$/GPU-h',
                             'Revenue / GPU-hours this month, across satellites of every age.', 'intensive')


class Finance_(Component_):
    """One site's books (the space fleet, or the ground data centre).

    Each month records its capital and operations items, the GPU-hours sold,
    and the GPU-hours weighted by each satellite's price relative to new
    hardware. Settle_ prices them at the end."""
    Label = 'Lifetime finance'

    GPU_Hours = Output_('Lifetime GPU-hours', 'GPU-h', 'GPU-hours sold over the simulation.', 'fleet')
    Revenue = Output_('Lifetime revenue', '$', 'GPU-hours × GPU-hour price, summed.', 'fleet')
    Capital = Output_('Fleet Capital', '$', 'Making and launching every spacecraft built (racks and '
                      'facility on the ground).', 'fleet')
    Operations = Output_('Fleet Operations Cost', '$', 'Insurance and ground control (and electricity '
                         'on the ground) over the simulation.', 'fleet')
    TCO = Output_('Fleet Total Cost of Ownership', '$', 'Fleet Capital + Fleet Operations Cost (undiscounted).',
                  'fleet')
    Cost_Per_GPU_Hour = Output_('Cost per GPU-hour', '$/GPU-h', 'Total cost of ownership / lifetime GPU-hours.',
                                'intensive')
    NPV = Output_('NPV (monthly discounting)', '$', 'Discounted net cash, including capital as each spacecraft '
                  'launches. ≥ 0 by construction (cost-plus pricing).', 'fleet')
    NPV_Yearly = Output_('NPV (yearly discounting)', '$', 'Yearly net cash discounted at year ends; capital at '
                         'the start of its year.', 'fleet')
    ROI = Output_('Lifetime revenue / TCO', '', '', 'intensive')
    Payback = Output_('Payback time', 'yr', 'From the first launch until cumulative cash turns positive. '
                      'NaN if never.', 'intensive')
    Breakeven_Price = Output_('Break-even GPU-hour price', '$/GPU-h', "Price for new hardware (each "
                              "satellite's price then falls with its age) at which NPV = 0, monthly "
                              'discounting. The key result: the lowest price that pays for everything.',
                              'intensive')
    Breakeven_Price_Yearly = Output_('Break-even GPU-hour price (yearly)', '$/GPU-h',
                                     'As above with yearly discounting.', 'intensive')
    Price = Output_('GPU-hour price', '$/GPU-h', 'Sell price for new hardware = break-even × sell price '
                    'multiple (cost-plus).', 'intensive')

    def __init__(self, Market, n_months):
        super().__init__()
        self.Market = Market
        self.Months = np.arange(n_months)
        shape = (n_months, len(Market.Discount_Rate))
        self.Monthly_Capital, self.Monthly_Operations = np.zeros(shape), np.zeros(shape)
        self.Monthly_Hours, self.Monthly_Priced_Hours = np.zeros(shape), np.zeros(shape)
        self.Items = {}            # every capital and operations item, summed

    def Record_(self, month, capital, operations, gpu_hours, priced_hours):
        """capital, operations: {item: amount this month}."""
        for name, value in {**capital, **operations}.items():
            self.Items[name] = self.Items.get(name, 0.0) + value
        self.Monthly_Capital[month] = sum(capital.values())
        self.Monthly_Operations[month] = sum(operations.values())
        self.Monthly_Hours[month] = gpu_hours
        self.Monthly_Priced_Hours[month] = priced_hours

    def Settle_(self):
        """Set the price (break-even × multiple) and every lifetime result.
        Returns the monthly cash flows."""
        capital, operations, priced = self.Monthly_Capital, self.Monthly_Operations, self.Monthly_Priced_Hours
        start, end = self.Market.Discount_(self.Months)
        present_costs = (capital * start).sum(0) + (operations * end).sum(0)
        self.Breakeven_Price = present_costs / (priced * end).sum(0)
        self.Price = self.Breakeven_Price * self.Market.Price_Multiple

        revenue = self.Price * priced
        net = revenue - operations - capital
        discounted = revenue * end - operations * end - capital * start
        cash = np.cumsum(net, axis=0)

        # Yearly convention
        starts = np.arange(0, len(self.Months), 12)
        year_start, year_end = self.Market.Yearly_Discount_(len(starts))
        yearly = lambda x: np.add.reduceat(x, starts, axis=0)            # noqa: E731
        yearly_costs = (yearly(capital) * year_start).sum(0) + (yearly(operations) * year_end).sum(0)
        yearly_priced = (yearly(priced) * year_end).sum(0)

        self.GPU_Hours = self.Monthly_Hours.sum(0)
        self.Revenue = revenue.sum(0)
        self.Capital = capital.sum(0)
        self.Operations = operations.sum(0)
        self.TCO = self.Capital + self.Operations
        self.Cost_Per_GPU_Hour = self.TCO / self.GPU_Hours
        self.NPV = discounted.sum(0)
        self.NPV_Yearly = self.Price * yearly_priced - yearly_costs
        self.ROI = self.Revenue / self.TCO
        self.Payback = self.Payback_(cash)
        self.Breakeven_Price_Yearly = yearly_costs / yearly_priced
        return Finance_Month_(Capital=capital, Revenue=revenue, Operations=operations, Net_Cash=net,
                              Cash=cash, NPV=np.cumsum(discounted, axis=0))

    @staticmethod
    def Payback_(cash):
        """Years until cumulative cash first turns ≥ 0 (interpolated in the month)."""
        positive = cash >= 0
        first = np.argmax(positive, axis=0)
        samples = np.arange(cash.shape[1])
        before = np.where(first > 0, cash[np.maximum(first - 1, 0), samples], 0)
        fraction = np.clip(-before / (cash[first, samples] - before), 0, 1)
        return np.where(positive.any(axis=0) & (first > 0), (first + fraction) / 12, np.nan)


class Costs_(Component_):
    """Every cost item summed over the simulation. Each output is the ledger
    item of the same name."""
    Label = 'Costs over the simulation'

    def __init__(self, Finance):
        super().__init__()
        for output in self.Outputs_():
            setattr(self, output.Name, Finance.Items[output.Name])


class Space_Costs_(Costs_):
    Manufacturing = Output_('Fleet Cost', '$', 'Making every spacecraft built (hardware + racks, after scale '
                            'efficiency). Per Spacecraft = Spacecraft Cost.', 'fleet')
    Launch = Output_('Fleet Launch Cost', '$', 'Launching every spacecraft built.', 'fleet')
    Launch_Insurance = Output_('Fleet launch insurance', '$', 'One-off premiums at launch.', 'fleet')
    In_Orbit_Insurance = Output_('Fleet in-orbit insurance', '$', 'Annual premiums while in service.', 'fleet')
    Ground_Control = Output_('Fleet ground control and operations', '$', '', 'fleet')


class Ground_Costs_(Costs_):
    Racks = Output_('Rack cost', '$', 'Racks at list price.', 'fleet')
    Facility = Output_('Facility cost', '$', 'Buildings, grid connection, cooling plant.', 'fleet')
    Electricity = Output_('Electricity cost', '$', '', 'fleet')
    Ground_Control = Output_('Operations cost', '$', '', 'fleet')


class Breakdown_(Component_):
    """Where the cost per GPU-hour comes from: each cost item / lifetime
    GPU-hours. The items add up to the cost per GPU-hour."""
    Label = 'GPU-hour cost breakdown'

    def __init__(self, Finance):
        super().__init__()
        self.Finance = Finance
        for output in self.Outputs_():
            setattr(self, output.Name, self.Item_(output.Name) / Finance.GPU_Hours)

    def Item_(self, name):
        return self.Finance.Items[name]


class Space_Breakdown_(Breakdown_):
    """Manufacturing is split between the parts in proportion to their
    first-unit cost."""
    Racks = Output_('GPU-hour cost from racks', '$/GPU-h', '', 'intensive')
    Solar_Panels = Output_('GPU-hour cost from solar panels', '$/GPU-h', '', 'intensive')
    Radiators = Output_('GPU-hour cost from radiators', '$/GPU-h', '', 'intensive')
    Structure = Output_('GPU-hour cost from structure', '$/GPU-h', '', 'intensive')
    Bus = Output_('GPU-hour cost from bus', '$/GPU-h', '', 'intensive')
    Launch = Output_('GPU-hour cost from launch', '$/GPU-h', '', 'intensive')
    Launch_Insurance = Output_('GPU-hour cost from launch insurance', '$/GPU-h', '', 'intensive')
    In_Orbit_Insurance = Output_('GPU-hour cost from in-orbit insurance', '$/GPU-h', '', 'intensive')
    Ground_Control = Output_('GPU-hour cost from ground control', '$/GPU-h', '', 'intensive')

    def __init__(self, Finance, Spacecraft):
        s = Spacecraft
        self.Spacecraft = Spacecraft
        self.Part_Costs = {'Racks': s.Compute_Racks.Cost, 'Solar_Panels': s.Solar_Panels.Cost,
                           'Radiators': s.Thermal_System.Radiators.Cost, 'Structure': s.Structure.Cost,
                           'Bus': s.Bus.Cost}
        super().__init__(Finance)

    def Item_(self, name):
        if name in self.Part_Costs:
            return self.Finance.Items['Manufacturing'] * self.Part_Costs[name] / self.Spacecraft.Cost
        return super().Item_(name)


class Ground_Breakdown_(Breakdown_):
    Racks = Output_('GPU-hour cost from racks', '$/GPU-h', '', 'intensive')
    Facility = Output_('GPU-hour cost from facility', '$/GPU-h', '', 'intensive')
    Electricity = Output_('GPU-hour cost from electricity', '$/GPU-h', '', 'intensive')
    Ground_Control = Output_('GPU-hour cost from operations', '$/GPU-h', '', 'intensive')


class Space_Capital_(Component_):
    """What it took to make and launch each spacecraft, averaged over every
    spacecraft built (so after scale efficiency)."""
    Label = 'Capital per spacecraft'

    def __init__(self, Spacecraft, Scale_Efficiency):
        super().__init__()
        self.Spacecraft, self.Scale_Efficiency = Spacecraft, Scale_Efficiency

    @Output_('Spacecraft hardware cost', '$')
    def Hardware(self):
        """Solar + radiators + structure + bus, average per spacecraft built, after scale efficiency."""
        return self.Spacecraft.Hardware_Cost * self.Scale_Efficiency.Manufacturing_Factor

    @Output_('Spacecraft rack cost', '$')
    def Racks(self):
        """Racks, average per spacecraft built, after scale efficiency (vertically integrated supply chain)."""
        return self.Spacecraft.Compute_Racks.Cost * self.Scale_Efficiency.Manufacturing_Factor

    @Output_('Spacecraft Cost', '$')
    def Spacecraft_Cost(self):
        """What it costs to make one spacecraft: hardware + racks, average per spacecraft built, after
        scale efficiency. Excludes launch and operations."""
        return self.Hardware + self.Racks

    @Output_('Launch Cost per spacecraft', '$')
    def Launch(self):
        """Average launch cost per spacecraft built."""
        return self.Scale_Efficiency.Launch_Spend / self.Scale_Efficiency.Built

    @Output_('Capital per spacecraft', '$')
    def Total(self):
        """Spacecraft Cost + Launch Cost: everything paid to put one in orbit, before operations."""
        return self.Spacecraft_Cost + self.Launch


class Comparison_(Component_):
    """Space against the ground data centre with the same compute."""
    Label = 'Space vs ground'

    def __init__(self, Space, Ground):
        super().__init__()
        self.Space, self.Ground = Space, Ground

    @Output_('Cost per GPU-hour, space / ground', '', Basis='intensive')
    def Cost_Ratio(self):
        """Below 1 means space is cheaper."""
        return self.Space.Cost_Per_GPU_Hour / self.Ground.Cost_Per_GPU_Hour

    @Output_('Break-even price, space / ground', '', Basis='intensive')
    def Breakeven_Ratio(self):
        """Below 1 means space can undercut the ground."""
        return self.Space.Breakeven_Price / self.Ground.Breakeven_Price

    @Output_('NPV advantage, space − ground', '$', Basis='fleet')
    def NPV_Advantage(self):
        """Positive means space is the better investment (monthly discounting)."""
        return self.Space.NPV - self.Ground.NPV
