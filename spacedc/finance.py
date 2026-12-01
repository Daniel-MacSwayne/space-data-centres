"""Cash flows: a Ledger accumulates each month, then summarises the lifetime.

Two discounting conventions are reported:
  monthly  cash discounted at the end of each month, (1 + i)^-(m+1)/12
  yearly   cash summed per year and discounted at the end of each year,
           (1 + i)^-(k+1)   (the convention of the original yearly model)
"""
import numpy as np

from .core import out, result, safe_divide


@result
class Lifetime:
    gpu_hours: object = out('Lifetime GPU-hours', 'GPU-h', 'GPU-hours sold over the mission life.')
    revenue: object = out('Lifetime revenue', '$', 'GPU-hours × market price, summed.')
    running_costs: object = out('Lifetime running costs', '$',
                                'Operations (and electricity on the ground), summed.')
    tco: object = out('Total cost of ownership', '$', 'Capital cost + running costs (undiscounted).')
    cost_per_gpu_hour: object = out('Cost per GPU-hour', '$/GPU-h',
                                    'Total cost of ownership / lifetime GPU-hours. The main target.', basis='intensive')
    npv: object = out('NPV (monthly discounting)', '$',
                      'Discounted monthly net cash − capital cost.')
    npv_yearly: object = out('NPV (yearly discounting)', '$',
                             'Yearly net cash discounted at year ends − capital cost.')
    roi: object = out('Lifetime revenue / TCO', '', '', basis='intensive')
    payback: object = out('Payback time', 'yr',
                          'When cumulative (undiscounted) net cash covers the capital cost. NaN if never.', basis='intensive')
    breakeven_price: object = out('Break-even GPU-hour price (monthly)', '$/GPU-h',
                                  'Starting price (falling at the market rate) for NPV = 0, monthly discounting.', basis='intensive')
    breakeven_price_yearly: object = out('Break-even GPU-hour price (yearly)', '$/GPU-h',
                                         'As above with yearly discounting.', basis='intensive')
    customer_price: object = out('Customer GPU-hour price', '$/GPU-h',
                                 'Break-even price (monthly) / (1 − profit margin).', basis='intensive')


class Ledger:
    """Running totals for one site (space or ground), for every sample."""

    def __init__(self, capital):
        self.capital = capital
        self.gpu_hours = self.revenue = self.running_costs = 0.0
        self.costs = {}                         # running costs by type
        self.pv_net = self.pv_costs = self.pv_priced_hours = 0.0
        self.cumulative_net = 0.0
        self.payback_months = np.nan
        # Yearly convention: buffers for the current year
        self.year_net = self.year_costs = self.year_priced_hours = 0.0
        self.pv_net_yearly = self.pv_costs_yearly = self.pv_priced_hours_yearly = 0.0
        self.year = 0

    def record_month(self, clock, gpu_hours, market, costs, discount_rate):
        revenue = gpu_hours * market.gpu_hour_price
        running = sum(costs.values())
        net = revenue - running

        self.gpu_hours = self.gpu_hours + gpu_hours
        self.revenue = self.revenue + revenue
        self.running_costs = self.running_costs + running
        for name, value in costs.items():
            self.costs[name] = self.costs.get(name, 0.0) + value

        # Monthly discounting
        self.pv_net = self.pv_net + net * market.discount
        self.pv_costs = self.pv_costs + running * market.discount
        self.pv_priced_hours = self.pv_priced_hours + gpu_hours * market.price_profile * market.discount

        # Payback, interpolated within the month
        previous = self.cumulative_net
        self.cumulative_net = previous + net
        crossed = np.isnan(self.payback_months) & (self.cumulative_net >= self.capital)
        self.payback_months = np.where(
            crossed,
            clock.month + safe_divide(self.capital - previous, self.cumulative_net - previous),
            self.payback_months)

        # Yearly discounting: close the year after month 12, 24, ...
        self.year_net = self.year_net + net
        self.year_costs = self.year_costs + running
        self.year_priced_hours = self.year_priced_hours + gpu_hours * market.price_profile
        if (clock.month + 1) % 12 == 0:
            self.close_year(discount_rate)
        return net

    def close_year(self, discount_rate):
        factor = (1 + discount_rate) ** -(self.year + 1)
        self.pv_net_yearly = self.pv_net_yearly + self.year_net * factor
        self.pv_costs_yearly = self.pv_costs_yearly + self.year_costs * factor
        self.pv_priced_hours_yearly = self.pv_priced_hours_yearly + self.year_priced_hours * factor
        self.year_net = self.year_costs = self.year_priced_hours = 0.0
        self.year += 1

    def summarise(self, profit_margin, discount_rate):
        if not np.all(np.asarray(self.year_net) == 0):   # flush a partial final year
            self.close_year(discount_rate)
        tco = self.capital + self.running_costs
        breakeven = safe_divide(self.capital + self.pv_costs, self.pv_priced_hours)
        return Lifetime(
            gpu_hours=self.gpu_hours,
            revenue=self.revenue,
            running_costs=self.running_costs,
            tco=tco,
            cost_per_gpu_hour=safe_divide(tco, self.gpu_hours),
            npv=self.pv_net - self.capital,
            npv_yearly=self.pv_net_yearly - self.capital,
            roi=safe_divide(self.revenue, tco),
            payback=self.payback_months / 12,
            breakeven_price=breakeven,
            breakeven_price_yearly=safe_divide(self.capital + self.pv_costs_yearly,
                                               self.pv_priced_hours_yearly),
            customer_price=breakeven / (1 - profit_margin),
        )


# ---- Where the GPU-hour cost comes from ----

@result
class SpaceBreakdown:
    compute: object = out('GPU-hour cost from compute (racks)', '$/GPU-h', '', basis='intensive')
    solar: object = out('GPU-hour cost from solar panels', '$/GPU-h', '', basis='intensive')
    thermal: object = out('GPU-hour cost from radiators', '$/GPU-h', '', basis='intensive')
    structure: object = out('GPU-hour cost from structure', '$/GPU-h', '', basis='intensive')
    bus: object = out('GPU-hour cost from bus', '$/GPU-h', '', basis='intensive')
    launch: object = out('GPU-hour cost from launch', '$/GPU-h', '', basis='intensive')
    insurance: object = out('GPU-hour cost from insurance', '$/GPU-h', '', basis='intensive')
    operations: object = out('GPU-hour cost from operations', '$/GPU-h', '', basis='intensive')


@result
class GroundBreakdown:
    compute: object = out('GPU-hour cost from compute (racks), ground', '$/GPU-h', '', basis='intensive')
    facility: object = out('GPU-hour cost from facility, ground', '$/GPU-h', '', basis='intensive')
    electricity: object = out('GPU-hour cost from electricity, ground', '$/GPU-h', '', basis='intensive')
    operations: object = out('GPU-hour cost from operations, ground', '$/GPU-h', '', basis='intensive')


def space_breakdown(craft, launch, capital, ledger):
    """Each part's lifetime cost / lifetime GPU-hours; parts sum to the total.
    Manufactured parts (including racks) include the learning factor."""
    h = ledger.gpu_hours
    f = capital.manufacturing_factor
    return SpaceBreakdown(
        compute=safe_divide(capital.compute, h),
        solar=safe_divide(craft.solar.cost * f, h),
        thermal=safe_divide(craft.thermal.cost * f, h),
        structure=safe_divide(craft.bus.structure_cost * f, h),
        bus=safe_divide(craft.bus.cost * f, h),
        launch=safe_divide(capital.launch, h),
        insurance=safe_divide(capital.insurance, h),
        operations=safe_divide(ledger.costs['operations'], h),
    )


def ground_breakdown(capital, ledger):
    h = ledger.gpu_hours
    return GroundBreakdown(
        compute=safe_divide(capital.compute, h),
        facility=safe_divide(capital.facility, h),
        electricity=safe_divide(ledger.costs['electricity'], h),
        operations=safe_divide(ledger.costs['operations'], h),
    )


@result
class Comparison:
    cost_ratio: object = out('Cost per GPU-hour, space / ground', '',
                             'Below 1 means space is cheaper.', basis='intensive')
    breakeven_ratio: object = out('Break-even price, space / ground', '',
                                  'Below 1 means space can undercut the ground.', basis='intensive')
    npv_advantage: object = out('NPV advantage, space − ground', '$',
                                'Positive means space is the better investment (monthly discounting).')


def compare(space, ground):
    return Comparison(
        cost_ratio=safe_divide(space.cost_per_gpu_hour, ground.cost_per_gpu_hour),
        breakeven_ratio=safe_divide(space.breakeven_price, ground.breakeven_price),
        npv_advantage=space.npv - ground.npv,
    )


@result
class Finance:
    space: Lifetime
    ground: Lifetime
    comparison: Comparison


@result
class Breakdown:
    space: SpaceBreakdown
    ground: GroundBreakdown
