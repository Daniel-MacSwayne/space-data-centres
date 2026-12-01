"""Fleet cash flows, recorded month by month, and the lifetime results.

Each month the ledger records the capital spent on that month's launches,
revenue from GPU-hours sold at that month's market price, and running costs.

Two discounting conventions are reported:
  monthly  revenue and costs discounted at the end of each month,
           capital at the start of its launch month
  yearly   each year's cash summed and discounted at the end of the year,
           capital at the start of its launch year
"""
import numpy as np

from .core import out, result, safe_divide


# ---------------------------------------------------------------------------
# Lifetime results
# ---------------------------------------------------------------------------

@result
class Lifetime:
    gpu_hours: object = out('Lifetime GPU-hours', 'GPU-h', 'GPU-hours sold by the fleet over its life.',
                            basis='fleet')
    revenue: object = out('Lifetime revenue', '$', 'GPU-hours × market price, summed.', basis='fleet')
    running_costs: object = out('Lifetime running costs', '$',
                                'Operations (and electricity on the ground), summed.', basis='fleet')
    capital: object = out('Fleet Cost', '$',
                          'Cost to produce, launch and insure every spacecraft built (all spacecraft '
                          'together).', basis='fleet')
    tco: object = out('Fleet Total Cost of Ownership', '$', 'Fleet Cost + running costs (undiscounted).',
                      basis='fleet')
    cost_per_gpu_hour: object = out('Cost per GPU-hour', '$/GPU-h',
                                    'Total cost of ownership / lifetime GPU-hours. The main target.',
                                    basis='intensive')
    npv: object = out('NPV (monthly discounting)', '$',
                      'Discounted net cash, including capital as each cohort launches.', basis='fleet')
    npv_yearly: object = out('NPV (yearly discounting)', '$',
                             'Yearly net cash discounted at year ends; capital at the start of its year.',
                             basis='fleet')
    roi: object = out('Lifetime revenue / TCO', '', '', basis='intensive')
    payback: object = out('Payback time', 'yr',
                          'From the first launch until cumulative cash (after capital) turns positive. '
                          'NaN if never.', basis='intensive')
    breakeven_price: object = out('Break-even GPU-hour price (monthly)', '$/GPU-h',
                                  'Starting price (falling at the market rate) for NPV = 0, monthly discounting.',
                                  basis='intensive')
    breakeven_price_yearly: object = out('Break-even GPU-hour price (yearly)', '$/GPU-h',
                                         'As above with yearly discounting.', basis='intensive')
    customer_price: object = out('Customer GPU-hour price', '$/GPU-h',
                                 'Break-even price (monthly) / (1 − profit margin).', basis='intensive')



@result
class FinanceMonth:
    capital: object = out('Fleet Cost this month', '$', 'Spacecraft built and launched this month.',
                          basis='fleet')
    revenue: object = out('Revenue', '$', 'GPU-hours sold × this month\'s market price.', basis='fleet')
    running_costs: object = out('Running costs', '$', 'Operations (and electricity on the ground).',
                                basis='fleet')
    net_cash: object = out('Net cash flow', '$', 'Revenue − running costs − capital.', basis='fleet')
    cash: object = out('Cash position', '$', 'Cumulative net cash; crosses zero at payback.',
                       basis='fleet')
    npv: object = out('NPV to date', '$', 'Cumulative discounted net cash.', basis='fleet')


class Ledger:
    """Running totals of one site's cash flows (space or ground), per sample."""

    def __init__(self, n, discount_rate):
        self.i = discount_rate
        zero = lambda: np.zeros(n)           # noqa: E731
        self.capital, self.revenue, self.running = zero(), zero(), zero()
        self.costs = {}                       # running costs by type
        self.hours = zero()
        self.pv_capital, self.pv_running, self.pv_revenue, self.pv_priced = zero(), zero(), zero(), zero()
        self.cash = zero()
        self.payback_months = np.full(n, np.nan)
        # Yearly convention: this year's buffers, then discounted totals
        self.year = 0
        self.y_capital, self.y_running, self.y_revenue, self.y_priced = zero(), zero(), zero(), zero()
        self.yearly = {k: zero() for k in ('capital', 'running', 'revenue', 'priced')}

    def record_month(self, month, capital, gpu_hours, price, price_profile, costs):
        revenue = gpu_hours * price
        running = sum(costs.values())
        net = revenue - running - capital

        self.capital += capital
        self.revenue += revenue
        self.running += running
        self.hours += gpu_hours
        for name, value in costs.items():
            self.costs[name] = self.costs.get(name, 0.0) + value

        end = (1 + self.i) ** (-(month + 1) / 12)       # end of month
        start = (1 + self.i) ** (-month / 12)           # start of month: capital
        self.pv_capital += capital * start
        self.pv_running += running * end
        self.pv_revenue += revenue * end
        self.pv_priced += gpu_hours * price_profile * end

        # Payback: first time cumulative cash (after capital) turns ≥ 0
        before = self.cash.copy()
        self.cash += net
        turned = np.isnan(self.payback_months) & (before < 0) & (self.cash >= 0)
        self.payback_months = np.where(
            turned, month + np.clip(safe_divide(-before, self.cash - before), 0, 1),
            self.payback_months)

        # Yearly convention
        self.y_capital += capital
        self.y_running += running
        self.y_revenue += revenue
        self.y_priced += gpu_hours * price_profile
        if (month + 1) % 12 == 0:
            self.close_year()

        return FinanceMonth(capital=capital, revenue=revenue, running_costs=running,
                            net_cash=net, cash=self.cash.copy(),
                            npv=self.pv_revenue - self.pv_running - self.pv_capital)

    def close_year(self):
        end, start = (1 + self.i) ** -(self.year + 1), (1 + self.i) ** -self.year
        self.yearly['capital'] += self.y_capital * start
        self.yearly['running'] += self.y_running * end
        self.yearly['revenue'] += self.y_revenue * end
        self.yearly['priced'] += self.y_priced * end
        self.y_capital, self.y_running = np.zeros_like(self.y_capital), np.zeros_like(self.y_running)
        self.y_revenue, self.y_priced = np.zeros_like(self.y_revenue), np.zeros_like(self.y_priced)
        self.year += 1

    def summarise(self, profit_margin):
        if np.any(self.y_capital + self.y_running + self.y_revenue):   # partial final year
            self.close_year()
        tco = self.capital + self.running
        breakeven = safe_divide(self.pv_capital + self.pv_running, self.pv_priced)
        y = self.yearly
        return Lifetime(
            gpu_hours=self.hours, revenue=self.revenue, running_costs=self.running,
            capital=self.capital, tco=tco, cost_per_gpu_hour=safe_divide(tco, self.hours),
            npv=self.pv_revenue - self.pv_running - self.pv_capital,
            npv_yearly=y['revenue'] - y['running'] - y['capital'],
            roi=safe_divide(self.revenue, tco),
            payback=self.payback_months / 12,
            breakeven_price=breakeven,
            breakeven_price_yearly=safe_divide(y['capital'] + y['running'], y['priced']),
            customer_price=breakeven / (1 - profit_margin),
        )


# ---------------------------------------------------------------------------
# Where the GPU-hour cost comes from
# ---------------------------------------------------------------------------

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


def space_breakdown(craft, capital, ledger, fleet_size):
    """Each part's fleet cost / fleet GPU-hours; the parts sum to the total."""
    per_hour = safe_divide(fleet_size, ledger.hours)          # × per-spacecraft cost
    f = capital.manufacturing_factor
    return SpaceBreakdown(
        compute=capital.compute * per_hour,
        solar=craft.solar.cost * f * per_hour,
        thermal=craft.thermal.cost * f * per_hour,
        structure=craft.bus.structure_cost * f * per_hour,
        bus=craft.bus.cost * f * per_hour,
        launch=capital.launch * per_hour,
        insurance=capital.insurance * per_hour,
        operations=safe_divide(ledger.costs['operations'], ledger.hours),
    )


def ground_breakdown(capital, ledger, fleet_size):
    per_hour = safe_divide(fleet_size, ledger.hours)
    return GroundBreakdown(
        compute=capital.compute * per_hour,
        facility=capital.facility * per_hour,
        electricity=safe_divide(ledger.costs['electricity'], ledger.hours),
        operations=safe_divide(ledger.costs['operations'], ledger.hours),
    )


@result
class Comparison:
    cost_ratio: object = out('Cost per GPU-hour, space / ground', '',
                             'Below 1 means space is cheaper.', basis='intensive')
    breakeven_ratio: object = out('Break-even price, space / ground', '',
                                  'Below 1 means space can undercut the ground.', basis='intensive')
    npv_advantage: object = out('NPV advantage, space − ground', '$',
                                'Positive means space is the better investment (monthly discounting).',
                                basis='fleet')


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
