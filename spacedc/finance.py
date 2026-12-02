"""Fleet cash flows, recorded month by month, and the lifetime results.

Costs are kept in two kinds:
  capital     what it takes to make and launch: manufacturing and launch
              (racks and facility on the ground), paid as spacecraft launch
  operations  what it takes to run: launch insurance (one-off), in-orbit
              insurance, ground control (and electricity on the ground)
Total cost of ownership = capital + operations, over the simulation.

Two discounting conventions are reported:
  monthly  revenue and operations discounted at the end of each month,
           capital at the start of its launch month
  yearly   each year's cash summed and discounted at the end of the year,
           capital at the start of its launch year
"""
import numpy as np

from .core import out, result, safe_divide


# ---------------------------------------------------------------------------
# Lifetime results (for space, and for the ground comparison)
# ---------------------------------------------------------------------------

@result
class Lifetime:
    gpu_hours: object = out('Lifetime GPU-hours', 'GPU-h',
                            'GPU-hours sold by the fleet over the simulation.', basis='fleet')
    revenue: object = out('Lifetime revenue', '$', 'GPU-hours × market price, summed.', basis='fleet')
    capital: object = out('Fleet Capital', '$',
                          'Making and launching every spacecraft built (racks and facility on the ground).',
                          basis='fleet')
    operations: object = out('Fleet Operations Cost', '$',
                             'Insurance and ground control (and electricity on the ground) over the simulation.',
                             basis='fleet')
    tco: object = out('Fleet Total Cost of Ownership', '$',
                      'Fleet Capital + Fleet Operations Cost (undiscounted).', basis='fleet')
    cost_per_gpu_hour: object = out('Cost per GPU-hour', '$/GPU-h',
                                    'Total cost of ownership / lifetime GPU-hours. The main target.',
                                    basis='intensive')
    npv: object = out('NPV (monthly discounting)', '$',
                      'Discounted net cash, including capital as each spacecraft launches.', basis='fleet')
    npv_yearly: object = out('NPV (yearly discounting)', '$',
                             'Yearly net cash discounted at year ends; capital at the start of its year.',
                             basis='fleet')
    roi: object = out('Lifetime revenue / TCO', '', '', basis='intensive')
    payback: object = out('Payback time', 'yr',
                          'From the first launch until cumulative cash turns positive. NaN if never.',
                          basis='intensive')
    breakeven_price: object = out('Break-even GPU-hour price (monthly)', '$/GPU-h',
                                  'Starting price (falling at the market rate) for NPV = 0, monthly discounting.',
                                  basis='intensive')
    breakeven_price_yearly: object = out('Break-even GPU-hour price (yearly)', '$/GPU-h',
                                         'As above with yearly discounting.', basis='intensive')
    customer_price: object = out('Customer GPU-hour price', '$/GPU-h',
                                 'Break-even price (monthly) / (1 − profit margin).', basis='intensive')


@result
class FinanceMonth:
    capital: object = out('Capital this month', '$',
                          'Making and launching this month\'s spacecraft.', basis='fleet')
    revenue: object = out('Revenue', '$', 'GPU-hours sold × this month\'s market price.', basis='fleet')
    operations: object = out('Operations cost', '$',
                             'Insurance and ground control (and electricity on the ground).', basis='fleet')
    net_cash: object = out('Net cash flow', '$', 'Revenue − operations − capital.', basis='fleet')
    cash: object = out('Cash position', '$', 'Cumulative net cash; crosses zero at payback.',
                       basis='fleet')
    npv: object = out('NPV to date', '$', 'Cumulative discounted net cash.', basis='fleet')


class Ledger:
    """Running totals of one site's cash flows (space or ground), per sample."""

    def __init__(self, n, discount_rate):
        self.i = discount_rate
        zero = lambda: np.zeros(n)            # noqa: E731
        self.capital, self.revenue, self.operations, self.hours = zero(), zero(), zero(), zero()
        self.items = {}                        # every capital and operations item, summed
        self.pv_capital, self.pv_operations, self.pv_revenue, self.pv_priced = zero(), zero(), zero(), zero()
        self.cash = zero()
        self.payback_months = np.full(n, np.nan)
        self.year = 0
        self.this_year = {k: zero() for k in ('capital', 'operations', 'revenue', 'priced')}
        self.yearly = {k: zero() for k in ('capital', 'operations', 'revenue', 'priced')}

    def record_month(self, month, capital, gpu_hours, price, price_profile, costs):
        """capital, costs: {item: amount this month}"""
        for name, value in {**capital, **costs}.items():
            self.items[name] = self.items.get(name, 0.0) + value
        capital = sum(capital.values())
        operations = sum(costs.values())
        revenue = gpu_hours * price
        net = revenue - operations - capital

        self.capital += capital
        self.operations += operations
        self.revenue += revenue
        self.hours += gpu_hours

        end = (1 + self.i) ** (-(month + 1) / 12)       # end of month
        start = (1 + self.i) ** (-month / 12)           # start of month: capital
        self.pv_capital += capital * start
        self.pv_operations += operations * end
        self.pv_revenue += revenue * end
        self.pv_priced += gpu_hours * price_profile * end

        # Payback: first time cumulative cash turns ≥ 0
        before = self.cash.copy()
        self.cash += net
        turned = np.isnan(self.payback_months) & (before < 0) & (self.cash >= 0)
        self.payback_months = np.where(
            turned, month + np.clip(safe_divide(-before, self.cash - before), 0, 1),
            self.payback_months)

        # Yearly convention
        for key, value in (('capital', capital), ('operations', operations), ('revenue', revenue),
                           ('priced', gpu_hours * price_profile)):
            self.this_year[key] += value
        if (month + 1) % 12 == 0:
            self.close_year()

        return FinanceMonth(capital=capital, revenue=revenue, operations=operations,
                            net_cash=net, cash=self.cash.copy(),
                            npv=self.pv_revenue - self.pv_operations - self.pv_capital)

    def close_year(self):
        end, start = (1 + self.i) ** -(self.year + 1), (1 + self.i) ** -self.year
        for key, value in self.this_year.items():
            self.yearly[key] += value * (start if key == 'capital' else end)
            self.this_year[key] = np.zeros_like(value)
        self.year += 1

    def summarise(self, profit_margin):
        if any(np.any(v) for v in self.this_year.values()):      # partial final year
            self.close_year()
        tco = self.capital + self.operations
        breakeven = safe_divide(self.pv_capital + self.pv_operations, self.pv_priced)
        y = self.yearly
        return Lifetime(
            gpu_hours=self.hours, revenue=self.revenue, capital=self.capital,
            operations=self.operations, tco=tco, cost_per_gpu_hour=safe_divide(tco, self.hours),
            npv=self.pv_revenue - self.pv_operations - self.pv_capital,
            npv_yearly=y['revenue'] - y['operations'] - y['capital'],
            roi=safe_divide(self.revenue, tco),
            payback=self.payback_months / 12,
            breakeven_price=breakeven,
            breakeven_price_yearly=safe_divide(y['capital'] + y['operations'], y['priced']),
            customer_price=breakeven / (1 - profit_margin),
        )


# ---------------------------------------------------------------------------
# Every cost item, as a fleet total over the simulation
# ---------------------------------------------------------------------------

@result
class SpaceCosts:
    manufacturing: object = out('Fleet Cost', '$',
                                'Making every spacecraft built (hardware + racks, after scale efficiency). '
                                'Per Spacecraft = Spacecraft Cost.', basis='fleet')
    launch: object = out('Fleet Launch Cost', '$', 'Launching every spacecraft built.', basis='fleet')
    launch_insurance: object = out('Fleet launch insurance', '$', 'One-off premiums at launch.', basis='fleet')
    in_orbit_insurance: object = out('Fleet in-orbit insurance', '$', 'Annual premiums while in service.',
                                     basis='fleet')
    ground_control: object = out('Fleet ground control and operations', '$', '', basis='fleet')


@result
class GroundCosts:
    racks: object = out('Ground rack cost', '$', 'Racks at list price.', basis='fleet')
    facility: object = out('Ground facility cost', '$', 'Buildings, grid connection, cooling plant.',
                           basis='fleet')
    electricity: object = out('Ground electricity cost', '$', '', basis='fleet')
    ground_control: object = out('Ground operations cost', '$', '', basis='fleet')


def space_costs(ledger):
    i = ledger.items
    return SpaceCosts(manufacturing=i['manufacturing'], launch=i['launch'],
                      launch_insurance=i['launch_insurance'],
                      in_orbit_insurance=i['in_orbit_insurance'], ground_control=i['ground_control'])


def ground_costs(ledger):
    i = ledger.items
    return GroundCosts(racks=i['racks'], facility=i['facility'], electricity=i['electricity'],
                       ground_control=i['ground_control'])


# ---------------------------------------------------------------------------
# Where the GPU-hour cost comes from
# ---------------------------------------------------------------------------

@result
class SpaceBreakdown:
    compute: object = out('GPU-hour cost from racks', '$/GPU-h', '', basis='intensive')
    solar: object = out('GPU-hour cost from solar panels', '$/GPU-h', '', basis='intensive')
    thermal: object = out('GPU-hour cost from radiators', '$/GPU-h', '', basis='intensive')
    structure: object = out('GPU-hour cost from structure', '$/GPU-h', '', basis='intensive')
    bus: object = out('GPU-hour cost from bus', '$/GPU-h', '', basis='intensive')
    launch: object = out('GPU-hour cost from launch', '$/GPU-h', '', basis='intensive')
    launch_insurance: object = out('GPU-hour cost from launch insurance', '$/GPU-h', '', basis='intensive')
    in_orbit_insurance: object = out('GPU-hour cost from in-orbit insurance', '$/GPU-h', '',
                                     basis='intensive')
    ground_control: object = out('GPU-hour cost from ground control', '$/GPU-h', '', basis='intensive')


@result
class GroundBreakdown:
    compute: object = out('GPU-hour cost from racks, ground', '$/GPU-h', '', basis='intensive')
    facility: object = out('GPU-hour cost from facility, ground', '$/GPU-h', '', basis='intensive')
    electricity: object = out('GPU-hour cost from electricity, ground', '$/GPU-h', '', basis='intensive')
    ground_control: object = out('GPU-hour cost from operations, ground', '$/GPU-h', '', basis='intensive')


def space_breakdown(craft, ledger):
    """Each cost item / fleet GPU-hours; the items sum to the cost per GPU-hour.
    Manufacturing is split into parts in proportion to their first-unit cost."""
    h = ledger.hours
    i = ledger.items
    share = lambda part: safe_divide(part, craft.totals.cost)          # noqa: E731
    mfg = safe_divide(i['manufacturing'], h)
    return SpaceBreakdown(
        compute=mfg * share(craft.compute.cost), solar=mfg * share(craft.solar.cost),
        thermal=mfg * share(craft.thermal.cost), structure=mfg * share(craft.bus.structure_cost),
        bus=mfg * share(craft.bus.cost),
        launch=safe_divide(i['launch'], h),
        launch_insurance=safe_divide(i['launch_insurance'], h),
        in_orbit_insurance=safe_divide(i['in_orbit_insurance'], h),
        ground_control=safe_divide(i['ground_control'], h),
    )


def ground_breakdown(ledger):
    h = ledger.hours
    i = ledger.items
    return GroundBreakdown(compute=safe_divide(i['racks'], h), facility=safe_divide(i['facility'], h),
                           electricity=safe_divide(i['electricity'], h),
                           ground_control=safe_divide(i['ground_control'], h))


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
class Costs:
    space: SpaceCosts
    ground: GroundCosts


@result
class Breakdown:
    space: SpaceBreakdown
    ground: GroundBreakdown
