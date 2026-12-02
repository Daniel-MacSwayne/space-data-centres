"""Fleet cash flows, recorded month by month, and the lifetime results.

Costs are kept in two kinds:
  capital     what it takes to make and launch: manufacturing and launch
              (racks and facility on the ground), paid as spacecraft launch
  operations  what it takes to run: launch insurance (one-off), in-orbit
              insurance, ground control (and electricity on the ground)
Total cost of ownership = capital + operations, over the simulation.

Pricing is cost-plus: the loop records costs and GPU-hours; at the end the
break-even price is found (NPV is linear in price), and the GPU-hour price is
set to break-even × the sell price multiple. Revenue, cash, NPV and payback
follow from that price, so every valid sample makes a profit.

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
    revenue: object = out('Lifetime revenue', '$', 'GPU-hours × GPU-hour price, summed.', basis='fleet')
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
                      'Discounted net cash, including capital as each spacecraft launches. '
                      '≥ 0 by construction (cost-plus pricing).', basis='fleet')
    npv_yearly: object = out('NPV (yearly discounting)', '$',
                             'Yearly net cash discounted at year ends; capital at the start of its year.',
                             basis='fleet')
    roi: object = out('Lifetime revenue / TCO', '', '', basis='intensive')
    payback: object = out('Payback time', 'yr',
                          'From the first launch until cumulative cash turns positive. NaN if never.',
                          basis='intensive')
    breakeven_price: object = out('Break-even GPU-hour price', '$/GPU-h',
                                  'Price for new hardware (each satellite\'s price then falls with its age) '
                                  'at which NPV = 0, monthly discounting. The key result: the lowest price '
                                  'that pays for everything.',
                                  basis='intensive')
    breakeven_price_yearly: object = out('Break-even GPU-hour price (yearly)', '$/GPU-h',
                                         'As above with yearly discounting.', basis='intensive')
    price: object = out('GPU-hour price', '$/GPU-h',
                        'Sell price for new hardware = break-even × sell price multiple (cost-plus).',
                        basis='intensive')


@result
class FinanceMonth:
    capital: object = out('Capital this month', '$',
                          'Making and launching this month\'s spacecraft.', basis='fleet')
    revenue: object = out('Revenue', '$', 'GPU-hours sold × this month\'s GPU-hour price.', basis='fleet')
    operations: object = out('Operations cost', '$',
                             'Insurance and ground control (and electricity on the ground).', basis='fleet')
    net_cash: object = out('Net cash flow', '$', 'Revenue − operations − capital.', basis='fleet')
    cash: object = out('Cash position', '$', 'Cumulative net cash; crosses zero at payback.',
                       basis='fleet')
    npv: object = out('NPV to date', '$', 'Cumulative discounted net cash.', basis='fleet')


class Ledger:
    """One site's costs and GPU-hours (space or ground), month by month.

    Revenue is not known until the end (cost-plus pricing), so the monthly
    series are kept and settled in `settle`.
    """

    def __init__(self, n_months, n, discount_rate):
        self.i = discount_rate
        self.months = np.arange(n_months)
        shape = (n_months, n)
        self.capital, self.operations = np.zeros(shape), np.zeros(shape)
        self.hours, self.priced = np.zeros(shape), np.zeros(shape)   # priced: × price relative to new
        self.items = {}                        # every capital and operations item, summed

    def record_month(self, month, capital, gpu_hours, priced_hours, costs):
        """capital, costs: {item: amount this month}; priced_hours: GPU-hours ×
        each satellite's price relative to new hardware (falls with age)."""
        for name, value in {**capital, **costs}.items():
            self.items[name] = self.items.get(name, 0.0) + value
        self.capital[month] = sum(capital.values())
        self.operations[month] = sum(costs.values())
        self.hours[month] = gpu_hours
        self.priced[month] = priced_hours

    def _discount(self):
        m = self.months[:, None]
        return (1 + self.i) ** (-(m + 1) / 12), (1 + self.i) ** (-m / 12)   # end, start of month

    def breakeven(self):
        """Starting price that makes NPV zero (NPV is linear in price)."""
        end, start = self._discount()
        pv_costs = (self.capital * start).sum(0) + (self.operations * end).sum(0)
        return safe_divide(pv_costs, (self.priced * end).sum(0))

    def settle(self, multiple):
        """Set the price (break-even × multiple); return lifetime results and
        the monthly finance series."""
        end, start = self._discount()
        breakeven = self.breakeven()
        price = breakeven * multiple
        revenue = price * self.priced
        net = revenue - self.operations - self.capital
        discounted = revenue * end - self.operations * end - self.capital * start
        cash = np.cumsum(net, axis=0)

        # Payback: first month cumulative cash turns ≥ 0 (interpolated)
        positive = cash >= 0
        first = np.argmax(positive, axis=0)
        cols = np.arange(cash.shape[1])
        before = np.where(first > 0, cash[np.maximum(first - 1, 0), cols], 0)
        fraction = np.clip(safe_divide(-before, cash[first, cols] - before), 0, 1)
        payback = np.where(positive.any(axis=0) & (first > 0), (first + fraction) / 12, np.nan)

        # Yearly convention
        starts = np.arange(0, len(self.months), 12)
        years = np.arange(len(starts))[:, None]
        y_end, y_start = (1 + self.i) ** -(years + 1), (1 + self.i) ** -years
        yearly = lambda x: np.add.reduceat(x, starts, axis=0)            # noqa: E731
        y_costs = (yearly(self.capital) * y_start).sum(0) + (yearly(self.operations) * y_end).sum(0)
        y_priced = (yearly(self.priced) * y_end).sum(0)

        capital, operations, hours = self.capital.sum(0), self.operations.sum(0), self.hours.sum(0)
        tco = capital + operations
        lifetime = Lifetime(
            gpu_hours=hours, revenue=revenue.sum(0), capital=capital, operations=operations,
            tco=tco, cost_per_gpu_hour=safe_divide(tco, hours),
            npv=discounted.sum(0), npv_yearly=price * y_priced - y_costs,
            roi=safe_divide(revenue.sum(0), tco), payback=payback,
            breakeven_price=breakeven, breakeven_price_yearly=safe_divide(y_costs, y_priced),
            price=price,
        )
        monthly = FinanceMonth(capital=self.capital, revenue=revenue, operations=self.operations,
                               net_cash=net, cash=cash, npv=np.cumsum(discounted, axis=0))
        return lifetime, monthly, price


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
    h = ledger.hours.sum(0)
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
    h = ledger.hours.sum(0)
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
