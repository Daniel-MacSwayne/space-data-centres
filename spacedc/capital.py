"""Capital cost, month by month, with learning on cumulative production.

Wright's law: the k-th unit ever built costs (first-unit cost) × k^log2(rate),
but never less than the learning floor. The spacecraft built in a month cost
the next slice of that curve, so later spacecraft (replacements included) are
cheaper. The same applies to launches.
"""
import numpy as np

from .core import out, result, safe_divide
from .fleet import cumulative_learning


@result
class SpaceCapital:
    manufacturing_factor: object = out('Manufacturing scale factor', '',
                                       'Average unit cost / first-unit cost, over every spacecraft built.',
                                       basis='intensive')
    launch_factor: object = out('Launch scale factor', '',
                                'Average launch price / first launch price.', basis='intensive')
    hardware: object = out('Spacecraft hardware cost', '$',
                           'Solar + radiators + structure + bus, average per spacecraft built, '
                           'after scale efficiency.')
    compute: object = out('Spacecraft rack cost', '$',
                          'Racks, average per spacecraft built, after scale efficiency '
                          '(vertically integrated supply chain).')
    spacecraft: object = out('Spacecraft Cost', '$',
                             'What it costs to make one spacecraft: hardware + racks, average per '
                             'spacecraft built, after scale efficiency. Excludes launch and operations.')
    launch: object = out('Launch Cost per spacecraft', '$', 'Average launch cost per spacecraft built.')
    total: object = out('Capital per spacecraft', '$',
                        'Spacecraft Cost + Launch Cost: everything paid to put one in orbit, '
                        'before operations.')


@result
class GroundCapital:
    compute: object = out('Compute cost, ground', '$',
                          'The same racks as the spacecraft, at list price (no learning).')
    facility: object = out('Facility cost, ground', '$',
                           'Facility cost per GW × compute power.')
    total: object = out('Ground Cost per spacecraft-equivalent', '$',
                        'Racks + facility for the same compute as one spacecraft.')


class Builder:
    """Tracks cumulative production and launches, and prices each month's build."""

    def __init__(self, craft, launch, p):
        self.craft, self.p = craft, p
        self.per_launch = launch.spacecraft_per_launch
        n = p.n
        self.built = np.zeros(n)              # spacecraft built so far
        self.launched = np.zeros(n)           # launches so far
        self.units = np.zeros(n)              # Σ learning factor over spacecraft built
        self.launch_units = np.zeros(n)       # Σ learning factor over launches
        self.manufacturing = np.zeros(n)
        self.launch_cost = np.zeros(n)

    def build(self, count):
        """Cost of this month's `count` new spacecraft: manufacturing, launch, and
        the one-off launch insurance premium (an operations cost)."""
        p, craft = self.p, self.craft
        f = p.economics.scale_efficiency
        launches = safe_divide(count, self.per_launch)
        launches = np.where(np.isfinite(launches), launches, 0)
        units = (cumulative_learning(self.built + count, f.manufacturing_learning_rate, f.learning_floor)
                 - cumulative_learning(self.built, f.manufacturing_learning_rate, f.learning_floor))
        launch_units = (cumulative_learning(self.launched + launches, f.launch_learning_rate, f.learning_floor)
                        - cumulative_learning(self.launched, f.launch_learning_rate, f.learning_floor))
        manufacturing = craft.totals.cost * units               # hardware + racks, after learning
        launch_cost = p.economics.unit_costs.launch_price * launch_units

        self.built += count
        self.launched += launches
        self.units += units
        self.launch_units += launch_units
        self.manufacturing += manufacturing
        self.launch_cost += launch_cost
        return {'manufacturing': manufacturing, 'launch': launch_cost}, \
            p.economics.operations.launch_insurance_rate * (manufacturing + launch_cost)

    @property
    def average_spacecraft_cost(self):
        """Average manufacturing cost of the spacecraft built so far."""
        return safe_divide(self.manufacturing, self.built)

    def summarise(self):
        """Averages per spacecraft built."""
        craft = self.craft
        f = safe_divide(self.units, self.built)
        hardware = craft.totals.hardware_cost * f
        racks = craft.compute.cost * f
        launch = safe_divide(self.launch_cost, self.built)
        return SpaceCapital(manufacturing_factor=f,
                            launch_factor=safe_divide(self.launch_units, self.launched),
                            hardware=hardware, compute=racks, spacecraft=hardware + racks,
                            launch=launch, total=hardware + racks + launch)


def ground_capital(craft, p):
    """A ground data centre with the same compute as one spacecraft."""
    facility = p.economics.ground.facility_cost * craft.compute.power / 1e9
    return GroundCapital(compute=craft.compute.cost, facility=facility,
                         total=craft.compute.cost + facility)


@result
class Capital:
    space: SpaceCapital
    ground: GroundCapital
