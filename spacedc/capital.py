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
    manufacturing_factor: object = out('Manufacturing learning factor', '',
                                       'Average unit cost / first-unit cost, over every spacecraft built.',
                                       basis='intensive')
    launch_factor: object = out('Launch learning factor', '',
                                'Average launch price / first launch price.', basis='intensive')
    hardware: object = out('Spacecraft hardware cost (with learning)', '$',
                           'Solar + radiators + structure + bus, average per spacecraft built.')
    compute: object = out('Rack cost (with learning)', '$',
                          'Racks, average per spacecraft built (vertically integrated supply chain).')
    launch: object = out('Launch cost', '$', 'Average launch cost per spacecraft built.')
    insurance: object = out('Insurance cost', '$',
                            'Insurance rate × (spacecraft + launch), paid once at launch.')
    total: object = out('Capital cost, space', '$', 'Average per spacecraft built: hardware + racks + launch + insurance.')


@result
class GroundCapital:
    compute: object = out('Compute cost, ground', '$',
                          'The same racks as the spacecraft, at list price (no learning).')
    facility: object = out('Facility cost, ground', '$',
                           'Facility cost per GW × compute power.')
    total: object = out('Capital cost, ground', '$', 'Racks + facility, per spacecraft-equivalent.')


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
        self.insurance = np.zeros(n)
        self.launch_cost = np.zeros(n)

    def build(self, count):
        """Capital spent this month on `count` new spacecraft (space)."""
        p, craft = self.p, self.craft
        f = p.fleet
        launches = safe_divide(count, self.per_launch)
        launches = np.where(np.isfinite(launches), launches, 0)
        units = (cumulative_learning(self.built + count, f.manufacturing_learning_rate, f.learning_floor)
                 - cumulative_learning(self.built, f.manufacturing_learning_rate, f.learning_floor))
        launch_units = (cumulative_learning(self.launched + launches, f.launch_learning_rate, f.learning_floor)
                        - cumulative_learning(self.launched, f.launch_learning_rate, f.learning_floor))
        hardware = craft.totals.cost * units                   # hardware + racks, learned
        launch_cost = p.launch.price * launch_units
        insurance = p.launch.insurance_rate * (hardware + launch_cost)

        self.built += count
        self.launched += launches
        self.units += units
        self.launch_units += launch_units
        self.launch_cost += launch_cost
        self.insurance += insurance
        return hardware + launch_cost + insurance

    def summarise(self):
        """Average capital per spacecraft built."""
        craft = self.craft
        f = safe_divide(self.units, self.built)
        hardware = craft.totals.hardware_cost * f
        racks = craft.compute.cost * f
        launch = safe_divide(self.launch_cost, self.built)
        insurance = safe_divide(self.insurance, self.built)
        return SpaceCapital(manufacturing_factor=f,
                            launch_factor=safe_divide(self.launch_units, self.launched),
                            hardware=hardware, compute=racks, launch=launch,
                            insurance=insurance, total=hardware + racks + launch + insurance)


def ground_capital(craft, p):
    """A ground data centre with the same compute as one spacecraft."""
    facility = p.ground.facility_cost * craft.compute.power / 1e9
    return GroundCapital(compute=craft.compute.cost, facility=facility,
                         total=craft.compute.cost + facility)


@result
class Capital:
    space: SpaceCapital
    ground: GroundCapital
