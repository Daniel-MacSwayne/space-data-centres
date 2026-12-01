"""Upfront (capital) cost: per spacecraft on average across the fleet, and
for the equivalent ground data centre."""
import numpy as np

from .core import out, result, safe_divide
from .fleet import average_learning_factor, launches_needed


@result
class SpaceCapital:
    manufacturing_factor: object = out('Manufacturing learning factor', '',
                                       'Average unit cost / first-unit cost across the fleet.',
                                       basis='intensive')
    launches: object = out('Launches', 'launches', 'Whole launches for the whole fleet.',
                           basis='fleet')
    launch_factor: object = out('Launch learning factor', '',
                                'Average launch price / first launch price.', basis='intensive')
    hardware: object = out('Spacecraft hardware cost (with learning)', '$',
                           'Solar + radiators + structure + bus, after learning.')
    compute: object = out('Rack cost (with learning)', '$',
                          'Racks after learning (vertically integrated supply chain).')
    launch: object = out('Launch cost', '$',
                         "Spacecraft's share of the fleet's launches, after learning.")
    insurance: object = out('Insurance cost', '$',
                            'Insurance rate × (spacecraft + launch), paid once at launch.')
    total: object = out('Capital cost, space', '$', 'Hardware + racks + launch + insurance.')


@result
class GroundCapital:
    compute: object = out('Compute cost, ground', '$',
                          'The same racks as the spacecraft, at list price (no learning).')
    facility: object = out('Facility cost, ground', '$',
                           'Facility cost per GW × compute power.')
    total: object = out('Capital cost, ground', '$', 'Racks + facility.')


def space_capital(craft, launch, p, size):
    """Capital cost of one spacecraft, averaged over a fleet of `size` built."""
    floor = p.fleet.learning_floor
    manufacturing = average_learning_factor(size, p.fleet.manufacturing_learning_rate, floor)
    n_launches = launches_needed(size, launch.spacecraft_per_launch)
    launch_factor = np.where(np.isfinite(n_launches),
                             average_learning_factor(np.nan_to_num(n_launches, posinf=1),
                                                     p.fleet.launch_learning_rate, floor), np.nan)
    hardware = craft.totals.hardware_cost * manufacturing
    racks = craft.compute.cost * manufacturing
    launch_cost = safe_divide(n_launches * p.launch.price * launch_factor, size)
    insured = hardware + racks + launch_cost
    insurance = p.launch.insurance_rate * insured
    return SpaceCapital(manufacturing_factor=manufacturing, launches=n_launches,
                        launch_factor=launch_factor, hardware=hardware,
                        compute=racks, launch=launch_cost,
                        insurance=insurance, total=insured + insurance)


def ground_capital(craft, p):
    """A ground data centre with the same compute as the spacecraft."""
    facility = p.ground.facility_cost * craft.compute.power / 1e9
    return GroundCapital(compute=craft.compute.cost, facility=facility,
                         total=craft.compute.cost + facility)


@result
class Capital:
    space: SpaceCapital
    ground: GroundCapital
