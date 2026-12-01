"""Launch: how many spacecraft fit on one Starship, and the cost share."""
import numpy as np

from .core import out, result, safe_divide
from .spacecraft.compute import rack_volume


@result
class Launch:
    racks_per_fairing: object = out('Racks per launch (volume limit)', '',
                                    'Racks that fit in the payload bay by volume.', basis='intensive')
    per_launch_by_mass: object = out('Spacecraft per launch (mass limit)', '',
                                     '0 means too heavy for one launch.', basis='intensive')
    per_launch_by_volume: object = out('Spacecraft per launch (volume limit)', '', '', basis='intensive')
    spacecraft_per_launch: object = out('Spacecraft per launch', '',
                                        'The tighter of the mass and volume limits.', basis='intensive')
    cost: object = out('Initial launch price share', '$',
                       'Launch price / spacecraft per launch, before learning and whole-launch '
                       'rounding (inf if it does not fit). See capital cost for the actual cost.')


def plan_launch(craft, p):
    """p: full parameter tree."""
    pl = p.launch
    bay_volume = np.pi * pl.fairing_diameter ** 2 / 4 * pl.fairing_length
    racks_per_fairing = np.floor(pl.packing_fraction * bay_volume
                                 / rack_volume(p.spacecraft.compute))
    by_mass = np.floor(pl.payload / craft.totals.mass)
    by_volume = np.floor(safe_divide(racks_per_fairing, craft.compute.racks))
    per_launch = np.minimum(by_mass, by_volume)
    return Launch(racks_per_fairing=racks_per_fairing, per_launch_by_mass=by_mass,
                  per_launch_by_volume=by_volume, spacecraft_per_launch=per_launch,
                  cost=safe_divide(p.economics.unit_costs.launch_price, per_launch))
