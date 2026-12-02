"""Monthly running costs, and the ground data centre's operations.

The ground data centre is built on the same schedule as the space fleet,
with the same compute per spacecraft-equivalent. Failed GPUs are replaced,
so everything runs until the end of its life.
"""
from .core import HOURS_PER_MONTH


def space_costs(craft, p, in_service, spacecraft_value, launch_insurance):
    """Operations costs in orbit this month.

    launch_insurance   one-off premium for this month's launches
    in-orbit insurance annual premium × Spacecraft Cost, charged monthly
    ground control     per GW of compute in service
    """
    gw = craft.compute.power / 1e9
    o = p.economics.operations
    return {'launch_insurance': launch_insurance,
            'in_orbit_insurance': o.in_orbit_insurance_rate / 12 * spacecraft_value * in_service,
            'ground_control': o.operations_cost * gw / 12 * in_service}


def ground_costs(craft, p, active):
    """Running costs this month for `active` ground equivalents."""
    gw = craft.compute.power / 1e9
    kwh = craft.compute.power / 1e3 * HOURS_PER_MONTH * p.economics.ground.pue
    return {'ground_control': p.economics.operations.operations_cost * gw / 12 * active,
            'electricity': kwh * p.economics.ground.electricity_price * active}


def ground_gpu_hours(craft, p, active):
    return craft.compute.gpus * HOURS_PER_MONTH * p.economics.market.utilisation * active
