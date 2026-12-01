"""Monthly running costs, and the ground data centre's operations.

The ground data centre is built on the same schedule as the space fleet,
with the same compute per spacecraft-equivalent. Failed GPUs are replaced,
so everything runs until the end of its life.
"""
from .core import HOURS_PER_MONTH


def space_costs(craft, p, active):
    """Running costs this month for `active` spacecraft: operations only."""
    gw = craft.compute.power / 1e9
    return {'operations': p.economics.unit_costs.operations_cost * gw / 12 * active}


def ground_costs(craft, p, active):
    """Running costs this month for `active` ground equivalents."""
    gw = craft.compute.power / 1e9
    kwh = craft.compute.power / 1e3 * HOURS_PER_MONTH * p.economics.ground.pue
    return {'operations': p.economics.unit_costs.operations_cost * gw / 12 * active,
            'electricity': kwh * p.economics.ground.electricity_price * active}


def ground_gpu_hours(craft, p, active):
    return craft.compute.gpus * HOURS_PER_MONTH * p.economics.market.utilisation * active
