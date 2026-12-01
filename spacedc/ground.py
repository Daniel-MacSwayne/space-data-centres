"""Monthly operations of the equivalent ground data centre (same compute)."""
from .core import HOURS_PER_MONTH
from .operations import Operations


def get_ground_operations(craft, p, clock):
    """Failed GPUs are replaced on the ground, so everything keeps running."""
    gpu_hours = (craft.compute.gpus * HOURS_PER_MONTH * p.operations.utilisation
                 * clock.active)
    return Operations(spacecraft_alive_fraction=1.0, gpus_alive_fraction=1.0,
                      running_fraction=1.0, gpu_hours=gpu_hours)


def get_ground_costs(craft, p, clock):
    """Running costs this month: operations + electricity."""
    gw = craft.compute.power / 1e9
    operations = p.operations.operations_cost * gw / 12 * clock.active
    kwh = craft.compute.power / 1e3 * HOURS_PER_MONTH * p.ground.pue
    electricity = kwh * p.ground.electricity_price * clock.active
    return {'operations': operations, 'electricity': electricity}


def get_space_costs(craft, p, clock):
    """Running costs in orbit this month: operations only (sunlight is free)."""
    gw = craft.compute.power / 1e9
    return {'operations': p.operations.operations_cost * gw / 12 * clock.active}
