"""Monthly operations in orbit: degraded power, surviving GPUs, GPU-hours sold."""
from dataclasses import dataclass

import numpy as np

from .core import HOURS_PER_MONTH, safe_divide
from .spacecraft import compute, solar


@dataclass
class Clock:
    """Where we are in time for one month step."""
    month: int
    years: float        # time at the start of the month, in years
    active: object      # fraction of this month in service (0, partial or 1)


def get_clock(month, p):
    lifetime_months = p.operations.lifetime * 12
    return Clock(month=month, years=month / 12,
                 active=np.clip(lifetime_months - month, 0, 1))


@dataclass
class Power:
    solar: object             # array output this month, W
    available: object         # power left for compute, W
    running_fraction: object  # fraction of installed racks the power can run


def get_power(craft, p, clock):
    """Solar output degrades, so racks may have to be throttled late in life."""
    solar_now = solar.power_at(craft.solar, p.spacecraft.solar, clock.years)
    available = compute.available_power(solar_now, p.spacecraft.bus.overhead_power,
                                        craft.thermal.power_fraction)
    running = np.minimum(safe_divide(available, craft.compute.power), 1)
    return Power(solar=solar_now, available=available, running_fraction=running)


@dataclass
class Operations:
    gpus_alive_fraction: object   # GPUs not yet failed
    running_fraction: object      # of installed GPUs actually earning
    gpu_hours: object             # GPU-hours sold this month


def get_space_operations(craft, power, p, clock):
    """GPUs fail without repair; power limits how many can run."""
    alive = (1 - p.spacecraft.compute.gpu_failure_rate) ** clock.years
    running = power.running_fraction * alive
    gpu_hours = (craft.compute.gpus * HOURS_PER_MONTH * p.operations.utilisation
                 * running * clock.active)
    return Operations(gpus_alive_fraction=alive, running_fraction=running,
                      gpu_hours=gpu_hours)
