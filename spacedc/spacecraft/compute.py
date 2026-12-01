"""Compute racks: how many fit in the power budget, and what they weigh and cost."""
import numpy as np

from ..core import out, result


@result
class Compute:
    available_power: object = out('Power available for compute, BOL', 'W',
                                  '(Solar − overhead) / (1 + cooling fraction).')
    racks: object = out('Racks', '', 'Whole racks the solar power can run.')
    power: object = out('Compute power, BOL', 'W', 'Racks × rack power.')
    gpus: object = out('GPUs', '', 'Racks × GPUs per rack.')
    gpu_memory: object = out('GPU memory', 'TB', 'Racks × GPU memory per rack.')
    cpu_memory: object = out('CPU memory', 'TB', 'Racks × CPU memory per rack.')
    cooling_power: object = out('Cooling loop power, BOL', 'W', 'Compute power × cooling fraction.')
    heat_load: object = out('Heat to reject, BOL', 'W',
                            'Compute + cooling + overhead power. All electrical power becomes heat.')
    mass: object = out('Compute mass', 'kg', 'Racks × rack mass.')
    volume: object = out('Compute volume', 'm³', 'Racks × rack volume.')
    cost: object = out('Initial compute cost', '$',
                      'Racks × rack list price, before fleet learning (see capital cost).')


def available_power(solar_power, overhead_power, cooling_fraction):
    """Power left for compute after the overhead and the cooling loop."""
    return np.maximum(solar_power - overhead_power, 0) / (1 + cooling_fraction)


def size_racks(solar_power, cooling, p, overhead_power, costs):
    """p: params.spacecraft.compute; cooling: thermal.CoolingLoop"""
    available = available_power(solar_power, overhead_power, cooling.power_fraction)
    racks = np.floor(available / p.rack_power)
    power = racks * p.rack_power
    cooling_power = power * cooling.power_fraction
    return Compute(
        available_power=available,
        racks=racks,
        power=power,
        gpus=racks * p.gpus_per_rack,
        gpu_memory=racks * p.rack_gpu_memory,
        cpu_memory=racks * p.rack_cpu_memory,
        cooling_power=cooling_power,
        heat_load=power + cooling_power + overhead_power,
        mass=racks * p.rack_mass,
        volume=racks * rack_volume(p),
        cost=racks * costs.rack_price,
    )


def rack_volume(p):
    return p.rack_height * p.rack_width * p.rack_depth
