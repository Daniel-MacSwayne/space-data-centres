"""Put the subsystems together into one spacecraft design (t = 0).

Solar power sets the size: racks fill the power budget, radiators are sized
to the resulting heat load, and structure scales with the hardware.
"""
from ..core import out, result
from . import bus, compute, solar, thermal


@result
class Totals:
    mass: object = out('Total spacecraft mass', 'kg',
                       'Solar + radiators + compute + structure + bus.')
    hardware_cost: object = out('Initial Spacecraft Cost, excluding racks', '$',
                                'Cost to produce the first spacecraft without its racks: solar + '
                                'radiators + structure + bus, before scale efficiency.')
    cost: object = out('Initial Spacecraft Cost', '$',
                       'Cost to produce the first spacecraft: hardware + racks, before launch, '
                       'insurance and scale efficiency.')


@result
class Spacecraft:
    solar: solar.Solar
    thermal: thermal.Thermal
    compute: compute.Compute
    bus: bus.Bus
    totals: Totals


def design_spacecraft(p):
    """p: the full parameter tree."""
    sc = p.spacecraft
    costs = p.economics.unit_costs
    solar_ = solar.design(sc.solar, p.environment, costs)
    cooling = thermal.cooling_loop(sc.thermal, sc.compute)
    compute_ = compute.size_racks(solar_.power, cooling, sc.compute, sc.bus.overhead_power, costs)
    thermal_ = thermal.design(cooling, compute_.heat_load, sc.thermal, p.environment, costs)
    bus_ = bus.design(solar_, thermal_, compute_, sc.bus, costs)

    hardware = solar_.cost + thermal_.cost + bus_.structure_cost + bus_.cost
    totals = Totals(
        mass=bus_.payload_mass + bus_.structure_mass + sc.bus.bus_mass,
        hardware_cost=hardware,
        cost=hardware + compute_.cost,
    )
    return Spacecraft(solar=solar_, thermal=thermal_, compute=compute_, bus=bus_,
                      totals=totals)
