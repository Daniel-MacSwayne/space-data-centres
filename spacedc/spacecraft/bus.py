"""Bus (fixed avionics, attitude control, propulsion, comms) and structure."""
from ..core import out, result


@result
class Bus:
    payload_mass: object = out('Solar + radiator + compute mass', 'kg', '')
    structure_mass: object = out('Structure mass', 'kg',
                                 'Structure fraction × (solar + radiator + compute mass).')
    structure_cost: object = out('Structure cost', '$', 'Structure mass × cost per kg.')
    cost: object = out('Bus cost', '$', 'Bus mass × cost per kg.')


def design(solar, thermal, compute, p, costs):
    """p: params.spacecraft.bus"""
    payload = solar.mass + thermal.mass + compute.mass
    structure = p.structure_fraction * payload
    return Bus(payload_mass=payload, structure_mass=structure,
               structure_cost=costs.structure_per_kg * structure,
               cost=costs.bus_per_kg * p.bus_mass)
