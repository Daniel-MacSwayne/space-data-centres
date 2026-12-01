"""Solar arrays: power, mass and cost at beginning of life."""
from ..core import out, result


@result
class Solar:
    power_per_m2: object = out('Solar power density, BOL', 'W/m²',
                               'Electrical power per m² = efficiency × solar flux.', basis='intensive')
    power: object = out('Solar panel power, BOL', 'W',
                        'Total solar array output at beginning of life.')
    mass: object = out('Solar panel mass', 'kg', 'Areal mass × area.')
    power_per_kg: object = out('Solar specific power, BOL', 'W/kg',
                               'Electrical power per kg of array.', basis='intensive')
    cost: object = out('Solar panel cost', '$', 'Cost per m² × area.')


def design(p, environment, costs):
    """p: params.spacecraft.solar; costs: params.economics.unit_costs"""
    power_per_m2 = p.efficiency * environment.solar_flux
    return Solar(
        power_per_m2=power_per_m2,
        power=power_per_m2 * p.area,
        mass=p.mass_per_m2 * p.area,
        power_per_kg=power_per_m2 / p.mass_per_m2,
        cost=costs.solar_per_m2 * p.area,
    )


def power_at(solar, p, years):
    """Array output after `years` of degradation (smooth, compounded yearly)."""
    return solar.power * (1 - p.degradation_per_year) ** years
