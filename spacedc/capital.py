"""Upfront (capital) cost of one spacecraft, and of the equivalent ground data centre."""
from .core import out, result


@result
class SpaceCapital:
    spacecraft: object = out('Spacecraft cost', '$', 'Hardware + racks.')
    launch: object = out('Launch cost', '$', 'Share of one launch.')
    insurance: object = out('Insurance cost', '$',
                            'Insurance rate × (spacecraft + launch), paid once at launch.')
    total: object = out('Capital cost, space', '$', 'Spacecraft + launch + insurance.')


@result
class GroundCapital:
    compute: object = out('Compute cost, ground', '$', 'The same racks as the spacecraft.')
    facility: object = out('Facility cost, ground', '$',
                           'Facility cost per GW × compute power.')
    total: object = out('Capital cost, ground', '$', 'Racks + facility.')


def space_capital(craft, launch, p):
    insured = craft.totals.cost + launch.cost
    insurance = p.launch.insurance_rate * insured
    return SpaceCapital(spacecraft=craft.totals.cost, launch=launch.cost,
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
