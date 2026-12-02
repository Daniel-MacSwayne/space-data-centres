"""Steady state: the constellation once it is full, when launches simply
replace retired and lost satellites.

Everything follows from one satellite's whole life (in service, losses and
the lifetime spread included), so it does not depend on the build-up or on
where the simulation ends.
"""
import numpy as np

from .core import HOURS_PER_MONTH, out, result, safe_divide


@result
class SteadyState:
    service_years: object = out('Average years in service per satellite', 'yr',
                                'Expected service, allowing for losses and the lifetime spread.',
                                basis='intensive')
    replacements_per_year: object = out('Steady-state satellites built per year', 'spacecraft/yr',
                                        'Constellation size / average years in service.',
                                        basis='intensive')
    launches_per_year: object = out('Steady-state launches per year', 'launches/yr', '',
                                    basis='intensive')
    gpu_hours: object = out('Lifetime GPU-hours per satellite', 'GPU-h',
                            'GPU-hours one satellite sells over its whole life.')
    lifecycle_cost: object = out('Total cost of ownership per satellite', '$',
                                 'Spacecraft Cost + launch + launch insurance + in-orbit insurance '
                                 'and ground control over its whole life.')
    cost_per_gpu_hour: object = out('Steady-state cost per GPU-hour', '$/GPU-h',
                                    'Total cost of ownership per satellite / its lifetime GPU-hours.',
                                    basis='intensive')
    annual_cost: object = out('Steady-state cost per year', '$/yr',
                              'Satellites built per year × total cost of ownership per satellite.',
                              basis='intensive')
    ground_cost_per_gpu_hour: object = out('Steady-state cost per GPU-hour (ground)', '$/GPU-h',
                                           'The same for the ground equivalent.', basis='intensive')
    cost_ratio: object = out('Steady-state cost per GPU-hour, space / ground', '',
                             'Below 1 means space is cheaper once both are running steadily.',
                             basis='intensive')


def steady_state(ageing, craft, space_capital, ground_capital, launch, p):
    """One satellite's life, summed month by month from launch to retirement."""
    ages = int(np.ceil(np.max(ageing.lives)))
    q_compute = ageing.q_craft * ageing.q_gpu
    craft_months = hours = ground_months = ground_hours = 0.0
    for a in range(ages):
        serving = ageing.serving(a)                   # share not yet retired
        craft_months = craft_months + serving * ageing.q_craft ** a
        hours = hours + serving * q_compute ** a * ageing.running_fraction(a) * ageing.gpu_hours_full
        ground_months = ground_months + serving
        ground_hours = ground_hours + serving * ageing.gpu_hours_full

    o = p.economics.operations
    gw = craft.compute.power / 1e9
    per_month = (o.in_orbit_insurance_rate / 12 * space_capital.spacecraft
                 + o.operations_cost * gw / 12)
    lifecycle = (space_capital.spacecraft + space_capital.launch
                 + o.launch_insurance_rate * (space_capital.spacecraft + space_capital.launch)
                 + per_month * craft_months)
    service_years = craft_months / 12
    built_per_year = safe_divide(p.fleet.size, service_years)

    kwh = craft.compute.power / 1e3 * HOURS_PER_MONTH * p.economics.ground.pue
    ground_per_month = o.operations_cost * gw / 12 + kwh * p.economics.ground.electricity_price
    ground_lifecycle = ground_capital.total + ground_per_month * ground_months

    space_cost = safe_divide(lifecycle, hours)
    ground_cost = safe_divide(ground_lifecycle, ground_hours)
    return SteadyState(
        service_years=service_years,
        replacements_per_year=built_per_year,
        launches_per_year=safe_divide(built_per_year, launch.spacecraft_per_launch),
        gpu_hours=hours,
        lifecycle_cost=lifecycle,
        cost_per_gpu_hour=space_cost,
        annual_cost=built_per_year * lifecycle,
        ground_cost_per_gpu_hour=ground_cost,
        cost_ratio=safe_divide(space_cost, ground_cost),
    )
