"""Thermal control: the cooling loop (pumps + heat pump) and the radiators,
which are sized to reject the heat load."""
import numpy as np

from ..core import SIGMA_SB, T_CELSIUS_TO_KELVIN, out, result, safe_divide


@result
class CoolingLoop:
    cold_side: object
    hot_side: object
    lift: object
    heat_pump_fraction: object
    power_fraction: object


@result
class Thermal:
    # Cooling loop
    cold_side: object = out('Cooling loop cold side', 'K',
                            'Rack coolant supply temperature − exchanger ΔT.', basis='intensive')
    hot_side: object = out('Cooling loop hot side', 'K',
                           'Radiator temperature + exchanger ΔT.', basis='intensive')
    lift: object = out('Heat pump lift', 'K',
                       'How far a heat pump must raise the temperature (0 if the radiator is cold enough).', basis='intensive')
    heat_pump_fraction: object = out('Heat pump power / heat moved', '',
                                     'Lift / cold side / Carnot fraction.', basis='intensive')
    power_fraction: object = out('Cooling power / compute power', '',
                                 'Pump + heat pump power per watt of compute.', basis='intensive')
    # Radiator heat balance per m²
    emitted_per_m2: object = out('Radiator emitted heat', 'W/m²', 'faces × ε × σ × T⁴.', basis='intensive')
    earth_ir_per_m2: object = out('Radiator absorbed Earth infrared', 'W/m²',
                                  'faces × view factor × ε × Earth IR flux.', basis='intensive')
    albedo_per_m2: object = out('Radiator absorbed albedo', 'W/m²',
                                'faces × view factor × α × albedo × terminator factor × solar flux.', basis='intensive')
    net_per_m2: object = out('Radiator net heat rejection per m²', 'W/m²',
                             'Emitted − Earth infrared − albedo. ≤ 0 means the radiator cannot work.', basis='intensive')
    # Radiators
    area: object = out('Radiator area', 'm²', 'Margin × heat load / net rejection per m².')
    mass: object = out('Radiator mass', 'kg', 'Areal mass × area.')
    capacity: object = out('Radiator heat rejection capacity', 'W', 'Net rejection per m² × area.')
    cost: object = out('Radiator cost', '$', 'Cost per m² × area.')


def cooling_loop(p_thermal, p_compute):
    """Work needed to move heat from the racks to the radiators."""
    cold = p_compute.coolant_temperature + T_CELSIUS_TO_KELVIN - p_thermal.exchanger_delta_T
    hot = p_thermal.temperature + T_CELSIUS_TO_KELVIN + p_thermal.exchanger_delta_T
    lift = np.maximum(hot - cold, 0)
    heat_pump = lift / cold / p_thermal.carnot_fraction
    return CoolingLoop(cold_side=cold, hot_side=hot, lift=lift,
                       heat_pump_fraction=heat_pump,
                       power_fraction=p_thermal.pump_power_fraction + heat_pump)


def radiator_flux(p, environment):
    """Heat emitted and absorbed per m² of radiator panel."""
    T = p.temperature + T_CELSIUS_TO_KELVIN
    emitted = p.faces * p.emissivity * SIGMA_SB * T ** 4
    earth_ir = p.faces * p.earth_view_factor * p.emissivity * environment.earth_ir_flux
    albedo = (p.faces * p.earth_view_factor * p.solar_absorptivity
              * environment.earth_albedo * environment.albedo_terminator_factor
              * environment.solar_flux)
    return emitted, earth_ir, albedo, emitted - earth_ir - albedo


def design(cooling, heat_load, p, environment, costs):
    """Radiators just big enough for the BOL heat load, times the margin."""
    emitted, earth_ir, albedo, net = radiator_flux(p, environment)
    area = np.where(net > 0, safe_divide(p.margin * heat_load, net), np.nan)
    return Thermal(
        cold_side=cooling.cold_side, hot_side=cooling.hot_side, lift=cooling.lift,
        heat_pump_fraction=cooling.heat_pump_fraction,
        power_fraction=cooling.power_fraction,
        emitted_per_m2=emitted, earth_ir_per_m2=earth_ir, albedo_per_m2=albedo,
        net_per_m2=net,
        area=area, mass=p.mass_per_m2 * area, capacity=net * area,
        cost=costs.radiator_per_m2 * area,
    )
