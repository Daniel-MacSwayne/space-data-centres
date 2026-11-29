"""
Export the default parameters, labels, descriptions and folder structure
from "ai_data_centres.py" to docs/defaults.js for the web viewer.

Run after changing parameter values or labels, or adding variables. Every
model variable must appear in exactly one folder and have a description.
A folder holds either variables or sub-folders, never both.
"""
import json
import runpy
from pathlib import Path

ROOT_ = Path(__file__).resolve().parent.parent

g_ = runpy.run_path(str(ROOT_ / 'ai_data_centres.py'))
INDEPENDENT_, LABELS_, V_ = g_['INDEPENDENT_'], g_['LABELS_'], g_['V_']


# Folder path -> {variable: description}, in display order.
FOLDERS_ = {

    ('Environment',): {
        'flux_sun_': "Sunlight power per m² at Earth's distance (AM0). Varies "
                     'from ~1317 (aphelion) to ~1414 (perihelion) over a '
                     'year.',
        'flux_earth_IR_': 'Infrared heat radiated by the Earth per m². Part '
                          'of it is absorbed by the radiators, reducing their '
                          'net cooling.',
        'albedo_earth_': 'Fraction of sunlight reflected by the Earth. Some '
                         'of this reflected light lands on the radiators.',
        'albedo_terminator_factor_': 'In a dawn-dusk orbit the ground below '
                                     'is near the day/night line, so only '
                                     'this fraction of full reflected '
                                     'sunlight reaches the radiators.',
    },

    ('Spacecraft', 'Solar panels'): {
        'area_solar_': 'Total solar array area of one spacecraft.',
        'efficiency_solar_': 'Fraction of sunlight converted to electricity '
                             'at beginning of life.',
        'degradation_solar_per_year_': 'Fraction of solar output lost each '
                                       'year to radiation, UV and thermal '
                                       'cycling.',
        'mass_solar_per_m2_': 'Solar array mass per m², including substrate '
                              'and deployment hardware.',
        'cost_solar_per_m2_': 'Manufactured cost of solar array per m².',
        'power_solar_per_m2_': 'Electrical power per m² of array at beginning '
                               'of life = efficiency × solar flux.',
        'power_solar_per_kg_': 'Electrical power per kg of array at beginning '
                               'of life.',
        'power_solar_': 'Total solar array output at beginning of life.',
        'factor_solar_EOL_': 'Fraction of solar output left at end of life = '
                             '(1 − degradation)^lifetime.',
        'power_solar_EOL_': 'Total solar array output at end of life.',
    },

    ('Spacecraft', 'Radiators'): {
        'margin_radiator_': 'Radiator area is sized to reject all the heat at '
                            'beginning of life, times this margin (1 = '
                            'exactly enough).',
        'temp_radiator_C_': 'Radiator surface temperature. Hotter radiators '
                            'reject more heat per m² (∝ T⁴) but need a heat '
                            'pump if hotter than the rack coolant.',
        'faces_radiator_': 'Number of radiating faces per panel.',
        'emissivity_radiator_': 'How well the surface radiates infrared (1 = '
                                'perfect). Also its infrared absorptivity.',
        'absorptivity_solar_radiator_': 'Fraction of incoming sunlight the '
                                        'radiator coating absorbs.',
        'view_factor_earth_': "Fraction of each face's view taken up by the "
                              'Earth. ~0.25 for a panel edge-on to the Earth '
                              'at ~600 km.',
        'mass_radiator_per_m2_': 'Radiator mass per m², including fluid loop '
                                 'piping.',
        'cost_radiator_per_m2_': 'Manufactured cost of radiator panel per m², '
                                 'including fluid loops.',
        'delta_temp_exchanger_K_': 'Temperature drop across each heat '
                                   'exchanger (rack → loop, loop → radiator).',
        'fraction_pump_power_': 'Power to pump coolant round the loop, as a '
                                'fraction of heat moved.',
        'fraction_carnot_': 'Heat-pump efficiency as a fraction of the ideal '
                            '(Carnot) limit.',
        'area_radiator_': 'Radiator panel area, calculated: margin × heat to '
                          'reject / net heat rejection per m². Each panel '
                          'radiates from both faces.',
        'temp_radiator_K_': 'Radiator temperature in kelvin.',
        'power_radiator_emitted_per_m2_': 'Heat radiated per m² of panel '
                                          '(both faces) = faces × ε × σ × T⁴.',
        'power_radiator_earth_IR_per_m2_': 'Earth infrared absorbed per m² of '
                                           'panel.',
        'power_radiator_albedo_per_m2_': 'Reflected sunlight absorbed per m² '
                                         'of panel.',
        'power_radiator_per_m2_': 'Net heat rejected per m² = emitted − Earth '
                                  'IR − reflected sunlight.',
        'power_radiator_per_kg_': 'Net heat rejected per kg of radiator.',
        'power_radiator_': 'Net heat rejection capacity of the radiators = '
                           'heat to reject × margin.',
        'temp_cold_side_K_': 'Coolant temperature leaving the racks = rack '
                             'temperature − exchanger drop.',
        'temp_hot_side_K_': 'Temperature the loop must reach to feed the '
                            'radiator = radiator temperature + exchanger '
                            'drop.',
        'temp_lift_K_': 'How far the heat pump must raise the temperature (0 '
                        'if the radiator is cold enough).',
        'fraction_heat_pump_power_': 'Heat-pump work per unit of heat removed '
                                     '= lift / cold side / Carnot fraction.',
        'fraction_cooling_power_': 'Total cooling power (pump + heat pump) '
                                   'per unit of compute power.',
        'power_cooling_': 'Power used by the cooling loop at beginning of '
                          'life.',
    },

    ('Spacecraft', 'Compute rack'): {
        'power_rack_': 'Electrical power drawn by one rack.',
        'GPUs_per_rack_': 'Number of GPUs in one rack.',
        'memory_GPU_rack_TB_': 'GPU (HBM) memory per rack.',
        'memory_CPU_rack_TB_': 'CPU memory per rack.',
        'temp_rack_C_': 'Liquid coolant temperature at the rack.',
        'mass_rack_': 'Mass of one rack.',
        'height_rack_': 'Rack height.',
        'width_rack_': 'Rack width.',
        'depth_rack_': 'Rack depth.',
        'price_per_rack_': 'Purchase price of one rack (same in space and on '
                           'the ground).',
        'failure_GPU_per_year_space_': 'Fraction of GPUs that fail each year '
                                       'in orbit. They cannot be repaired.',
        'temp_rack_K_': 'Rack coolant temperature in kelvin.',
        'volume_rack_': 'Volume of one rack.',
        'number_racks_': 'Whole racks one spacecraft can power and cool at '
                         'beginning of life.',
        'power_compute_': 'Compute power installed = racks × rack power. Used '
                          'to normalise everything "per GW".',
        'power_compute_EOL_': 'Compute power still supported at end of life '
                              '(racks throttled if solar has degraded too '
                              'far).',
        'memory_GPU_TB_': 'Total GPU memory on one spacecraft.',
        'memory_CPU_TB_': 'Total CPU memory on one spacecraft.',
        'volume_compute_': 'Total rack volume.',
    },

    ('Spacecraft', 'Power budget'): {
        'power_overhead_': 'Fixed power for avionics, attitude control, comms '
                           'and heaters, regardless of spacecraft size.',
        'power_available_': 'Power left for compute at beginning of life '
                            'after overhead and cooling = (min(solar, '
                            'radiator) − overhead) / (1 + cooling fraction).',
        'power_available_EOL_': 'Same as above at end of life.',
        'power_heat_': 'Heat the radiators must reject at beginning of life = '
                       'compute + cooling loop + overhead power. All '
                       'electrical power ends up as heat.',
    },

    ('Spacecraft', 'Mass and cost'): {
        'fraction_structure_': 'Structure, wiring, plumbing and power '
                               'electronics as a fraction of solar + radiator '
                               '+ compute mass.',
        'cost_structure_per_kg_': 'Manufactured cost of structure per kg.',
        'mass_bus_': 'Fixed bus mass: avionics, attitude control, propulsion, '
                     'comms.',
        'cost_bus_per_kg_': 'Manufactured cost of the bus per kg.',
        'mass_structure_': 'Structure mass = structure fraction × (solar + '
                           'radiator + compute mass). Excludes the bus.',
        'cost_structure_': 'Structure cost for one spacecraft = structure '
                           'mass × cost per kg.',
        'cost_bus_': 'Bus cost for one spacecraft = bus mass × cost per kg.',
        'mass_solar_': 'Total solar array mass = areal density × area.',
        'cost_solar_': 'Solar array cost for one spacecraft.',
        'mass_radiator_': 'Total radiator mass.',
        'cost_radiator_': 'Radiator cost for one spacecraft.',
        'mass_compute_': 'Total rack mass.',
        'cost_compute_': 'Rack cost for one spacecraft.',
        'mass_payload_systems_': 'Solar + radiator + rack mass.',
        'mass_spacecraft_': 'Total spacecraft mass = solar + radiator + '
                            'compute + structure + bus.',
        'cost_spacecraft_': 'Total spacecraft cost = solar + radiator + '
                            'compute + structure + bus (before launch and '
                            'insurance).',
        'cost_spacecraft_hardware_': 'Spacecraft cost excluding the racks = '
                                     'solar + radiator + structure + bus.',
        'capex_spacecraft_': 'Total upfront cost of one spacecraft: '
                             'spacecraft + launch share + insurance.',
        'cost_structure_per_GW_': 'Structure cost per GW of compute.',
        'cost_bus_per_GW_': 'Bus cost per GW of compute.',
        'cost_solar_per_GW_': 'Solar array cost per GW of compute.',
        'cost_radiator_per_GW_': 'Radiator cost per GW of compute.',
        'cost_compute_per_GW_': 'Rack cost per GW of compute.',
        'cost_spacecraft_per_GW_': 'Total spacecraft cost per GW of compute '
                                   '(before launch and insurance).',
        'cost_spacecraft_hardware_per_GW_': 'Spacecraft cost excluding the '
                                            'racks, per GW of compute.',
    },

    ('Launch',): {
        'price_per_launch_': 'Price of one Starship launch.',
        'payload_per_launch_': 'Mass Starship can carry to orbit.',
        'diameter_fairing_': 'Usable diameter of the payload bay.',
        'length_fairing_': 'Usable length of the payload bay.',
        'packing_fairing_': 'Fraction of the payload bay volume that racks '
                            'can actually fill.',
        'fraction_insurance_': 'One-off premium at launch as a fraction of '
                               'the insured value: racks + spacecraft '
                               'hardware + launch cost.',
        'area_fairing_': 'Payload bay cross-section.',
        'volume_fairing_': 'Payload bay volume.',
        'racks_per_fairing_': 'Racks that fit in one launch by volume.',
        'spacecraft_per_launch_mass_': 'Spacecraft per launch allowed by '
                                       'mass. 0 means too heavy for one '
                                       'launch.',
        'spacecraft_per_launch_volume_': 'Spacecraft per launch allowed by '
                                         'rack volume.',
        'spacecraft_per_launch_': 'Spacecraft per launch = the smaller of the '
                                  'mass and volume limits.',
        'GW_per_launch_': 'Compute power delivered per launch at beginning of '
                          'life.',
        'GW_per_launch_EOL_': 'Compute power per launch at end of life.',
        'launches_per_GW_': 'Launches needed per GW at beginning of life.',
        'launches_per_GW_EOL_': 'Launches per GW of end-of-life compute.',
        'cost_launch_': "One spacecraft's share of a launch = launch price / "
                        'spacecraft per launch.',
        'launch_cost_per_GW_': 'Launch cost per GW of compute.',
        'launch_cost_per_GW_EOL_': 'Launch cost per GW of end-of-life '
                                   'compute.',
        'cost_insurance_': 'Insurance premium for one spacecraft.',
        'cost_insurance_per_GW_': 'Insurance cost per GW of compute.',
    },

    ('Operations and revenue', 'Shared'): {
        'lifetime_years_': 'Mission life: years of operation for both space '
                           'and ground. Also sets end of life for solar '
                           'degradation.',
        'utilisation_': 'Fraction of GPU-hours actually sold.',
        'price_GPU_hour_': 'Market rental price of one GPU-hour in year 1. '
                           'Drives revenue, NPV and payback.',
        'decline_price_GPU_hour_per_year_': 'Yearly fall in GPU-hour price as '
                                            'the hardware ages.',
        'cost_operations_per_GW_year_': 'Operations cost per GW-year '
                                        '(excluding electricity), the same '
                                        'for space and ground.',
        'discount_rate_': 'Annual rate used to discount future cash flows for '
                          'NPV.',
        'margin_profit_': 'Profit margin on the customer price: customer '
                          'price = break-even price / (1 − margin).',
    },

    ('Operations and revenue', 'Space'): {
        'capex_space_per_GW_': 'Upfront cost per GW in space: racks + '
                               'hardware + launch + insurance.',
        'TCO_space_per_GW_': 'Total cost of ownership per GW = upfront cost + '
                             'operations over the lifetime.',
        'GPU_hours_space_per_GW_': 'GPU-hours sold over the lifetime per GW, '
                                   'reduced by GPU failures and solar '
                                   'degradation.',
        'cost_per_GPU_hour_space_': 'Total cost of ownership / lifetime GPU- '
                                    'hours: average cost of one GPU-hour in '
                                    'space, ignoring the timing of cash.',
        'price_breakeven_GPU_hour_space_': 'Year-1 GPU-hour price (then '
                                           'falling at the market rate) at '
                                           'which NPV = 0, i.e. the minimum '
                                           'price to earn the discount rate.',
        'price_customer_GPU_hour_space_': 'Price charged to customers in year '
                                          '1 = break-even / (1 − profit '
                                          'margin).',
        'revenue_space_per_GW_': 'Revenue over the lifetime per GW.',
        'ROI_space_': 'Lifetime revenue / total cost of ownership.',
        'NPV_space_per_GW_': 'Net present value per GW: discounted yearly '
                             'profit − upfront cost. Positive beats the '
                             'discount rate.',
        'payback_space_years_': 'Years until cumulative profit covers the '
                                'upfront cost. Blank if never within the '
                                'lifetime.',
    },

    ('Operations and revenue', 'Ground'): {
        'cost_facility_ground_per_GW_': 'Building, grid connection and '
                                        'cooling plant per GW (excluding '
                                        'racks).',
        'price_electricity_ground_per_kWh_': 'Electricity price for the '
                                             'ground data centre.',
        'PUE_ground_': 'Power usage effectiveness: total facility power / '
                       'compute power.',
        'cost_compute_ground_per_GW_': 'Rack cost per GW on the ground.',
        'capex_ground_per_GW_': 'Upfront cost per GW on the ground: racks + '
                                'facility.',
        'cost_electricity_ground_per_GW_year_': 'Electricity bill per GW-year '
                                                '= 1 GW × PUE × 8760 h × '
                                                'price.',
        'TCO_ground_per_GW_': 'Total cost of ownership per GW = upfront cost '
                              '+ operations + electricity over the lifetime.',
        'GPU_hours_ground_per_GW_': 'GPU-hours sold over the lifetime per GW '
                                    '(failed GPUs are replaced).',
        'cost_per_GPU_hour_ground_': 'Total cost of ownership / lifetime GPU- '
                                     'hours on the ground, ignoring the '
                                     'timing of cash.',
        'price_breakeven_GPU_hour_ground_': 'Year-1 GPU-hour price at which '
                                            'NPV = 0 on the ground.',
        'price_customer_GPU_hour_ground_': 'Customer price on the ground = '
                                           'break-even / (1 − profit margin).',
        'revenue_ground_per_GW_': 'Revenue over the lifetime per GW.',
        'ROI_ground_': 'Lifetime revenue / total cost of ownership on the '
                       'ground.',
        'NPV_ground_per_GW_': 'Net present value per GW on the ground.',
        'payback_ground_years_': 'Years until cumulative profit covers the '
                                 'upfront cost on the ground.',
    },

    ('Operations and revenue', 'Space vs ground'): {
        'cost_per_GPU_hour_ratio_': 'Cost per GPU-hour in space / on the '
                                    'ground. Below 1 means space is cheaper.',
        'price_breakeven_ratio_': 'Break-even GPU-hour price in space / on '
                                  'the ground. Below 1 means space can '
                                  'undercut the ground.',
        'NPV_advantage_space_per_GW_': 'NPV in space − NPV on the ground. '
                                       'Positive means space is the better '
                                       'investment.',
    },

    ('Operations and revenue', 'GPU-hour cost breakdown'): {
        'cost_per_GPU_hour_compute_space_': 'Part of the space GPU-hour cost '
                                            'due to racks: its cost per GW / '
                                            'lifetime GPU-hours per GW. All '
                                            'parts add up to the average cost '
                                            'per GPU-hour.',
        'cost_per_GPU_hour_solar_space_': 'Part of the space GPU-hour cost '
                                          'due to solar panels: its cost per '
                                          'GW / lifetime GPU-hours per GW. '
                                          'All parts add up to the average '
                                          'cost per GPU-hour.',
        'cost_per_GPU_hour_radiator_space_': 'Part of the space GPU-hour cost '
                                             'due to radiators: its cost per '
                                             'GW / lifetime GPU-hours per GW. '
                                             'All parts add up to the average '
                                             'cost per GPU-hour.',
        'cost_per_GPU_hour_structure_space_': 'Part of the space GPU-hour '
                                              'cost due to structure: its '
                                              'cost per GW / lifetime GPU- '
                                              'hours per GW. All parts add up '
                                              'to the average cost per GPU- '
                                              'hour.',
        'cost_per_GPU_hour_bus_space_': 'Part of the space GPU-hour cost due '
                                        'to bus: its cost per GW / lifetime '
                                        'GPU-hours per GW. All parts add up '
                                        'to the average cost per GPU-hour.',
        'cost_per_GPU_hour_launch_space_': 'Part of the space GPU-hour cost '
                                           'due to launch: its cost per GW / '
                                           'lifetime GPU-hours per GW. All '
                                           'parts add up to the average cost '
                                           'per GPU-hour.',
        'cost_per_GPU_hour_insurance_space_': 'Part of the space GPU-hour '
                                              'cost due to insurance: its '
                                              'cost per GW / lifetime GPU- '
                                              'hours per GW. All parts add up '
                                              'to the average cost per GPU- '
                                              'hour.',
        'cost_per_GPU_hour_operations_space_': 'Part of the space GPU-hour '
                                               'cost due to operations over '
                                               'the lifetime: its cost per GW '
                                               '/ lifetime GPU-hours per GW. '
                                               'All parts add up to the '
                                               'average cost per GPU-hour.',
        'cost_per_GPU_hour_compute_ground_': 'Part of the ground GPU-hour '
                                             'cost due to racks. All parts '
                                             'add up to the average cost per '
                                             'GPU-hour on the ground.',
        'cost_per_GPU_hour_facility_ground_': 'Part of the ground GPU-hour '
                                              'cost due to the facility '
                                              '(building, grid, cooling '
                                              'plant). All parts add up to '
                                              'the average cost per GPU-hour '
                                              'on the ground.',
        'cost_per_GPU_hour_electricity_ground_': 'Part of the ground GPU-hour '
                                                 'cost due to electricity '
                                                 'over the lifetime. All '
                                                 'parts add up to the average '
                                                 'cost per GPU-hour on the '
                                                 'ground.',
        'cost_per_GPU_hour_operations_ground_': 'Part of the ground GPU-hour '
                                                'cost due to operations over '
                                                'the lifetime. All parts add '
                                                'up to the average cost per '
                                                'GPU-hour on the ground.',
    },
}


# --- Checks ---
placed_ = [n_ for vars_ in FOLDERS_.values() for n_ in vars_]
missing_ = sorted(set(V_) - set(placed_))
unknown_ = sorted(set(placed_) - set(V_))
duplicate_ = sorted({n_ for n_ in placed_ if placed_.count(n_) > 1})
mixed_ = sorted({
    ' > '.join(p_) for p_ in FOLDERS_
    if any(q_[:len(p_)] == p_ and len(q_) > len(p_) for q_ in FOLDERS_)
})
if missing_ or unknown_ or duplicate_ or mixed_:
    raise SystemExit(
        f'Fix FOLDERS_ in {Path(__file__).name}:\n'
        f'  not in any folder:  {missing_}\n'
        f'  not in the model:   {unknown_}\n'
        f'  in several folders: {duplicate_}\n'
        f'  folders with both variables and sub-folders: {mixed_}'
    )


data_ = {
    'folders': [
        {
            'path': list(path_),
            'variables': [
                {
                    'name': n_,
                    'label': LABELS_.get(n_, n_),
                    'description': description_,
                    'input': n_ in INDEPENDENT_,
                    **({'spec': INDEPENDENT_[n_]}
                       if n_ in INDEPENDENT_ else {}),
                }
                for n_, description_ in vars_.items()
            ],
        }
        for path_, vars_ in FOLDERS_.items()
    ],
}

out_ = ROOT_ / 'docs' / 'defaults.js'
out_.write_text(
    '// Generated by tools/export_web_defaults.py - do not edit by hand.\n'
    'window.DEFAULTS = ' + json.dumps(data_, indent=1, ensure_ascii=False)
    + ';\n'
)
print(f'Wrote {out_}')
