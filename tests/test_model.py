"""Model tests: the design matches the original model exactly, and the
monthly finance reduces to simple closed forms when nothing changes over time."""
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np

from spacedc import Config_, Simulation_
from spacedc.config import Inputs_
from spacedc.economics import Learning_Curve_

ROOT = Path(__file__).resolve().parent.parent

# Original variable -> input
LEGACY_INPUTS = {
    'flux_sun_': 'Environment.Solar_Flux',
    'flux_earth_IR_': 'Environment.Earth_IR_Flux',
    'albedo_earth_': 'Environment.Earth_Albedo',
    'albedo_terminator_factor_': 'Environment.Albedo_Terminator_Factor',
    'area_solar_': 'Spacecraft.Solar_Panels.Area',
    'efficiency_solar_': 'Spacecraft.Solar_Panels.Efficiency',
    'degradation_solar_per_year_': 'Spacecraft.Solar_Panels.Degradation_Per_Year',
    'mass_solar_per_m2_': 'Spacecraft.Solar_Panels.Mass_Per_M2',
    'cost_solar_per_m2_': 'Spacecraft.Solar_Panels.Cost_Per_M2',
    'margin_radiator_': 'Spacecraft.Thermal_System.Radiators.Margin',
    'temp_radiator_C_': 'Spacecraft.Thermal_System.Radiators.Temperature',
    'faces_radiator_': 'Spacecraft.Thermal_System.Radiators.Faces',
    'emissivity_radiator_': 'Spacecraft.Thermal_System.Radiators.Emissivity',
    'absorptivity_solar_radiator_': 'Spacecraft.Thermal_System.Radiators.Solar_Absorptivity',
    'view_factor_earth_': 'Spacecraft.Thermal_System.Radiators.Earth_View_Factor',
    'mass_radiator_per_m2_': 'Spacecraft.Thermal_System.Radiators.Mass_Per_M2',
    'cost_radiator_per_m2_': 'Spacecraft.Thermal_System.Radiators.Cost_Per_M2',
    'delta_temp_exchanger_K_': 'Spacecraft.Thermal_System.Cooling_Loop.Exchanger_Delta_T',
    'fraction_pump_power_': 'Spacecraft.Thermal_System.Cooling_Loop.Pump_Power_Fraction',
    'fraction_carnot_': 'Spacecraft.Thermal_System.Cooling_Loop.Carnot_Fraction',
    'power_rack_': 'Spacecraft.Compute_Racks.Rack.Power',
    'GPUs_per_rack_': 'Spacecraft.Compute_Racks.Rack.GPUs',
    'memory_GPU_rack_TB_': 'Spacecraft.Compute_Racks.Rack.GPU_Memory',
    'memory_CPU_rack_TB_': 'Spacecraft.Compute_Racks.Rack.CPU_Memory',
    'temp_rack_C_': 'Spacecraft.Compute_Racks.Rack.Coolant_Temperature',
    'mass_rack_': 'Spacecraft.Compute_Racks.Rack.Mass',
    'height_rack_': 'Spacecraft.Compute_Racks.Rack.Height',
    'width_rack_': 'Spacecraft.Compute_Racks.Rack.Width',
    'depth_rack_': 'Spacecraft.Compute_Racks.Rack.Depth',
    'price_per_rack_': 'Spacecraft.Compute_Racks.Rack.Price',
    'failure_GPU_per_year_space_': 'Spacecraft.Compute_Racks.Rack.GPU_Failure_Rate',
    'power_overhead_': 'Spacecraft.Bus.Overhead_Power',
    'mass_bus_': 'Spacecraft.Bus.Mass',
    'cost_bus_per_kg_': 'Spacecraft.Bus.Cost_Per_Kg',
    'fraction_structure_': 'Spacecraft.Structure.Mass_Fraction',
    'cost_structure_per_kg_': 'Spacecraft.Structure.Cost_Per_Kg',
    'price_per_launch_': 'Launch_Vehicle.Price',
    'payload_per_launch_': 'Launch_Vehicle.Payload',
    'diameter_fairing_': 'Launch_Vehicle.Fairing_Diameter',
    'length_fairing_': 'Launch_Vehicle.Fairing_Length',
    'packing_fairing_': 'Launch_Vehicle.Packing_Fraction',
    'fraction_insurance_': 'Operations.Launch_Insurance_Rate',
    'lifetime_years_': 'Spacecraft.Reliability.Target_Lifetime',
    'utilisation_': 'Market.Utilisation',
    'cost_operations_per_GW_year_': 'Operations.Ground_Control_Cost',
    'decline_price_GPU_hour_per_year_': 'Market.Price_Decline',
    'discount_rate_': 'Market.Discount_Rate',
    'cost_facility_ground_per_GW_': 'Ground_Data_Centre.Facility_Cost',
    'price_electricity_ground_per_kWh_': 'Ground_Data_Centre.Electricity_Price',
    'PUE_ground_': 'Ground_Data_Centre.PUE',
}

# Original result -> result (must match exactly)
LEGACY_DESIGN = {
    'number_racks_': 'Spacecraft.Compute_Racks.Count',
    'power_compute_': 'Spacecraft.Compute_Racks.Power',
    'fraction_cooling_power_': 'Spacecraft.Thermal_System.Cooling_Loop.Power_Fraction',
    'power_radiator_per_m2_': 'Spacecraft.Thermal_System.Radiators.Net_Per_M2',
    'area_radiator_': 'Spacecraft.Thermal_System.Radiators.Area',
    'mass_spacecraft_': 'Spacecraft.Mass',
    'cost_spacecraft_': 'Spacecraft.Cost',
    'cost_spacecraft_hardware_': 'Spacecraft.Hardware_Cost',
    'spacecraft_per_launch_': 'Launch_Vehicle.Spacecraft_Per_Launch',
    'cost_launch_': 'Launch_Vehicle.Price_Share',
}


def Run_(n, seed, overrides=None, record=True):
    return Simulation_(Config_.Load_().With_(overrides).Sample_(n=n, seed=seed), Record=record).Run_()


@lru_cache()
def Legacy_And_New_(k=2000):
    """Run the original model, then the new model on the same inputs."""
    legacy = runpy.run_path(str(ROOT / 'legacy' / 'ai_data_centres.py'))
    V, N = legacy['V_'], legacy['N_SAMPLES_']
    index = np.random.default_rng(3).choice(N, k, replace=False)
    at = lambda a: np.broadcast_to(a, (N,))[index].astype(float)          # noqa: E731

    config = Config_.Load_()
    values = dict(config.Sample_(n=k, seed=0).Flat)
    values.update({new: at(V[old]) for old, new in LEGACY_INPUTS.items()})
    # The original model was one spacecraft with no learning
    values['Fleet.Size'] = np.ones(k)
    values['Scale_Efficiency.Manufacturing_Learning_Rate'] = np.ones(k)
    values['Scale_Efficiency.Launch_Learning_Rate'] = np.ones(k)
    return V, at, Simulation_(Inputs_.From_Values_(config, values, k)).Run_()


def Close_(a, b, rtol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    same_nan = np.isnan(a) & np.isnan(b)
    same_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    ok = np.isclose(a, b, rtol=rtol, atol=0) | same_nan | same_inf
    return ok.all(), np.flatnonzero(~ok)[:5]


def test_design_matches_original_model():
    V, at, r = Legacy_And_New_()
    for old, new in LEGACY_DESIGN.items():
        ok, bad = Close_(at(V[old]), r.Value_(new))
        assert ok, f'{new} differs from {old} at samples {bad}'


def test_capital_without_learning_matches_original_model():
    """With no learning, each spacecraft costs its hardware plus its share of a
    launch (insurance is an operations cost), as in the original model."""
    V, at, r = Legacy_And_New_()
    fits = at(V['spacecraft_per_launch_']) >= 1
    built = r.Value_('Fleet.Built') > 0
    expected = at(V['cost_spacecraft_']) + at(V['cost_launch_'])
    ok, bad = Close_(expected[fits & built], r.Value_('Fleet.Capital.Total')[fits & built])
    assert ok, f'capital differs at {bad}'


def test_ground_capital_matches_original_model():
    V, at, r = Legacy_And_New_()
    expected = at(V['capex_ground_per_GW_']) * at(V['power_compute_']) / 1e9
    ok, bad = Close_(expected, r.Value_('Ground_Data_Centre.Capital.Total'))
    assert ok, f'ground capital differs at {bad}'


def test_learning_factor_matches_exact_sum():
    for rate in (0.8, 0.85, 0.95, 1.0):
        for count in (1, 2, 3, 10, 100, 1000):
            exact = np.mean(np.arange(1, count + 1) ** np.log2(rate))
            approx = Learning_Curve_(rate).Average_Factor_(count)
            assert abs(approx / exact - 1) < 1e-3, (rate, count, approx, exact)


def test_learning_floor_caps_discount():
    curve = Learning_Curve_(0.8, 0.5)
    assert 0.5 <= curve.Average_Factor_(1e6) < 0.501      # almost every unit sits on the floor
    assert curve.Average_Factor_(1) == 1
    assert Learning_Curve_(1.0, 0.5).Average_Factor_(1e6) == 1   # no learning, no floor needed


def test_fleet_totals_and_normalisation():
    r = Run_(300, 8)
    ok = r.Valid
    built = r.Value_('Fleet.Built')
    # Per-spacecraft results × spacecraft built = fleet total
    total, _, _ = r.Normalised_('Spacecraft.Mass', 'none')
    assert Close_(total[ok], (r.Value_('Spacecraft.Mass') * built)[ok])[0]
    # A shortcut is its total at its own normalisation, under its own name
    average, label, _ = r.Normalised_('Economics.Manufacturing.Average_Spacecraft_Cost', 'spacecraft')
    assert label == 'Average Spacecraft Cost'
    assert Close_(average[ok], (r.Value_('Fleet.Costs.Manufacturing') / built)[ok])[0]
    assert Close_(average[ok], r.Value_('Fleet.Capital.Spacecraft_Cost')[ok])[0]
    total = (r.Value_('Fleet.Capital.Total') * built)
    # Intensive results are not changed by normalising
    c, _, _ = r.Normalised_('Fleet.Finance.Cost_Per_GPU_Hour', 'kg')
    assert Close_(c[ok], r.Value_('Fleet.Finance.Cost_Per_GPU_Hour')[ok])[0]
    # Building more than one spacecraft brings the average cost down (learning)
    assert np.all(r.Value_('Scale_Efficiency.Manufacturing_Factor')[ok & (built > 1.5)] < 1)
    # Fleet capital spent = per-spacecraft capital × spacecraft built
    assert Close_(r.Value_('Fleet.Finance.Capital')[ok], total[ok], 1e-9)[0]


def test_no_dynamics_gives_closed_form():
    """With no degradation, failures, price decline or discounting, lifetime
    totals are simply rate × time in service."""
    zero = {'value': 0.0}
    r = Run_(500, 4, {
        'Spacecraft.Solar_Panels.Degradation_Per_Year': zero,
        'Spacecraft.Compute_Racks.Rack.GPU_Failure_Rate': zero,
        'Spacecraft.Reliability.Loss_Rate': zero,
        'Operations.Launch_Insurance_Rate': zero,
        'Operations.In_Orbit_Insurance_Rate': zero,
        'Market.Price_Decline': zero,
        'Market.Discount_Rate': zero,
    })
    v, ok = r.Value_, r.Valid
    # Satellite-months in service within the simulation (the last ones are cut
    # off at the deadline), from the recorded monthly fleet
    craft_months = r.History.Series['Fleet.In_Service'].astype(float).sum(0)
    gpu_hours = v('Spacecraft.Compute_Racks.GPUs') * 730 * v('Market.Utilisation') * craft_months
    running = (v('Operations.Ground_Control_Cost') * v('Spacecraft.Compute_Racks.Power') / 1e9 / 12
               * craft_months)
    expected = (v('Fleet.Finance.Capital') + running) / gpu_hours
    assert Close_(expected[ok], v('Fleet.Finance.Cost_Per_GPU_Hour')[ok], 1e-5)[0]
    # No discounting: NPV = profit = revenue − running costs − capital
    npv = v('Fleet.Finance.Revenue') - v('Fleet.Finance.Operations') - v('Fleet.Finance.Capital')
    assert Close_(npv[ok], v('Fleet.Finance.NPV')[ok], 1e-9)[0]
    assert Close_(npv[ok], v('Fleet.Finance.Profit')[ok], 1e-9)[0]


def test_breakdown_adds_up():
    r = Run_(2000, 5)
    ok = r.Valid
    for site in ('Fleet', 'Ground_Data_Centre'):
        breakdown = [name for name in r.Variables if name.startswith(f'{site}.Breakdown.')]
        total = sum(r.Value_(name) for name in breakdown)
        assert Close_(total[ok], r.Value_(f'{site}.Finance.Cost_Per_GPU_Hour')[ok], 1e-9)[0]


def test_cost_plus_pricing():
    """Selling at exactly break-even gives NPV = 0; any multiple above 1 gives
    a profit, so every valid sample has NPV ≥ 0."""
    r = Run_(300, 6, {'Market.Price_Multiple': {'value': 1.0}})
    ok = r.Valid
    npv, capital = r.Value_('Fleet.Finance.NPV')[ok], r.Value_('Fleet.Finance.Capital')[ok]
    assert np.all(np.abs(npv) < 1e-6 * capital)
    assert Close_(r.Value_('Fleet.Finance.Price')[ok], r.Value_('Fleet.Finance.Breakeven_Price')[ok])[0]
    r = Run_(300, 6)
    ok = r.Valid
    assert np.all(r.Value_('Fleet.Finance.NPV')[ok] >= 0)
    assert np.all(r.Value_('Ground_Data_Centre.Finance.NPV')[ok] >= 0)


def test_fixing_one_parameter_keeps_other_samples():
    a = Run_(50, 9)
    b = Run_(50, 9, {'Market.Price_Multiple': {'value': 1.2}})
    for name in ('Spacecraft.Solar_Panels.Area', 'Spacecraft.Reliability.Target_Lifetime'):
        assert np.array_equal(a.Value_(name), b.Value_(name))


def test_every_variable_is_labelled():
    r = Run_(10, 7)
    for name, variable in r.Variables.items():
        assert variable['label'], name
    # Inputs and outputs share one namespace: the class tree
    assert r.Variables['Spacecraft.Solar_Panels.Area']['input']
    assert not r.Variables['Spacecraft.Solar_Panels.Mass']['input']


def test_normal_distribution():
    r = Run_(20000, 10, {'Spacecraft.Solar_Panels.Efficiency': {
        'distribution': 'normal', 'range': [0.25, 0.02], 'bounds': [0.2, 0.3]}})
    x = r.Value_('Spacecraft.Solar_Panels.Efficiency')
    assert abs(x.mean() - 0.25) < 0.001 and abs(x.std() - 0.02) < 0.002
    assert x.min() >= 0.2 and x.max() <= 0.3


def test_fleet_loop_matches_cohort_by_cohort():
    """The fleet's running totals give exactly what you get by tracking every
    month's launch batch separately and ageing each one."""
    r = Run_(60, 11, {'Fleet.Size': {'range': [50, 5000], 'scale': 'log'},
                      'Deployment.Launches_Max': {'value': 3}})
    life = r.Simulation.Fleet.Lifecycle
    months = r.History.Months
    launched = r.History.Series['Fleet.Launched'].astype(float)
    hours = np.zeros((len(months), r.N))
    in_service = np.zeros_like(hours)
    for m in months:                       # brute force: every cohort, every month
        for c in range(m + 1):
            age = m - c
            serving = life.Serving_(age)
            in_service[m] += launched[c] * life.Q_Craft ** age * serving
            hours[m] += (launched[c] * life.Q_Compute ** age * life.Running_Fraction_(age)
                         * life.GPU_Hours_Full * serving)
    ok = r.Valid
    for reference, name in [(hours, 'Fleet.GPU_Hours'), (in_service, 'Fleet.In_Service')]:
        got = r.History.Series[name][:, ok].astype(float)
        scale = np.abs(reference[:, ok]).max(0)              # series are stored as float32
        assert np.all(np.abs(got - reference[:, ok]) <= 1e-6 * scale), name
    assert Close_(hours.sum(0)[ok], r.Value_('Fleet.Finance.GPU_Hours')[ok], 1e-7)[0]


def test_steady_state_matches_long_run():
    """Once the constellation is full, the simulation's cost per GPU-hour in a
    late window approaches the steady-state figure."""
    r = Run_(300, 12, {
        'Fleet.Size': {'value': 200}, 'Spacecraft.Reliability.Target_Lifetime': {'value': 4},
        'Scale_Efficiency.Manufacturing_Learning_Rate': {'value': 1.0},
        'Scale_Efficiency.Launch_Learning_Rate': {'value': 1.0},
        'Deployment.Launches_Start': {'value': 1000}, 'Deployment.Launches_Max': {'value': 1000}})
    ok = r.Valid
    h = r.History.Series
    window = slice(12 * 10, 12 * 26)     # after the build-up; four whole 4-year replacement waves
    cost = h['Fleet.Finance.Capital'][window].astype(float).sum(0) + h['Fleet.Finance.Operations'][window].astype(float).sum(0)
    hours = h['Fleet.GPU_Hours'][window].astype(float).sum(0)
    ratio = (cost / hours)[ok] / r.Value_('Steady_State.Cost_Per_GPU_Hour')[ok]
    assert np.all(np.abs(ratio - 1) < 0.05), ratio.min()
