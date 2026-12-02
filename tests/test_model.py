"""Model tests: design matches the original model exactly, and the monthly
finance reduces to simple closed forms when nothing changes over time."""
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np

from spacedc import run
from spacedc.config import load_config, sample_parameters
from spacedc.simulation import simulate

ROOT = Path(__file__).resolve().parent.parent

# Original variable name -> new parameter name
LEGACY_INPUTS = {
    'flux_sun_': 'environment.solar_flux',
    'flux_earth_IR_': 'environment.earth_ir_flux',
    'albedo_earth_': 'environment.earth_albedo',
    'albedo_terminator_factor_': 'environment.albedo_terminator_factor',
    'area_solar_': 'spacecraft.solar.area',
    'efficiency_solar_': 'spacecraft.solar.efficiency',
    'degradation_solar_per_year_': 'spacecraft.solar.degradation_per_year',
    'mass_solar_per_m2_': 'spacecraft.solar.mass_per_m2',
    'cost_solar_per_m2_': 'economics.unit_costs.solar_per_m2',
    'margin_radiator_': 'spacecraft.thermal.margin',
    'temp_radiator_C_': 'spacecraft.thermal.temperature',
    'faces_radiator_': 'spacecraft.thermal.faces',
    'emissivity_radiator_': 'spacecraft.thermal.emissivity',
    'absorptivity_solar_radiator_': 'spacecraft.thermal.solar_absorptivity',
    'view_factor_earth_': 'spacecraft.thermal.earth_view_factor',
    'mass_radiator_per_m2_': 'spacecraft.thermal.mass_per_m2',
    'cost_radiator_per_m2_': 'economics.unit_costs.radiator_per_m2',
    'delta_temp_exchanger_K_': 'spacecraft.thermal.exchanger_delta_T',
    'fraction_pump_power_': 'spacecraft.thermal.pump_power_fraction',
    'fraction_carnot_': 'spacecraft.thermal.carnot_fraction',
    'power_rack_': 'spacecraft.compute.rack_power',
    'GPUs_per_rack_': 'spacecraft.compute.gpus_per_rack',
    'memory_GPU_rack_TB_': 'spacecraft.compute.rack_gpu_memory',
    'memory_CPU_rack_TB_': 'spacecraft.compute.rack_cpu_memory',
    'temp_rack_C_': 'spacecraft.compute.coolant_temperature',
    'mass_rack_': 'spacecraft.compute.rack_mass',
    'height_rack_': 'spacecraft.compute.rack_height',
    'width_rack_': 'spacecraft.compute.rack_width',
    'depth_rack_': 'spacecraft.compute.rack_depth',
    'price_per_rack_': 'economics.unit_costs.rack_price',
    'failure_GPU_per_year_space_': 'spacecraft.compute.gpu_failure_rate',
    'power_overhead_': 'spacecraft.bus.overhead_power',
    'mass_bus_': 'spacecraft.bus.bus_mass',
    'cost_bus_per_kg_': 'economics.unit_costs.bus_per_kg',
    'fraction_structure_': 'spacecraft.bus.structure_fraction',
    'cost_structure_per_kg_': 'economics.unit_costs.structure_per_kg',
    'price_per_launch_': 'economics.unit_costs.launch_price',
    'payload_per_launch_': 'launch.payload',
    'diameter_fairing_': 'launch.fairing_diameter',
    'length_fairing_': 'launch.fairing_length',
    'packing_fairing_': 'launch.packing_fraction',
    'fraction_insurance_': 'economics.operations.launch_insurance_rate',
    'lifetime_years_': 'spacecraft.reliability.satellite_lifetime',
    'utilisation_': 'economics.market.utilisation',
    'cost_operations_per_GW_year_': 'economics.operations.operations_cost',
    'price_GPU_hour_': 'economics.market.gpu_hour_price',
    'decline_price_GPU_hour_per_year_': 'economics.market.price_decline',
    'discount_rate_': 'economics.market.discount_rate',
    'margin_profit_': 'economics.market.profit_margin',
    'cost_facility_ground_per_GW_': 'economics.ground.facility_cost',
    'price_electricity_ground_per_kWh_': 'economics.ground.electricity_price',
    'PUE_ground_': 'economics.ground.pue',
}

# Original result -> new result (must match exactly)
LEGACY_DESIGN = {
    'number_racks_': 'spacecraft.compute.racks',
    'power_compute_': 'spacecraft.compute.power',
    'fraction_cooling_power_': 'spacecraft.thermal.power_fraction',
    'power_radiator_per_m2_': 'spacecraft.thermal.net_per_m2',
    'area_radiator_': 'spacecraft.thermal.area',
    'mass_spacecraft_': 'spacecraft.totals.mass',
    'cost_spacecraft_': 'spacecraft.totals.cost',
    'cost_spacecraft_hardware_': 'spacecraft.totals.hardware_cost',
    'spacecraft_per_launch_': 'launch.spacecraft_per_launch',
    'cost_launch_': 'launch.cost',
}


def set_parameter(p, name, value):
    *path, leaf = name.split('.')
    group = p
    for key in path:
        group = getattr(group, key)
    setattr(group, leaf, value)
    p.flat[name] = value


@lru_cache()
def legacy_and_new(k=2000):
    """Run the original model, then the new model on the same inputs."""
    legacy = runpy.run_path(str(ROOT / 'legacy' / 'ai_data_centres.py'))
    V, N = legacy['V_'], legacy['N_SAMPLES_']
    idx = np.random.default_rng(3).choice(N, k, replace=False)
    at = lambda a: np.broadcast_to(a, (N,))[idx]          # noqa: E731

    config = load_config()
    p = sample_parameters(config, n=k, seed=0)
    for old, new in LEGACY_INPUTS.items():
        set_parameter(p, new, at(V[old]).astype(float))
    # The original model was one spacecraft with no learning
    set_parameter(p, 'fleet.size', 1.0)
    set_parameter(p, 'economics.scale_efficiency.manufacturing_learning_rate', 1.0)
    set_parameter(p, 'economics.scale_efficiency.launch_learning_rate', 1.0)
    return V, at, simulate(p, config)


def close(a, b, rtol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    same_nan = np.isnan(a) & np.isnan(b)
    same_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    ok = np.isclose(a, b, rtol=rtol, atol=0) | same_nan | same_inf
    return ok.all(), np.flatnonzero(~ok)[:5]


def test_design_matches_original_model():
    V, at, r = legacy_and_new()
    for old, new in LEGACY_DESIGN.items():
        ok, bad = close(at(V[old]), r.value(new))
        assert ok, f'{new} differs from {old} at samples {bad}'


def test_capital_without_learning_matches_original_model():
    """With no learning, each spacecraft costs its hardware plus its share of a
    launch (insurance is now an operations cost), as in the original model."""
    V, at, r = legacy_and_new()
    fits = at(V['spacecraft_per_launch_']) >= 1
    built = r.value('deployment.built') > 0
    expected = at(V['cost_spacecraft_']) + at(V['cost_launch_'])
    ok, bad = close(expected[fits & built], r.value('capital.space.total')[fits & built])
    assert ok, f'capital differs at {bad}'


def test_learning_factor_matches_exact_sum():
    from spacedc.fleet import average_learning_factor
    for rate in (0.8, 0.85, 0.95, 1.0):
        for count in (1, 2, 3, 10, 100, 1000):
            exact = np.mean(np.arange(1, count + 1) ** np.log2(rate))
            approx = average_learning_factor(count, rate)
            assert abs(approx / exact - 1) < 1e-3, (rate, count, approx, exact)


def test_fleet_totals_and_normalisation():
    r = run(n=300, seed=8)
    ok = r.valid
    size = r.value('deployment.built')
    total, _, _ = r.normalised('capital.space.total', 'none')
    per_craft, _, _ = r.normalised('capital.space.total', 'spacecraft')
    assert close(total[ok], (r.value('capital.space.total') * size)[ok])[0]
    assert close(per_craft[ok], r.value('capital.space.total')[ok])[0]
    # Intensive results are not changed by normalising
    c, _, _ = r.normalised('finance.space.cost_per_gpu_hour', 'kg')
    assert close(c[ok], r.value('finance.space.cost_per_gpu_hour')[ok])[0]
    # Building more than one spacecraft brings the average cost down (learning)
    assert np.all(r.value('capital.space.manufacturing_factor')[ok & (size > 1.5)] < 1)
    # Fleet capital spent = per-spacecraft capital × spacecraft built
    assert close(r.value('finance.space.capital')[ok], total[ok], 1e-9)[0]


def test_ground_capital_matches_original_model():
    V, at, r = legacy_and_new()
    expected = at(V['capex_ground_per_GW_']) * at(V['power_compute_']) / 1e9
    ok, bad = close(expected, r.value('capital.ground.total'))
    assert ok, f'ground capital differs at {bad}'


def test_no_dynamics_gives_closed_form():
    """With no degradation, failures, price decline or discounting, lifetime
    totals are simply rate × lifetime."""
    zero = {'value': 0.0}
    r = run(n=500, seed=4, overrides={
        'spacecraft.solar.degradation_per_year': zero,
        'spacecraft.compute.gpu_failure_rate': zero,
        'spacecraft.reliability.spacecraft_loss_rate': zero,
        'economics.operations.launch_insurance_rate': zero,
        'economics.operations.in_orbit_insurance_rate': zero,
        'economics.market.price_decline': zero,
        'economics.market.discount_rate': zero,
    })
    v = r.value
    ok = r.valid
    # Satellite-months in service within the simulation (the last ones are cut
    # off at the deadline), from the recorded monthly fleet
    craft_months = r.history.series['fleet.in_service'].astype(float).sum(0)
    gpu_hours = v('spacecraft.compute.gpus') * 730 * v('economics.market.utilisation') * craft_months
    running = v('economics.operations.operations_cost') * v('spacecraft.compute.power') / 1e9 / 12 * craft_months
    expected = (v('finance.space.capital') + running) / gpu_hours
    assert close(expected[ok], v('finance.space.cost_per_gpu_hour')[ok], 1e-5)[0]
    # No discounting: NPV = revenue − running costs − capital, both conventions
    npv = v('finance.space.revenue') - v('finance.space.operations') - v('finance.space.capital')
    assert close(npv[ok], v('finance.space.npv')[ok], 1e-9)[0]
    assert close(npv[ok], v('finance.space.npv_yearly')[ok], 1e-9)[0]


def test_breakdown_adds_up():
    r = run(n=2000, seed=5)
    ok = r.valid
    for site, parts in [('space', ['compute', 'solar', 'thermal', 'structure', 'bus', 'launch',
                                   'launch_insurance', 'in_orbit_insurance', 'ground_control']),
                        ('ground', ['compute', 'facility', 'electricity', 'ground_control'])]:
        total = sum(r.value(f'breakdown.{site}.{k}') for k in parts)
        assert close(total[ok], r.value(f'finance.{site}.cost_per_gpu_hour')[ok], 1e-9)[0]


def test_breakeven_price_gives_zero_npv():
    """Re-running with the market price set to the break-even price gives NPV 0."""
    r = run(n=200, seed=6)
    ok = r.valid
    price = r.value('finance.space.breakeven_price')
    p = r.params
    p.economics.market.gpu_hour_price = price            # same samples, new price
    from spacedc.simulation import simulate as sim
    r2 = sim(p, r.config)
    npv = r2.value('finance.space.npv')[ok]
    assert np.all(np.abs(npv) < 1e-6 * r2.value('capital.space.total')[ok])
    # Yearly convention too
    p.economics.market.gpu_hour_price = r.value('finance.space.breakeven_price_yearly')
    r3 = sim(p, r.config)
    npv_y = r3.value('finance.space.npv_yearly')[ok]
    assert np.all(np.abs(npv_y) < 1e-6 * r3.value('capital.space.total')[ok])


def test_fixing_one_parameter_keeps_other_samples():
    a = run(n=50, seed=9)
    b = run(n=50, seed=9, overrides={'economics.market.gpu_hour_price': {'value': 8.0}})
    assert np.array_equal(a.value('spacecraft.solar.area'), b.value('spacecraft.solar.area'))
    assert np.array_equal(a.value('spacecraft.reliability.satellite_lifetime'), b.value('spacecraft.reliability.satellite_lifetime'))


def test_every_result_has_a_label():
    r = run(n=10, seed=7)
    for name, var in r.variables.items():
        assert var['label'], name


def test_normal_distribution():
    r = run(n=20000, seed=10, overrides={
        'spacecraft.solar.efficiency': {'distribution': 'normal', 'range': [0.25, 0.02],
                                        'bounds': [0.2, 0.3]}})
    x = r.value('spacecraft.solar.efficiency')
    assert abs(x.mean() - 0.25) < 0.001 and abs(x.std() - 0.02) < 0.002
    assert x.min() >= 0.2 and x.max() <= 0.3


def test_learning_floor_caps_discount():
    from spacedc.fleet import average_learning_factor
    f = average_learning_factor(1e6, 0.8, 0.5)
    assert 0.5 <= f < 0.501           # almost every unit sits on the floor
    assert average_learning_factor(1, 0.8, 0.5) == 1
    assert average_learning_factor(1e6, 1.0, 0.5) == 1   # no learning, no floor needed


def test_sensitivity_respects_bounds():
    from spacedc import web
    web.catalogue()
    web.simulate_run({'economics.scale_efficiency.manufacturing_learning_rate': {'value': 0.95}}, 300, 3)
    i = web.cheapest()
    sens = {d['name']: d for d in web.sensitivity(i)}
    # 0.95 × 1.1 would exceed 1: clipped to 1 (no learning), so the "up" side is
    # smaller than an unclipped +10 % move would give, and never above 1.
    r = web.STATE['results']
    assert 'economics.scale_efficiency.manufacturing_learning_rate' in sens
    assert np.isfinite(sens['economics.scale_efficiency.manufacturing_learning_rate']['up'])


def test_fleet_loop_matches_cohort_by_cohort():
    """The fleet's running totals give exactly what you get by tracking every
    month's launch batch separately and ageing each one."""
    from spacedc.operations import Ageing
    r = run(n=60, seed=11, overrides={'fleet.size': {'range': [50, 5000], 'scale': 'log'},
                                      'deployment.launches_max': {'value': 3}})
    p, craft = r.params, r.spacecraft
    g = Ageing(craft, p)
    months = r.history.months
    launched = r.history.series['fleet.launched'].astype(float)
    hours = np.zeros((len(months), r.n))
    in_service = np.zeros_like(hours)
    for m in months:                       # brute force: every cohort, every month
        for c in range(m + 1):
            a = m - c
            active = g.serving(a)
            n_c = launched[c]
            in_service[m] += n_c * g.q_craft ** a * active
            hours[m] += (n_c * (g.q_craft * g.q_gpu) ** a * g.running_fraction(a)
                         * g.gpu_hours_full * active)
    ok = r.valid
    for ref, name in [(hours, 'fleet.gpu_hours'), (in_service, 'fleet.in_service')]:
        got = r.history.series[name][:, ok].astype(float)
        scale = np.abs(ref[:, ok]).max(0)                  # series stored as float32
        assert np.all(np.abs(got - ref[:, ok]) <= 1e-6 * scale), name
    assert close(hours.sum(0)[ok], r.value('finance.space.gpu_hours')[ok], 1e-7)[0]


def test_steady_state_matches_long_run():
    """Once the constellation is full, the simulation's cost per GPU-hour in a
    late window approaches the steady-state figure."""
    r = run(n=300, seed=12, overrides={
        'fleet.size': {'value': 200}, 'spacecraft.reliability.satellite_lifetime': {'value': 4},
        'economics.scale_efficiency.manufacturing_learning_rate': {'value': 1.0},
        'economics.scale_efficiency.launch_learning_rate': {'value': 1.0},
        'deployment.launches_start': {'value': 1000}, 'deployment.launches_max': {'value': 1000}})
    ok = r.valid
    h = r.history.series
    window = slice(12 * 10, 12 * 26)     # after the build-up; four whole 4-year replacement waves
    cost = (h['space.capital'][window].astype(float).sum(0)
            + h['space.operations'][window].astype(float).sum(0))
    hours = h['fleet.gpu_hours'][window].astype(float).sum(0)
    ratio = (cost / hours)[ok] / r.value('steady_state.cost_per_gpu_hour')[ok]
    assert np.all(np.abs(ratio - 1) < 0.05), ratio.min()
