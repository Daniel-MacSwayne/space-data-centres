"""Model tests: the design and the monthly finance reduce to simple closed
forms when nothing changes over time."""
from pathlib import Path

import numpy as np

from spacedc import Config_, Simulation_
from spacedc.config import Inputs_
from spacedc.economics import Learning_Curve_

ROOT = Path(__file__).resolve().parent.parent

def Run_(n, seed, overrides=None, record=True):
    return Simulation_(Config_.Load_().With_(overrides).Sample_(n=n, seed=seed), Record=record).Run_()


def Close_(a, b, rtol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    same_nan = np.isnan(a) & np.isnan(b)
    same_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    ok = np.isclose(a, b, rtol=rtol, atol=0) | same_nan | same_inf
    return ok.all(), np.flatnonzero(~ok)[:5]


def No_Learning_(n=2000, seed=3):
    """One spacecraft per sample, no learning: costs are first-unit costs."""
    one = {'value': 1.0}
    return Run_(n, seed, {'Fleet.Size': one, 'Scale_Efficiency.Manufacturing_Learning_Rate': one,
                          'Scale_Efficiency.Launch_Learning_Rate': one})


def test_compute_sized_for_end_of_life():
    """Compute is continuous (a custom rack is built to fit) and sized so that
    racks + cooling + bus overhead use exactly the design end-of-life solar
    power: every rack runs for the whole target life."""
    r = Run_(2000, 3)
    v = r.Value_
    eol = v('Spacecraft.Solar_Panels.Power_EOL')
    cooling = v('Spacecraft.Thermal_System.Cooling_Loop.Power_Fraction')
    overhead = v('Spacecraft.Bus.Overhead_Power')
    ok = eol > overhead
    assert Close_(overhead, v('Spacecraft.Bus.Overhead_Fraction') * v('Spacecraft.Solar_Panels.Power'))[0]
    assert Close_((v('Spacecraft.Compute_Racks.Power') * (1 + cooling) + overhead)[ok], eol[ok])[0]
    assert Close_(v('Spacecraft.Compute_Racks.Heat_Load')[ok], eol[ok])[0]
    assert Close_(v('Fleet.Lifecycle.Solar_Power_EOL'), eol)[0]
    assert np.all(v('Fleet.Lifecycle.Running_Fraction_EOL')[ok] > 1 - 1e-9)


def test_capital_without_learning():
    """With no learning, each spacecraft costs its hardware plus its share of a
    launch (insurance is an operations cost)."""
    r = No_Learning_()
    v = r.Value_
    ok = r.Valid & (v('Fleet.Built') > 0)
    expected = v('Spacecraft.Cost') + v('Launch_Vehicle.Price_Share')
    assert Close_(expected[ok], v('Fleet.Capital.Total')[ok])[0]


def test_ground_capital_without_learning():
    r = No_Learning_()
    v = r.Value_
    ok = r.Valid & (v('Fleet.Built') > 0)
    expected = (v('Spacecraft.Compute_Racks.Cost')
                + v('Ground_Data_Centre.Facility_Cost') * v('Spacecraft.Compute_Racks.Power') / 1e9)
    assert Close_(expected[ok], v('Ground_Data_Centre.Capital.Total')[ok])[0]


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
