"""The simulation.

    design the spacecraft (t = 0)
    for each month:
        launch this month's spacecraft
        age the fleet: degradation, failures, losses, throttling, retirement
        record capital, revenue and costs (space, and the ground equivalent)
"""
import numpy as np

from . import capital as capital_
from . import deployment as deployment_
from . import finance, ground, market, operations, steady
from .config import load_config, sample_parameters
from .history import History
from .launch import plan_launch
from .results import Results
from .spacecraft import design_spacecraft


def run(config=None, n=None, seed=None, overrides=None, record=True):
    """Run the Monte Carlo simulation.

    config     parsed YAML (default: config/parameters.yaml)
    n, seed    samples and random seed (default: from the config)
    overrides  {'spacecraft.solar.area': {'range': [500, 5000]}, ...}
    record     keep the monthly series (needed for plots over time)
    """
    config = config or load_config()
    p = sample_parameters(config, n, seed, overrides)
    return simulate(p, config, record)


def simulate(p, config, record=True):
    # Faulty samples (no racks, too heavy to launch) give inf/NaN on purpose
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        return _simulate(p, config, record)


def duration_months(config):
    return int(round(config['simulation']['simulation_duration']['value'] * 12))


def _simulate(p, config, record=True):
    # ---- Design one spacecraft (t = 0) ----
    craft = design_spacecraft(p)
    launch = plan_launch(craft, p)
    ground_capital = capital_.ground_capital(craft, p)

    n_months = duration_months(config)
    ageing = operations.Ageing(craft, p)
    fleet = operations.Fleet(ageing, n_months, p.n)
    builder = capital_.Builder(craft, launch, p)
    space = finance.Ledger(n_months, p.n, p.economics.market.discount_rate)
    earth = finance.Ledger(n_months, p.n, p.economics.market.discount_rate)
    history = History(n_months, p.n) if record else None
    in_service = np.zeros((n_months, p.n))

    def launch_rule(month, still_in_service):
        """Top the constellation up, within the launch rate."""
        return deployment_.launches_this_month(p, month, launch.spacecraft_per_launch,
                                               still_in_service)

    # ---- Monthly time steps ----
    for month in range(n_months):
        state, priced_space, priced_ground = fleet.step(month, launch_rule)   # age, retire, launch
        in_service[month] = state.in_service

        capital, launch_insurance = builder.build(state.launched)
        space.record_month(
            month, capital=capital, gpu_hours=state.gpu_hours, priced_hours=priced_space,
            costs=ground.space_costs(craft, p, state.in_service, builder.average_spacecraft_cost,
                                     launch_insurance))
        earth.record_month(
            month, capital={'racks': state.launched * ground_capital.compute,
                            'facility': state.launched * ground_capital.facility},
            gpu_hours=ground.ground_gpu_hours(craft, p, state.active), priced_hours=priced_ground,
            costs=ground.ground_costs(craft, p, state.active))

        if record:
            history.record(month, fleet=state)

    # ---- Pricing: cost-plus, now that every cost is known ----
    multiple = p.economics.market.price_multiple
    space_life, space_months, space_price = space.settle(multiple)
    ground_life, ground_months, _ = earth.settle(multiple)
    if record:
        average_price = finance.safe_divide(space_months.revenue, space.hours)
        history.record(None, market=market.MarketMonth(gpu_hour_price=average_price),
                       space=space_months, ground=ground_months)

    # ---- Results ----
    deploy = deployment_.summarise(fleet.launches, in_service, launch.spacecraft_per_launch, p)
    space_capital = builder.summarise()
    return Results(
        params=p, config=config, spacecraft=craft, launch=launch, deployment=deploy,
        end_of_life=operations.end_of_life(ageing),
        capital=capital_.Capital(space=space_capital, ground=ground_capital),
        costs=finance.Costs(space=finance.space_costs(space), ground=finance.ground_costs(earth)),
        finance=finance.Finance(space=space_life, ground=ground_life,
                                comparison=finance.compare(space_life, ground_life)),
        breakdown=finance.Breakdown(space=finance.space_breakdown(craft, space),
                                    ground=finance.ground_breakdown(earth)),
        steady_state=steady.steady_state(ageing, craft, space_capital, ground_capital, launch, p),
        history=history,
    )


def simulate_path(results, index):
    """Re-run one sample (for the path view)."""
    return simulate(results.params.select(index), results.config)
