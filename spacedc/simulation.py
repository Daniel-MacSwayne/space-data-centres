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
from . import finance, ground, market, operations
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


def build_horizon_months(config):
    return int(round(config['simulation']['build_horizon']['value'] * 12))


def _simulate(p, config, record=True):
    # ---- Design one spacecraft and plan the build-out (t = 0) ----
    craft = design_spacecraft(p)
    launch = plan_launch(craft, p)
    launches, deploy = deployment_.schedule(p, launch.spacecraft_per_launch,
                                            build_horizon_months(config))
    space_capital = capital_.space_capital(craft, launch, p, deploy.fleet_size)
    ground_capital = capital_.ground_capital(craft, p)

    ageing = operations.Ageing(craft, p)
    fleet = operations.Fleet(ageing, launches)
    space = finance.Ledger(p.n, p.market.discount_rate)
    earth = finance.Ledger(p.n, p.market.discount_rate)

    last_launch = np.flatnonzero(launches.any(axis=1))
    n_months = (last_launch[-1] + 1 if len(last_launch) else 1) + int(np.ceil(np.max(ageing.life_months)))
    history = History(n_months, p.n) if record else None

    # ---- Monthly time steps ----
    for month in range(n_months):
        state = fleet.step(month)                          # launch, age, retire
        profile, mkt = market.get_market(p, month)

        space_month = space.record_month(
            month, capital=state.launched * space_capital.total, gpu_hours=state.gpu_hours,
            price=mkt.gpu_hour_price, price_profile=profile,
            costs=ground.space_costs(craft, p, state.active))
        ground_month = earth.record_month(
            month, capital=state.launched * ground_capital.total,
            gpu_hours=ground.ground_gpu_hours(craft, p, state.active),
            price=mkt.gpu_hour_price, price_profile=profile,
            costs=ground.ground_costs(craft, p, state.active))

        if record:
            history.record(month, fleet=state, market=mkt, space=space_month, ground=ground_month)

    # ---- Results ----
    space_life = space.summarise(p.market.profit_margin)
    ground_life = earth.summarise(p.market.profit_margin)
    return Results(
        params=p, config=config, spacecraft=craft, launch=launch, deployment=deploy,
        end_of_life=operations.end_of_life(ageing),
        capital=capital_.Capital(space=space_capital, ground=ground_capital),
        finance=finance.Finance(space=space_life, ground=ground_life,
                                comparison=finance.compare(space_life, ground_life)),
        breakdown=finance.Breakdown(
            space=finance.space_breakdown(craft, space_capital, space, deploy.fleet_size),
            ground=finance.ground_breakdown(ground_capital, earth, deploy.fleet_size)),
        history=history,
    )


def simulate_path(results, index):
    """Re-run one sample (for the path view)."""
    return simulate(results.params.select(index), results.config)
