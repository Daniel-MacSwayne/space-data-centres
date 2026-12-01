"""The simulation: initialise every sample, then step through the months."""
import numpy as np

from . import capital as capital_
from . import finance, ground, market, operations
from .config import load_config, sample_parameters
from .history import History
from .launch import plan_launch
from .results import Results
from .spacecraft import design_spacecraft


def run(config=None, n=None, seed=None, overrides=None, record=None):
    """Run the Monte Carlo simulation.

    config     parsed YAML (default: config/parameters.yaml)
    n, seed    samples and random seed (default: from the config)
    overrides  {'spacecraft.solar.area': {'range': [500, 5000]}, ...}
    record     names of monthly series to keep (default: all, see History)
    """
    config = config or load_config()
    p = sample_parameters(config, n, seed, overrides)
    return simulate(p, config, record)


def simulate(p, config, record=None):
    # Faulty samples (no racks, too heavy to launch) give inf/NaN on purpose
    with np.errstate(divide='ignore', invalid='ignore'):
        return _simulate(p, config, record)


def _simulate(p, config, record=None):
    # ---- Initialise (t = 0) ----
    craft = design_spacecraft(p)
    launch = plan_launch(craft, p)
    space_capital = capital_.space_capital(craft, launch, p)
    ground_capital = capital_.ground_capital(craft, p)

    space = finance.Ledger(space_capital.total)
    earth = finance.Ledger(ground_capital.total)
    n_months = int(np.ceil(np.max(p.operations.lifetime) * 12))
    history = History(n_months, p.n, record)

    # ---- Monthly time steps ----
    for month in range(n_months):
        clock = operations.get_clock(month, p)
        mkt = market.get_market(p, clock)

        # Space
        power = operations.get_power(craft, p, clock)
        ops = operations.get_space_operations(craft, power, p, clock)
        space.record_month(clock, ops.gpu_hours, mkt,
                           ground.get_space_costs(craft, p, clock), p.market.discount_rate)

        # Ground (same compute, same market)
        ground_ops = ground.get_ground_operations(craft, p, clock)
        earth.record_month(clock, ground_ops.gpu_hours, mkt,
                           ground.get_ground_costs(craft, p, clock), p.market.discount_rate)

        history.record(month, power=power, ops=ops, market=mkt, space=space, ground=earth)

    # ---- Results ----
    space_life = space.summarise(p.market.profit_margin, p.market.discount_rate)
    ground_life = earth.summarise(p.market.profit_margin, p.market.discount_rate)
    return Results(
        params=p, config=config, spacecraft=craft, launch=launch,
        capital=capital_.Capital(space=space_capital, ground=ground_capital),
        finance=finance.Finance(space=space_life, ground=ground_life,
                                comparison=finance.compare(space_life, ground_life)),
        breakdown=finance.Breakdown(
            space=finance.space_breakdown(craft, launch, space_capital, space),
            ground=finance.ground_breakdown(ground_capital, earth)),
        history=history,
    )


def simulate_path(results, index):
    """Re-run one sample with its full monthly history (for the path view)."""
    p = results.params.select(index)
    return simulate(p, results.config)
