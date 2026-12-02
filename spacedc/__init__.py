"""Monte Carlo model of AI data centres in orbit versus on the ground.

    from spacedc import Config_, Simulation_
    inputs = Config_.Load_().Sample_(n=1000, seed=1)     # defaults: config/parameters.yaml
    results = Simulation_(inputs).Run_()
    results.Value_('Fleet.Finance.Breakeven_Price')
"""
from .config import Config_                 # noqa: F401
from .simulation import Simulation_         # noqa: F401
