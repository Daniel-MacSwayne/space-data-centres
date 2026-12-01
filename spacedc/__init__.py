"""Monte Carlo model of AI data centres in orbit versus on the ground.

    from spacedc import run
    results = run()                       # defaults from config/parameters.yaml
    results.summary['finance.space.cost_per_gpu_hour']
"""
from .simulation import run, simulate_path        # noqa: F401
from .config import load_config, parameter_specs  # noqa: F401
