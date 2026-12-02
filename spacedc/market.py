"""Market: the GPU-hour price.

Cost-plus pricing sets the price for new hardware at the end of the run. Each
satellite's price then falls with its own age (older GPUs earn less), at the
yearly price decline; see operations.Ageing.q_price.
"""
from .core import out, result


@result
class MarketMonth:
    gpu_hour_price: object = out('Average GPU-hour price', '$/GPU-h',
                                 'Revenue / GPU-hours this month, across satellites of every age.',
                                 basis='intensive')
