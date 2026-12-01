"""Market conditions each month (deterministic for now; stochastic later)."""
from dataclasses import dataclass

from .core import out, result


@result
class MarketMonth:
    gpu_hour_price: object = out('Market GPU-hour price', '$/GPU-h',
                                 'Falls smoothly at the yearly price decline.', basis='intensive')


def get_market(p, month):
    profile = (1 - p.economics.market.price_decline) ** (month / 12)
    return profile, MarketMonth(gpu_hour_price=p.economics.market.gpu_hour_price * profile)
