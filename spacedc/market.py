"""Market conditions each month (deterministic for now; stochastic later)."""
from dataclasses import dataclass


@dataclass
class Market:
    price_profile: object   # price relative to month 0
    gpu_hour_price: object  # $ per GPU-hour this month
    discount: object        # discount factor for cash at the end of this month


def get_market(p, clock):
    profile = (1 - p.market.price_decline) ** clock.years
    discount = (1 + p.market.discount_rate) ** (-(clock.month + 1) / 12)
    return Market(price_profile=profile,
                  gpu_hour_price=p.market.gpu_hour_price * profile,
                  discount=discount)
