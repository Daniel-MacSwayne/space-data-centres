"""The fleet in orbit, updated month by month.

Every spacecraft ages each month: its solar panels degrade, GPUs fail, and the
whole spacecraft may be lost. Once the panels can no longer power every rack,
racks are throttled. Spacecraft retire at the end of their life (the last
month may be partial).

The fleet is held as running totals (pools) that decay each month, rather
than one record per launch: degradation and failures are exponential, so a
pool of spacecraft of mixed ages decays by the same monthly factor. Cohorts
move between pools when they reach a known age (start of throttling, no
power left, retirement). Each month therefore costs the same however many
cohorts are in orbit.
"""
import numpy as np

from .core import HOURS_PER_MONTH, out, result, safe_divide


# ---------------------------------------------------------------------------
# Per-spacecraft rates and the ages at which things change
# ---------------------------------------------------------------------------

class Ageing:
    """Monthly factors and threshold ages (in months) for one spacecraft design."""

    def __init__(self, craft, p):
        f = craft.thermal.power_fraction
        self.solar0 = craft.solar.power                          # W at launch
        self.overhead = p.spacecraft.bus.overhead_power
        self.needed = (1 + f) * craft.compute.power              # W to run every rack
        self.gpus = craft.compute.gpus
        self.compute_power = craft.compute.power
        self.gpu_hours_full = craft.compute.gpus * HOURS_PER_MONTH * p.economics.market.utilisation

        # Monthly survival and degradation factors
        self.q_degrade = (1 - p.spacecraft.solar.degradation_per_year) ** (1 / 12)
        self.q_gpu = (1 - p.spacecraft.compute.gpu_failure_rate) ** (1 / 12)
        self.q_craft = (1 - p.spacecraft.reliability.spacecraft_loss_rate) ** (1 / 12)
        # GPU-hour price falls with the hardware's age (new hardware sells at the
        # new-hardware price): price relative to new = q_price^age
        self.q_price = (1 - p.economics.market.price_decline) ** (1 / 12)

        # Age when racks start to be throttled (solar < overhead + racks), and
        # when nothing can run (solar ≤ overhead). inf if never.
        with np.errstate(divide='ignore', invalid='ignore'):
            ln_q = np.log(self.q_degrade)
            start = np.log(safe_divide(self.overhead + self.needed, self.solar0)) / ln_q
            stop = np.log(safe_divide(self.overhead, self.solar0)) / ln_q
        self.throttle_age = np.where(ln_q < 0, np.floor(np.nan_to_num(start, nan=np.inf)) + 1, np.inf)
        self.dark_age = np.where(ln_q < 0, np.ceil(np.nan_to_num(stop, nan=np.inf)), np.inf)

        # Retirement. Each batch retires gradually: satellites live the Satellite
        # Lifetime ± spread, modelled as SPLIT equal sub-batches with lifetimes
        # spread evenly over that range. A sub-batch with life L (months)
        # serves clip(L - a, 0, 1) of month a.
        rel = p.spacecraft.reliability
        self.life_months = rel.mean_satellite_lifetime * 12                 # nominal
        offsets = (np.arange(self.SPLIT) + 0.5) / self.SPLIT * 2 - 1    # e.g. -0.8 … 0.8
        spread = getattr(rel, 'lifetime_spread', 0.0)
        self.lives = ((1 + offsets[:, None] * np.atleast_1d(spread)[None, :])
                      * np.atleast_1d(self.life_months)[None, :])        # (SPLIT, n)
        self.retire_ages = np.ceil(self.lives)                       # first age with no service
        self.last_ages = self.retire_ages - 1                        # last (maybe partial) month
        self.last_fractions = self.lives - self.last_ages

    SPLIT = 5

    def serving(self, age):
        """Share of a batch still in its service life at this age (ignoring losses)."""
        return np.clip(self.lives - age, 0, 1).mean(axis=0)

    def not_retired_by(self, age):
        """Share of a batch whose sub-batches retire after this age."""
        return (self.retire_ages > age).mean(axis=0)

    def running_fraction(self, age):
        """Fraction of racks one spacecraft can power at this age."""
        solar = self.solar0 * self.q_degrade ** age
        return np.clip(safe_divide(solar - self.overhead, self.needed), 0, 1)


# ---------------------------------------------------------------------------
# What the fleet is doing in one month
# ---------------------------------------------------------------------------

@result
class FleetMonth:
    launched: object = out('Spacecraft launched this month', 'spacecraft', '', basis='fleet')
    launched_total: object = out('Spacecraft launched to date', 'spacecraft', '', basis='fleet')
    in_service: object = out('Spacecraft in service', 'spacecraft',
                             'Launched, not yet lost or retired.', basis='fleet')
    solar_power: object = out('Fleet solar power', 'W',
                              'Output of every spacecraft in service, after degradation.', basis='fleet')
    gpus_running: object = out('GPUs running', 'GPU',
                               'GPUs alive and powered, averaged over the month.', basis='fleet')
    compute_power: object = out('Fleet compute power running', 'W',
                                'Power drawn by the running racks.', basis='fleet')
    gpu_hours: object = out('GPU-hours sold', 'GPU-h', 'GPU-hours sold this month.', basis='fleet')
    active: object = out('Spacecraft in their service life', 'spacecraft',
                         'Launched and not retired, including any lost (the ground equivalent '
                         'runs all of these).', basis='fleet')


class Fleet:
    """Running totals for the fleet, for every sample.

    Pools (ages at the start of the month):
      count     spacecraft in their service life (no losses), for running costs
      craft     Σ N · q_craft^a                     spacecraft not lost
      solar     Σ N · (q_craft · q_degrade)^a      for fleet solar power
      full      Σ N · (q_craft · q_gpu)^a          cohorts powering every rack
      part      Σ N · (q_craft · q_gpu)^a          cohorts being throttled
      part_deg  Σ N · (q_craft · q_gpu · q_degrade)^a
    Throttled cohorts run (solar0 · q_degrade^a − overhead) / needed of their
    racks, so their GPU-hours follow from `part` and `part_deg`.

    Each compute pool also has a price-weighted twin (suffix _p) that decays by
    the age-based price factor too, giving GPU-hours × price relative to new.
    """

    POOLS = ('count', 'count_p', 'craft', 'solar',
             'full', 'part', 'part_deg', 'full_p', 'part_p', 'part_deg_p')

    def __init__(self, ageing, n_months, n):
        self.g = ageing
        self.launches = np.zeros((n_months, n))   # filled in as spacecraft are launched
        for name in self.POOLS:
            setattr(self, name, np.zeros(n))
        self.launched_total = np.zeros(n)
        self.cols = np.arange(n)

    def cohort(self, month, age):
        """Spacecraft launched `age` months before `month` (age per sample)."""
        c = month - age
        ok = np.isfinite(c) & (c >= 0) & (c < len(self.launches))
        return np.where(ok, self.launches[np.where(ok, c, 0).astype(int), self.cols], 0.0)

    def step(self, month, launch_rule):
        """Age the fleet one month, retire, launch (launch_rule decides how
        many from the spacecraft still in service), and return what the fleet
        does this month, plus its price-weighted GPU-hours (space, ground)."""
        a = self.g
        qc = a.q_craft * a.q_gpu                  # compute survival per month
        flavours = (('', 1.0), ('_p', a.q_price))   # plain, and weighted by price
        if month > 0:                             # everything already in orbit ages
            self.count_p *= a.q_price
            self.craft *= a.q_craft
            self.solar *= a.q_craft * a.q_degrade
            for f, x in flavours:
                for name, q in (('full', qc), ('part', qc), ('part_deg', qc * a.q_degrade)):
                    getattr(self, name + f)[:] *= q * x

        # Cohorts starting to be throttled, or going dark (the part not yet retired)
        t, d = np.nan_to_num(a.throttle_age, posinf=0), np.nan_to_num(a.dark_age, posinf=0)
        moving = self.cohort(month, a.throttle_age) * a.not_retired_by(a.throttle_age)
        dark = np.where(a.dark_age > a.throttle_age,
                        self.cohort(month, a.dark_age) * a.not_retired_by(a.dark_age), 0)
        for f, x in flavours:
            m = moving * (qc * x) ** t
            getattr(self, 'full' + f)[:] -= m
            into = np.where(a.dark_age > a.throttle_age, m, 0)
            getattr(self, 'part' + f)[:] += into
            getattr(self, 'part_deg' + f)[:] += into * a.q_degrade ** t
            k = dark * (qc * x) ** d
            getattr(self, 'part' + f)[:] -= k
            getattr(self, 'part_deg' + f)[:] -= k * a.q_degrade ** d

        # Retirement at the end of life, one sub-batch at a time
        for k in a.retire_ages:
            gone = self.cohort(month, k) / a.SPLIT
            self.count -= gone
            self.count_p -= gone * a.q_price ** k
            self.craft -= gone * a.q_craft ** k
            self.solar -= gone * (a.q_craft * a.q_degrade) ** k
            in_full = k <= a.throttle_age
            in_part = (k > a.throttle_age) & (k <= a.dark_age)
            for f, x in flavours:
                weight = gone * (qc * x) ** k
                getattr(self, 'full' + f)[:] -= np.where(in_full, weight, 0)
                getattr(self, 'part' + f)[:] -= np.where(in_part, weight, 0)
                getattr(self, 'part_deg' + f)[:] -= np.where(in_part, weight * a.q_degrade ** k, 0)
        tiny = 1e-9 * self.launched_total               # remove rounding noise
        for name in self.POOLS:
            pool = getattr(self, name)
            pool[pool < tiny] = 0

        # Launch: top the constellation back up (age 0 this month)
        new = launch_rule(month, self.craft.copy())     # spacecraft still in service
        self.launches[month] = new
        self.launched_total += new
        for name in ('count', 'count_p', 'craft', 'solar', 'full', 'full_p'):
            getattr(self, name)[:] += new

        # This month's totals (running = spacecraft-equivalents with every rack running)
        needed = np.where(a.needed > 0, a.needed, 1)
        running = {f: getattr(self, 'full' + f)
                   + safe_divide(a.solar0 * getattr(self, 'part_deg' + f)
                                 - a.overhead * getattr(self, 'part' + f), needed)
                   for f, _ in flavours}
        count, count_p = self.count.copy(), self.count_p.copy()
        craft, solar = self.craft.copy(), a.solar0 * self.solar

        # Sub-batches in their last month only serve part of it
        for age, fraction in zip(a.last_ages, a.last_fractions):
            short = self.cohort(month, age) / a.SPLIT * (1 - fraction)
            count -= short
            count_p -= short * a.q_price ** age
            craft -= short * a.q_craft ** age
            solar -= short * a.solar0 * (a.q_craft * a.q_degrade) ** age
            for f, x in flavours:
                running[f] = running[f] - short * (qc * x) ** age * a.running_fraction(age)

        run_, run_p = np.maximum(running[''], 0), np.maximum(running['_p'], 0)
        state = FleetMonth(
            launched=new, launched_total=self.launched_total.copy(),
            in_service=np.maximum(craft, 0), solar_power=np.maximum(solar, 0),
            gpus_running=run_ * a.gpus,
            compute_power=run_ * a.compute_power,
            gpu_hours=run_ * a.gpu_hours_full,
            active=np.maximum(count, 0),
        )
        # GPU-hours × price relative to new hardware, for space and the ground
        return state, run_p * a.gpu_hours_full, np.maximum(count_p, 0) * a.gpu_hours_full


# ---------------------------------------------------------------------------
# One spacecraft at the end of its life
# ---------------------------------------------------------------------------

@result
class EndOfLife:
    solar_power: object = out('Solar panel power, EOL', 'W',
                              'One spacecraft in its last month of service.')
    running_fraction: object = out('Racks running, EOL', '',
                                   'Fraction of racks the degraded panels can still power.',
                                   basis='intensive')
    gpus_alive: object = out('GPUs not failed, EOL', '', 'Fraction of GPUs still working.',
                             basis='intensive')
    survival: object = out('Chance spacecraft survives to EOL', '',
                           'Probability the spacecraft is not lost before its last month.',
                           basis='intensive')


def end_of_life(ageing):
    """One spacecraft in its last month (read from the same ageing rules)."""
    age = np.ceil(ageing.life_months) - 1      # nominal lifetime
    return EndOfLife(
        solar_power=ageing.solar0 * ageing.q_degrade ** age,
        running_fraction=ageing.running_fraction(age),
        gpus_alive=ageing.q_gpu ** age,
        survival=ageing.q_craft ** age,
    )
