"""The fleet in orbit, stepped month by month.

Every spacecraft ages each month: its solar panels degrade, GPUs fail, and
the whole spacecraft may be lost. Once the panels can no longer power every
rack, racks are throttled. Spacecraft retire at the end of their life (the
last month may be partial), and the fleet is topped back up to its size.

The fleet is held as running totals (pools) that decay each month, rather
than one record per launch: degradation and failures are exponential, so a
pool of spacecraft of mixed ages decays by the same monthly factor. Cohorts
move between pools when they reach a known age (start of throttling, no
power left, retirement), so each month costs the same however many cohorts
are in orbit.
"""
import numpy as np

from .component import HOURS_PER_MONTH, Component_, Output_, Record_
from .finance import Finance_, Space_Breakdown_, Space_Capital_, Space_Costs_


class Lifecycle_(Component_):
    """One satellite's life: monthly survival and degradation factors, and the
    ages (in months) at which things change.

    Retirement is gradual: satellites live the target lifetime ± the spread (in years),
    modelled as SPLIT equal sub-batches with lifetimes spread evenly
    over that range. A sub-batch with life L serves clip(L − age, 0, 1) of
    the month at that age."""
    Label = 'One satellite over its life'
    SPLIT = 5

    def __init__(self, Spacecraft, Market):
        super().__init__()
        s = Spacecraft
        self.Solar_Power_BOL = s.Solar_Panels.Power
        self.Overhead = s.Bus.Overhead_Power
        self.Needed = (1 + s.Thermal_System.Cooling_Loop.Power_Fraction) * s.Compute_Racks.Power  # to run every rack
        self.GPUs = s.Compute_Racks.GPUs
        self.Compute_Power = s.Compute_Racks.Power
        self.GPU_Hours_Full = s.Compute_Racks.GPUs * HOURS_PER_MONTH * Market.Utilisation

        # Monthly factors
        self.Q_Degrade = (1 - s.Solar_Panels.Degradation_Per_Year) ** (1 / 12)
        self.Q_GPU = (1 - s.Compute_Racks.Rack.GPU_Failure_Rate) ** (1 / 12)
        self.Q_Craft = (1 - s.Reliability.Loss_Rate) ** (1 / 12)
        self.Q_Compute = self.Q_Craft * self.Q_GPU
        self.Q_Price = Market.Monthly_Price_Factor       # price relative to new = Q_Price ** age

        # Age when racks start to be throttled (solar < overhead + racks), and
        # when nothing can run (solar ≤ overhead); inf if never
        ln_q = np.log(self.Q_Degrade)
        start = np.log((self.Overhead + self.Needed) / self.Solar_Power_BOL) / ln_q
        stop = np.log(self.Overhead / self.Solar_Power_BOL) / ln_q
        start = np.maximum(start, 0)
        self.Throttle_Age = np.where(ln_q < 0, np.floor(np.nan_to_num(start, nan=np.inf)) + 1, np.inf)
        self.Dark_Age = np.where(ln_q < 0, np.ceil(np.nan_to_num(stop, nan=np.inf)), np.inf)

        # Retirement, one sub-batch at a time
        reliability = s.Reliability
        self.Life_Months = reliability.Target_Lifetime * 12
        offsets = (np.arange(self.SPLIT) + 0.5) / self.SPLIT * 2 - 1      # −0.8 … 0.8
        self.Lives = np.maximum(self.Life_Months[None, :] + offsets[:, None] * reliability.Lifetime_Spread[None, :] * 12, 1)
        self.Retire_Ages = np.ceil(self.Lives)                 # first age with no service
        self.Last_Ages = self.Retire_Ages - 1                  # last (maybe partial) month
        self.Last_Fractions = self.Lives - self.Last_Ages

    def Serving_(self, age):
        """Share of a batch still in its service life at this age (ignoring losses)."""
        return np.clip(self.Lives - age, 0, 1).mean(axis=0)

    def Not_Retired_By_(self, age):
        """Share of a batch whose sub-batches retire after this age."""
        return (self.Retire_Ages > age).mean(axis=0)

    def Running_Fraction_(self, age):
        """Fraction of racks one spacecraft can power at this age."""
        solar = self.Solar_Power_BOL * self.Q_Degrade ** age
        return np.clip((solar - self.Overhead) / self.Needed, 0, 1)

    @property
    def Last_Month(self):
        """Age in the last month of a nominal life."""
        return np.ceil(self.Life_Months) - 1

    @Output_('Solar panel power, EOL', 'W')
    def Solar_Power_EOL(self):
        """One spacecraft in its last month of service."""
        return self.Solar_Power_BOL * self.Q_Degrade ** self.Last_Month

    @Output_('Racks running, EOL', '', Basis='intensive')
    def Running_Fraction_EOL(self):
        """Fraction of racks the degraded panels can still power."""
        return self.Running_Fraction_(self.Last_Month)

    @Output_('GPUs not failed, EOL', '', Basis='intensive')
    def GPUs_Alive_EOL(self):
        """Fraction of GPUs still working."""
        return self.Q_GPU ** self.Last_Month

    @Output_('Chance spacecraft survives to EOL', '', Basis='intensive')
    def Survival_EOL(self):
        """Probability the spacecraft is not lost before its last month."""
        return self.Q_Craft ** self.Last_Month


class Fleet_Month_(Record_):
    """What the fleet did in one month."""
    Launched = Output_('Spacecraft launched this month', 'spacecraft', '', 'fleet')
    Launched_Total = Output_('Spacecraft launched to date', 'spacecraft', '', 'fleet')
    In_Service = Output_('Spacecraft in service', 'spacecraft', 'Launched, not yet lost or retired.', 'fleet')
    Solar_Power = Output_('Fleet solar power', 'W', 'Output of every spacecraft in service, after degradation.',
                          'fleet')
    GPUs_Running = Output_('GPUs running', 'GPU', 'GPUs alive and powered, averaged over the month.', 'fleet')
    Compute_Power = Output_('Fleet compute power running', 'W', 'Power drawn by the running racks.', 'fleet')
    GPU_Hours = Output_('GPU-hours sold', 'GPU-h', 'GPU-hours sold this month.', 'fleet')
    Active = Output_('Spacecraft in their service life', 'spacecraft', 'Launched and not retired, including any '
                     'lost (the ground equivalent runs all of these).', 'fleet')


class Compute_Pool_:
    """Running totals for the racks in orbit, each weighted by Factor ** age
    (1 for GPU-hours; the price factor for GPU-hours × price relative to new).

      Full      Σ N · (q_compute · Factor)^a              cohorts powering every rack
      Part      Σ N · (q_compute · Factor)^a              cohorts being throttled
      Part_Deg  Σ N · (q_compute · q_degrade · Factor)^a
    A throttled cohort runs (solar · q_degrade^a − overhead) / needed of its
    racks, so its running racks follow from Part and Part_Deg."""

    def __init__(self, Factor, n):
        self.Factor = Factor
        self.Full, self.Part, self.Part_Deg = np.zeros(n), np.zeros(n), np.zeros(n)

    def Running_(self, life):
        """Spacecraft-equivalents with every rack running."""
        needed = np.where(life.Needed > 0, life.Needed, 1)
        return self.Full + (life.Solar_Power_BOL * self.Part_Deg - life.Overhead * self.Part) / needed


class Fleet_(Component_):
    """The constellation: built up, then maintained at Size until the end.

    Besides the compute pools it keeps
      Count         spacecraft in their service life (losses ignored), for the ground
      Count_Priced  the same, weighted by the price factor
      Craft         Σ N · q_craft^a            spacecraft not lost
      Solar         Σ N · (q_craft · q_degrade)^a
    """
    Children = ('Lifecycle', 'Costs', 'Finance', 'Breakdown')

    def __init__(self, Inputs, Spacecraft, Deployment, Scale_Efficiency, Operations, Market, n_months):
        super().__init__(Inputs)
        self.Spacecraft, self.Deployment = Spacecraft, Deployment
        self.Scale_Efficiency, self.Operations = Scale_Efficiency, Operations
        self.Lifecycle = Lifecycle_(Spacecraft, Market)
        self.Capital = Space_Capital_(Spacecraft, Scale_Efficiency)
        self.Finance = Finance_(Market, n_months)

        n = len(self.Size)
        self.Launch_History = np.zeros((n_months, n))
        self.In_Service_History = np.zeros((n_months, n))
        self.Launched_Total = np.zeros(n)
        self.Count, self.Count_Priced, self.Craft, self.Solar = (np.zeros(n) for _ in range(4))
        self.Pools = (Compute_Pool_(1.0, n), Compute_Pool_(self.Lifecycle.Q_Price, n))

    # ---- One month ----

    def Step_(self, month):
        """Age, retire and launch; book this month's costs and GPU-hours."""
        if month > 0:
            self.Age_()
        self.Throttle_(month)
        self.Retire_(month)
        launched = self.Launch_(month)
        state = self.Measure_(month, launched)
        self.Book_(month, state)
        return state

    def Age_(self):
        """Everything already in orbit gets a month older."""
        life = self.Lifecycle
        self.Count_Priced *= life.Q_Price
        self.Craft *= life.Q_Craft
        self.Solar *= life.Q_Craft * life.Q_Degrade
        for pool in self.Pools:
            pool.Full *= life.Q_Compute * pool.Factor
            pool.Part *= life.Q_Compute * pool.Factor
            pool.Part_Deg *= life.Q_Compute * life.Q_Degrade * pool.Factor

    def Throttle_(self, month):
        """Cohorts reaching the throttle age move from Full to Part; cohorts
        going dark leave Part (only the share not yet retired)."""
        life = self.Lifecycle
        throttle, dark = np.nan_to_num(life.Throttle_Age, posinf=0), np.nan_to_num(life.Dark_Age, posinf=0)
        goes_dark = life.Dark_Age > life.Throttle_Age
        moving = self.Cohort_(month, life.Throttle_Age) * life.Not_Retired_By_(life.Throttle_Age)
        leaving = np.where(goes_dark, self.Cohort_(month, life.Dark_Age) * life.Not_Retired_By_(life.Dark_Age), 0)
        for pool in self.Pools:
            moved = moving * (life.Q_Compute * pool.Factor) ** throttle
            pool.Full -= moved
            into = np.where(goes_dark, moved, 0)
            pool.Part += into
            pool.Part_Deg += into * life.Q_Degrade ** throttle
            left = leaving * (life.Q_Compute * pool.Factor) ** dark
            pool.Part -= left
            pool.Part_Deg -= left * life.Q_Degrade ** dark

    def Retire_(self, month):
        """Sub-batches reaching the end of their life leave every pool."""
        life = self.Lifecycle
        for age in life.Retire_Ages:
            gone = self.Cohort_(month, age) / life.SPLIT
            self.Count -= gone
            self.Count_Priced -= gone * life.Q_Price ** age
            self.Craft -= gone * life.Q_Craft ** age
            self.Solar -= gone * (life.Q_Craft * life.Q_Degrade) ** age
            in_full = age <= life.Throttle_Age
            in_part = (age > life.Throttle_Age) & (age <= life.Dark_Age)
            for pool in self.Pools:
                weight = gone * (life.Q_Compute * pool.Factor) ** age
                pool.Full -= np.where(in_full, weight, 0)
                pool.Part -= np.where(in_part, weight, 0)
                pool.Part_Deg -= np.where(in_part, weight * life.Q_Degrade ** age, 0)
        tiny = 1e-9 * self.Launched_Total                   # rounding noise
        for total in self.Totals_():
            total[total < tiny] = 0

    def Launch_(self, month):
        """Top the constellation back up (the new spacecraft are age 0)."""
        launched = self.Deployment.Launches_(month, self.Craft.copy(), self.Size)
        self.Launch_History[month] = launched
        self.Launched_Total += launched
        for total in (self.Count, self.Count_Priced, self.Craft, self.Solar, *(p.Full for p in self.Pools)):
            total += launched
        return launched

    def Measure_(self, month, launched):
        """What the fleet does this month. Sub-batches in their last month
        only serve part of it."""
        life = self.Lifecycle
        running = [pool.Running_(life) for pool in self.Pools]
        count, count_priced, craft = self.Count.copy(), self.Count_Priced.copy(), self.Craft.copy()
        solar = life.Solar_Power_BOL * self.Solar
        for age, fraction in zip(life.Last_Ages, life.Last_Fractions):
            short = self.Cohort_(month, age) / life.SPLIT * (1 - fraction)
            count -= short
            count_priced -= short * life.Q_Price ** age
            craft -= short * life.Q_Craft ** age
            solar -= short * life.Solar_Power_BOL * (life.Q_Craft * life.Q_Degrade) ** age
            for i, pool in enumerate(self.Pools):
                running[i] = running[i] - short * (life.Q_Compute * pool.Factor) ** age * life.Running_Fraction_(age)
        running, running_priced = np.maximum(running[0], 0), np.maximum(running[1], 0)
        self.In_Service_History[month] = np.maximum(craft, 0)
        return Fleet_Month_(
            Launched=launched, Launched_Total=self.Launched_Total.copy(),
            In_Service=np.maximum(craft, 0), Solar_Power=np.maximum(solar, 0),
            GPUs_Running=running * life.GPUs, Compute_Power=running * life.Compute_Power,
            GPU_Hours=running * life.GPU_Hours_Full, Active=np.maximum(count, 0),
            # GPU-hours × price relative to new hardware, in orbit and on the ground
            Priced_GPU_Hours=running_priced * life.GPU_Hours_Full,
            Priced_Ground_Hours=np.maximum(count_priced, 0) * life.GPU_Hours_Full)

    def Book_(self, month, state):
        """This month's capital, running costs and GPU-hours."""
        manufacturing, launch = self.Scale_Efficiency.Build_(state.Launched)
        operations = self.Operations
        self.Finance.Record_(
            month,
            capital={'Manufacturing': manufacturing, 'Launch': launch},
            operations={'Launch_Insurance': operations.Launch_Insurance_(manufacturing + launch),
                        'In_Orbit_Insurance': operations.In_Orbit_Insurance_(
                            self.Scale_Efficiency.Average_Spacecraft_Cost, state.In_Service),
                        'Ground_Control': operations.Ground_Control_(state.In_Service)},
            gpu_hours=state.GPU_Hours, priced_hours=state.Priced_GPU_Hours)

    def Settle_(self):
        """Price the GPU-hours (cost-plus) and total up. Returns the monthly cash flows."""
        monthly = self.Finance.Settle_()
        self.Costs = Space_Costs_(self.Finance)
        self.Breakdown = Space_Breakdown_(self.Finance, self.Spacecraft)
        # The results that need the stored history, then free it (memory)
        self.Built, self.Peak_In_Service, self.Time_To_90_Percent      # noqa: B018 (cached)
        self.Launch_History = self.In_Service_History = None
        return monthly

    # ---- Helpers on the stored history ----

    def Cohort_(self, month, age):
        """Spacecraft launched `age` months before `month` (age per sample)."""
        launch_month = month - age
        ok = np.isfinite(launch_month) & (launch_month >= 0) & (launch_month < len(self.Launch_History))
        rows = np.where(ok, launch_month, 0).astype(int)
        return np.where(ok, self.Launch_History[rows, np.arange(self.Launch_History.shape[1])], 0.0)

    def Totals_(self):
        yield from (self.Count, self.Count_Priced, self.Craft, self.Solar)
        for pool in self.Pools:
            yield from (pool.Full, pool.Part, pool.Part_Deg)

    # ---- Results ----

    @Output_('Spacecraft built', 'spacecraft', Basis='fleet')
    def Built(self):
        """Every spacecraft launched over the simulation, replacements included."""
        return self.Launch_History.sum(0)

    @Output_('Launches', 'launches', Basis='fleet')
    def Launches(self):
        """Launches over the simulation (shared launches counted as fractions)."""
        per_launch = self.Deployment.Launch_Vehicle.Spacecraft_Per_Launch
        return np.where(per_launch > 0, self.Built / np.where(per_launch > 0, per_launch, 1), np.nan)

    @Output_('Peak spacecraft in service', 'spacecraft', Basis='fleet')
    def Peak_In_Service(self):
        """Most spacecraft in service in any month."""
        return self.In_Service_History.max(0)

    @Output_('Time to 90 % constellation', 'yr', Basis='intensive')
    def Time_To_90_Percent(self):
        """From the first launch until 90 % of the fleet size is in service (the fleet
        often levels off just below full, as replacements catch up). NaN if never."""
        full = self.In_Service_History >= 0.9 * self.Size
        return np.where(full.any(axis=0), np.argmax(full, axis=0) / 12, np.nan)
