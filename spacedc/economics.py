"""What things cost beyond the hardware itself.

Learning_Curve_    Wright's law: unit cost falls as more units are built
Scale_Efficiency_  learning on manufacturing and launches, as the fleet is built
Operations_        insurance and ground control
Market_            pricing and discounting
"""
import numpy as np

from .component import Component_, Output_


class Learning_Curve_:
    """Wright's law: the k-th unit costs (first-unit cost) × k^b, b = log2(rate),
    but never less than Floor × the first unit. A rate of 0.85 means each
    doubling of the number built cuts unit cost by 15 %."""

    def __init__(self, Rate, Floor=0.0):
        self.Rate, self.Floor = Rate, Floor
        self.B = np.asarray(np.log2(Rate), dtype=float)

    def Sum_(self, m):
        """Σ k^b for k = 1 … m (Euler–Maclaurin; exact at m = 1)."""
        b, m = self.B, np.maximum(m, 1)
        return (m ** (b + 1) - 1) / (b + 1) + (1 + m ** b) / 2 + b * (m ** (b - 1) - 1) / 12

    def Average_Factor_(self, count):
        """Average unit cost / first-unit cost over units 1 … count. Units past
        k* = Floor^(1/b) all cost the floor."""
        count = np.maximum(np.asarray(count, dtype=float), 1)
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            k_floor = np.where((self.B < 0) & (self.Floor > 0), np.asarray(self.Floor, float) ** (1 / self.B), np.inf)
        learning = np.minimum(count, np.maximum(k_floor, 1))
        return (self.Sum_(learning) + self.Floor * np.maximum(count - learning, 0)) / count

    def Unit_Factor_(self, k):
        """Cost of the k-th unit / first-unit cost."""
        return np.maximum(np.maximum(k, 1) ** self.B, self.Floor)

    def Total_Factor_(self, count):
        """Σ unit cost factors for the first `count` units. Fractional counts are
        allowed; below one unit the cost is linear in the count."""
        count = np.asarray(count, dtype=float)
        whole = np.maximum(count, 1)
        return np.where(count < 1, count, whole * self.Average_Factor_(whole))

    def Slice_(self, before, count):
        """Σ unit cost factors for units before+1 … before+count."""
        return self.Total_Factor_(before + count) - self.Total_Factor_(before)


class Scale_Efficiency_(Component_):
    """Counts everything built and launched so far, and prices each month's
    build on the learning curves. Later spacecraft (replacements included)
    cost less."""

    def __init__(self, Inputs, Spacecraft, Launch_Vehicle):
        super().__init__(Inputs)
        self.Spacecraft, self.Launch_Vehicle = Spacecraft, Launch_Vehicle
        self.Manufacturing = Learning_Curve_(self.Manufacturing_Learning_Rate, self.Learning_Floor)
        self.Launching = Learning_Curve_(self.Launch_Learning_Rate, self.Learning_Floor)
        zeros = np.zeros_like(self.Learning_Floor)
        self.Built, self.Launched = zeros.copy(), zeros.copy()                     # so far
        self.Built_Factor, self.Launched_Factor = zeros.copy(), zeros.copy()       # Σ learning factor
        self.Manufacturing_Spend, self.Launch_Spend = zeros.copy(), zeros.copy()   # $
        self.Month_Factor = zeros.copy()      # Σ learning factor of this month's build

    def Build_(self, count):
        """Make and launch `count` more spacecraft. Returns what it costs: the
        manufacturing spend and the launch spend."""
        launches = np.nan_to_num(count / self.Launch_Vehicle.Spacecraft_Per_Launch, posinf=0)
        built = self.Manufacturing.Slice_(self.Built, count)
        launched = self.Launching.Slice_(self.Launched, launches)
        manufacturing = self.Spacecraft.Cost * built
        launch = self.Launch_Vehicle.Price * launched
        self.Built += count
        self.Launched += launches
        self.Built_Factor += built
        self.Month_Factor = built
        self.Launched_Factor += launched
        self.Manufacturing_Spend += manufacturing
        self.Launch_Spend += launch
        return manufacturing, launch

    @property
    def Average_Spacecraft_Cost(self):
        """Average cost to make the spacecraft built so far."""
        with np.errstate(divide='ignore', invalid='ignore'):
            return self.Manufacturing_Spend / self.Built

    @Output_('Initial Spacecraft Cost', '$')
    def Initial_Spacecraft_Cost(self):
        """Cost to make the first spacecraft (hardware + racks), before scale efficiency."""
        return self.Spacecraft.Cost

    @Output_('Final Spacecraft Cost', '$')
    def Final_Spacecraft_Cost(self):
        """Cost to make the last spacecraft built, after scale efficiency."""
        return self.Spacecraft.Cost * self.Manufacturing.Unit_Factor_(self.Built)

    @Output_('Manufacturing scale factor', '', Basis='intensive')
    def Manufacturing_Factor(self):
        """Average unit cost / first-unit cost, over every spacecraft built."""
        return self.Built_Factor / self.Built

    @Output_('Launch scale factor', '', Basis='intensive')
    def Launch_Factor(self):
        """Average launch price / first launch price."""
        return self.Launched_Factor / self.Launched


class Operations_(Component_):
    """Running costs: launch insurance (one-off), in-orbit insurance (an annual
    premium, charged monthly) and ground control (per GW of compute)."""

    def __init__(self, Inputs, Spacecraft):
        super().__init__(Inputs)
        self.Spacecraft = Spacecraft

    @property
    def Compute_GW(self):
        return self.Spacecraft.Compute_Racks.Power / 1e9

    def Launch_Insurance_(self, spend):
        """One-off premium on what was made and launched."""
        return self.Launch_Insurance_Rate * spend

    def In_Orbit_Insurance_(self, spacecraft_value, in_service):
        """One month's premium for the spacecraft in service."""
        return self.In_Orbit_Insurance_Rate / 12 * spacecraft_value * in_service

    def Ground_Control_(self, count):
        """One month of operations for `count` spacecraft (or ground equivalents)."""
        return self.Ground_Control_Cost * self.Compute_GW / 12 * count


class Market_(Component_):
    """Cost-plus pricing and discounting. The price for new hardware is set at
    the end of the run (break-even × Price_Multiple); each satellite's price
    then falls with its own age, at Price_Decline per year."""

    @property
    def Monthly_Price_Factor(self):
        """Price of hardware one month older, relative."""
        return (1 - self.Price_Decline) ** (1 / 12)

    def Discount_(self, months):
        """Discount factors at the start and the end of each month."""
        m = np.asarray(months)[:, None]
        return (1 + self.Discount_Rate) ** (-m / 12), (1 + self.Discount_Rate) ** (-(m + 1) / 12)
