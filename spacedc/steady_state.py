"""Steady state: the constellation once it is full, when launches simply
replace retired and lost satellites.

Everything follows from one satellite's whole life (losses and the lifetime
spread included), so it depends neither on the build-up nor on where the
simulation ends.
"""
from functools import cached_property

import numpy as np

from .component import Component_, Output_


class Steady_State_(Component_):

    def __init__(self, Fleet, Ground_Data_Centre, Launch_Vehicle, Operations):
        super().__init__()
        self.Fleet, self.Ground = Fleet, Ground_Data_Centre
        self.Launch_Vehicle, self.Operations = Launch_Vehicle, Operations

    @cached_property
    def Life(self):
        """One satellite's life summed month by month, from launch to retirement:
        satellite-months in service, GPU-hours sold, and the same for its
        ground equivalent (which is never lost and never throttled)."""
        life = self.Fleet.Lifecycle
        craft_months = gpu_hours = ground_months = ground_hours = 0.0
        for age in range(int(np.ceil(np.max(life.Lives)))):
            serving = life.Serving_(age)
            craft_months = craft_months + serving * life.Q_Craft ** age
            gpu_hours = gpu_hours + serving * life.Q_Compute ** age * life.Running_Fraction_(age) * life.GPU_Hours_Full
            ground_months = ground_months + serving
            ground_hours = ground_hours + serving * life.GPU_Hours_Full
        return craft_months, gpu_hours, ground_months, ground_hours

    @Output_('Average years in service per satellite', 'yr', Basis='intensive')
    def Service_Years(self):
        """Expected service, allowing for losses and the lifetime spread."""
        return self.Life[0] / 12

    @Output_('Steady-state satellites built per year', 'spacecraft/yr', Basis='intensive')
    def Replacements_Per_Year(self):
        """Fleet size / average years in service."""
        return self.Fleet.Size / self.Service_Years

    @Output_('Steady-state launches per year', 'launches/yr', Basis='intensive')
    def Launches_Per_Year(self):
        """Satellites built per year / spacecraft per launch."""
        return self.Replacements_Per_Year / self.Launch_Vehicle.Spacecraft_Per_Launch

    @Output_('Lifetime GPU-hours per satellite', 'GPU-h')
    def GPU_Hours(self):
        """GPU-hours one satellite sells over its whole life."""
        return self.Life[1]

    @Output_('Total cost of ownership per satellite', '$')
    def Lifecycle_Cost(self):
        """Spacecraft Cost + launch + launch insurance + in-orbit insurance and
        ground control over its whole life."""
        capital, operations = self.Fleet.Capital, self.Operations
        made_and_launched = capital.Spacecraft_Cost + capital.Launch
        per_month = (operations.In_Orbit_Insurance_(capital.Spacecraft_Cost, 1)
                     + operations.Ground_Control_(1))
        return made_and_launched + operations.Launch_Insurance_(made_and_launched) + per_month * self.Life[0]

    @Output_('Steady-state cost per GPU-hour', '$/GPU-h', Basis='intensive')
    def Cost_Per_GPU_Hour(self):
        """Total cost of ownership per satellite / its lifetime GPU-hours."""
        return self.Lifecycle_Cost / self.GPU_Hours

    @Output_('Steady-state cost per year', '$/yr', Basis='intensive')
    def Annual_Cost(self):
        """Satellites built per year × total cost of ownership per satellite."""
        return self.Replacements_Per_Year * self.Lifecycle_Cost

    @Output_('Steady-state cost per GPU-hour (ground)', '$/GPU-h', Basis='intensive')
    def Ground_Cost_Per_GPU_Hour(self):
        """The same for the ground equivalent."""
        running = sum(self.Ground.Running_Costs_(1).values())
        return (self.Ground.Capital.Total + running * self.Life[2]) / self.Life[3]

    @Output_('Steady-state cost per GPU-hour, space / ground', '', Basis='intensive')
    def Cost_Ratio(self):
        """Below 1 means space is cheaper once both are running steadily."""
        return self.Cost_Per_GPU_Hour / self.Ground_Cost_Per_GPU_Hour
