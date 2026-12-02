"""Getting spacecraft to orbit.

Launch_Vehicle_  how many spacecraft fit on one launch (by mass and by volume)
Deployment_      how many launch each month: the launch rate ramps up linearly,
                 and each month tops the constellation back up to its size
"""
import numpy as np

from .component import Component_, Output_


class Launch_Vehicle_(Component_):

    def __init__(self, Inputs, Spacecraft):
        super().__init__(Inputs)
        self.Spacecraft = Spacecraft

    @Output_('Payload bay volume', 'm³', Basis='intensive')
    def Bay_Volume(self):
        """π × diameter² / 4 × length."""
        return np.pi * self.Fairing_Diameter ** 2 / 4 * self.Fairing_Length

    @Output_('Racks per launch (volume limit)', '', Basis='intensive')
    def Racks_Per_Launch(self):
        """Racks that fit in the payload bay by volume."""
        return np.floor(self.Packing_Fraction * self.Bay_Volume / self.Spacecraft.Compute_Racks.Rack.Volume)

    @Output_('Max spacecraft per launch by mass limit', '', Basis='intensive')
    def Per_Launch_By_Mass(self):
        """0 means too heavy for one launch."""
        return np.floor(self.Payload / self.Spacecraft.Mass)

    @Output_('Max spacecraft per launch by volume limit', '', Basis='intensive')
    def Per_Launch_By_Volume(self):
        """Racks per launch / racks per spacecraft."""
        return np.floor(self.Racks_Per_Launch / self.Spacecraft.Compute_Racks.Count)

    @Output_('Spacecraft per launch', '', Basis='intensive')
    def Spacecraft_Per_Launch(self):
        """The tighter of the mass and volume limits."""
        return np.minimum(self.Per_Launch_By_Mass, self.Per_Launch_By_Volume)

    @Output_('Initial launch price share', '$')
    def Price_Share(self):
        """Launch price / spacecraft per launch, before learning (inf if it does not
        fit). See the fleet's capital for what launches actually cost."""
        return self.Price / self.Spacecraft_Per_Launch


class Deployment_(Component_):
    """The launch rate rises linearly from Launches_Start to Launches_Max over
    Ramp_Time. Each month, spacecraft launch to bring the fleet back up to its
    size (building it up at first, then replacing retired or lost ones), as
    far as the launch rate allows. The fleet is maintained right up to the end
    of the simulation."""

    def __init__(self, Inputs, Launch_Vehicle):
        super().__init__(Inputs)
        self.Launch_Vehicle = Launch_Vehicle

    def Capacity_(self, month):
        """Spacecraft that can be launched this month."""
        ramp = np.maximum(self.Ramp_Time * 12, 1e-9)
        launches = self.Launches_Start + (self.Launches_Max - self.Launches_Start) * np.minimum(month / ramp, 1)
        return np.nan_to_num(launches * self.Launch_Vehicle.Spacecraft_Per_Launch)

    def Launches_(self, month, in_service, target):
        """Spacecraft to launch: up to the target fleet size, within capacity."""
        return np.minimum(np.maximum(target - in_service, 0), self.Capacity_(month))
