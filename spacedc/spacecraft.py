"""One spacecraft, designed at launch (beginning of life, BOL).

Solar power sets the size: the racks fill the power budget, the radiators
are sized to the heat the racks make, and the structure scales with the
hardware it carries.

    Spacecraft_
    ├── Solar_Panels_
    ├── Thermal_System_
    │   ├── Cooling_Loop_      pumps and heat pump between racks and radiators
    │   └── Radiators_
    ├── Compute_Racks_
    │   └── Rack_
    ├── Bus_
    ├── Structure_
    └── Reliability            (inputs only)

Each part keeps a reference to its spacecraft, so it can read what it needs
from the others (e.g. the racks read the solar power).
"""
import numpy as np

from .component import CELSIUS_TO_KELVIN, STEFAN_BOLTZMANN, Component_, Output_


class Part_(Component_):
    """A part of a spacecraft."""

    def __init__(self, Inputs, Spacecraft):
        super().__init__(Inputs)
        self.Spacecraft = Spacecraft

    @property
    def Environment(self):
        return self.Spacecraft.Environment


class Solar_Panels_(Part_):

    @Output_('Solar power density, BOL', 'W/m²', Basis='intensive')
    def Power_Per_M2(self):
        """Electrical power per m² = efficiency × solar flux."""
        return self.Efficiency * self.Environment.Solar_Flux

    @Output_('Solar panel power, BOL', 'W')
    def Power(self):
        """Total solar array output at beginning of life."""
        return self.Power_Per_M2 * self.Area

    @Output_('Solar panel mass', 'kg')
    def Mass(self):
        """Areal mass × area."""
        return self.Mass_Per_M2 * self.Area

    @Output_('Solar specific power, BOL', 'W/kg', Basis='intensive')
    def Power_Per_Kg(self):
        """Electrical power per kg of array."""
        return self.Power_Per_M2 / self.Mass_Per_M2

    @Output_('Initial solar panel cost', '$')
    def Cost(self):
        """Cost per m² × area, before scale efficiency."""
        return self.Cost_Per_M2 * self.Area


class Cooling_Loop_(Part_):
    """Moves heat from the racks to the radiators. If the radiators run hotter
    than the coolant, a heat pump lifts the heat, which costs power."""

    @Output_('Cooling loop cold side', 'K', Basis='intensive')
    def Cold_Side(self):
        """Rack coolant supply temperature − exchanger ΔT."""
        return self.Spacecraft.Compute_Racks.Rack.Coolant_Temperature + CELSIUS_TO_KELVIN - self.Exchanger_Delta_T

    @Output_('Cooling loop hot side', 'K', Basis='intensive')
    def Hot_Side(self):
        """Radiator temperature + exchanger ΔT."""
        return self.Spacecraft.Thermal_System.Radiators.Temperature + CELSIUS_TO_KELVIN + self.Exchanger_Delta_T

    @Output_('Heat pump lift', 'K', Basis='intensive')
    def Lift(self):
        """How far a heat pump must raise the temperature (0 if the radiator is cold enough)."""
        return np.maximum(self.Hot_Side - self.Cold_Side, 0)

    @Output_('Heat pump power / heat moved', '', Basis='intensive')
    def Heat_Pump_Fraction(self):
        """Lift / cold side / Carnot fraction."""
        return self.Lift / self.Cold_Side / self.Carnot_Fraction

    @Output_('Cooling power / compute power', '', Basis='intensive')
    def Power_Fraction(self):
        """Pump + heat pump power per watt of compute."""
        return self.Pump_Power_Fraction + self.Heat_Pump_Fraction


class Radiators_(Part_):
    """Radiator panels, sized to reject the heat load (times the margin)."""

    @property
    def Kelvin(self):
        return self.Temperature + CELSIUS_TO_KELVIN

    @Output_('Radiator emitted heat', 'W/m²', Basis='intensive')
    def Emitted_Per_M2(self):
        """faces × ε × σ × T⁴."""
        return self.Faces * self.Emissivity * STEFAN_BOLTZMANN * self.Kelvin ** 4

    @Output_('Radiator absorbed Earth infrared', 'W/m²', Basis='intensive')
    def Earth_IR_Per_M2(self):
        """faces × view factor × ε × Earth IR flux."""
        return self.Faces * self.Earth_View_Factor * self.Emissivity * self.Environment.Earth_IR_Flux

    @Output_('Radiator absorbed albedo', 'W/m²', Basis='intensive')
    def Albedo_Per_M2(self):
        """faces × view factor × α × albedo × terminator factor × solar flux."""
        e = self.Environment
        return (self.Faces * self.Earth_View_Factor * self.Solar_Absorptivity
                * e.Earth_Albedo * e.Albedo_Terminator_Factor * e.Solar_Flux)

    @Output_('Radiator net heat rejection per m²', 'W/m²', Basis='intensive')
    def Net_Per_M2(self):
        """Emitted − Earth infrared − albedo. ≤ 0 means the radiator cannot work."""
        return self.Emitted_Per_M2 - self.Earth_IR_Per_M2 - self.Albedo_Per_M2

    @Output_('Radiator area', 'm²')
    def Area(self):
        """Margin × heat load / net rejection per m²."""
        heat = self.Spacecraft.Compute_Racks.Heat_Load
        return np.where(self.Net_Per_M2 > 0, self.Margin * heat / self.Net_Per_M2, np.nan)

    @Output_('Radiator mass', 'kg')
    def Mass(self):
        """Areal mass × area."""
        return self.Mass_Per_M2 * self.Area

    @Output_('Radiator heat rejection capacity', 'W')
    def Capacity(self):
        """Net rejection per m² × area."""
        return self.Net_Per_M2 * self.Area

    @Output_('Initial radiator cost', '$')
    def Cost(self):
        """Cost per m² × area, before scale efficiency."""
        return self.Cost_Per_M2 * self.Area


class Thermal_System_(Part_):
    Children = ('Radiators', 'Cooling_Loop')

    def __init__(self, Inputs, Spacecraft):
        super().__init__(Inputs, Spacecraft)
        self.Radiators = Radiators_(Inputs.Radiators, Spacecraft)
        self.Cooling_Loop = Cooling_Loop_(Inputs.Cooling_Loop, Spacecraft)


class Rack_(Part_):
    """One compute rack (inputs); the same rack is used on the ground."""

    @Output_('Rack volume', 'm³', Basis='rack')
    def Volume(self):
        """Height × width × depth."""
        return self.Height * self.Width * self.Depth


class Compute_Racks_(Part_):
    """As many whole racks as the solar power can run."""
    Children = ('Rack',)

    def __init__(self, Inputs, Spacecraft):
        super().__init__(Inputs, Spacecraft)
        self.Rack = Rack_(Inputs.Rack, Spacecraft)

    @Output_('Power available for compute, BOL', 'W')
    def Available_Power(self):
        """(Solar − overhead) / (1 + cooling fraction)."""
        s = self.Spacecraft
        cooling = s.Thermal_System.Cooling_Loop.Power_Fraction
        return np.maximum(s.Solar_Panels.Power - s.Bus.Overhead_Power, 0) / (1 + cooling)

    @Output_('Racks', '')
    def Count(self):
        """Whole racks the solar power can run."""
        return np.floor(self.Available_Power / self.Rack.Power)

    @Output_('Compute power, BOL', 'W')
    def Power(self):
        """Racks × rack power."""
        return self.Count * self.Rack.Power

    @Output_('GPUs', '')
    def GPUs(self):
        """Racks × GPUs per rack."""
        return self.Count * self.Rack.GPUs

    @Output_('GPU memory', 'TB')
    def GPU_Memory(self):
        """Racks × GPU memory per rack."""
        return self.Count * self.Rack.GPU_Memory

    @Output_('CPU memory', 'TB')
    def CPU_Memory(self):
        """Racks × CPU memory per rack."""
        return self.Count * self.Rack.CPU_Memory

    @Output_('Cooling loop power, BOL', 'W')
    def Cooling_Power(self):
        """Compute power × cooling fraction."""
        return self.Power * self.Spacecraft.Thermal_System.Cooling_Loop.Power_Fraction

    @Output_('Heat to reject, BOL', 'W')
    def Heat_Load(self):
        """Compute + cooling + overhead power. All electrical power becomes heat."""
        return self.Power + self.Cooling_Power + self.Spacecraft.Bus.Overhead_Power

    @Output_('Compute mass', 'kg')
    def Mass(self):
        """Racks × rack mass."""
        return self.Count * self.Rack.Mass

    @Output_('Compute volume', 'm³')
    def Volume(self):
        """Racks × rack volume."""
        return self.Count * self.Rack.Volume

    @Output_('Initial rack cost', '$')
    def Cost(self):
        """Racks × rack price, before scale efficiency."""
        return self.Count * self.Rack.Price


class Bus_(Part_):
    """Avionics, attitude control, propulsion and comms: fixed mass and power."""

    @Output_('Initial bus cost', '$')
    def Cost(self):
        """Bus mass × cost per kg, before scale efficiency."""
        return self.Cost_Per_Kg * self.Mass


class Structure_(Part_):
    """Holds everything together; its mass scales with what it carries."""

    @Output_('Solar + radiator + compute mass', 'kg')
    def Carried_Mass(self):
        """The hardware the structure supports."""
        s = self.Spacecraft
        return s.Solar_Panels.Mass + s.Thermal_System.Radiators.Mass + s.Compute_Racks.Mass

    @Output_('Structure mass', 'kg')
    def Mass(self):
        """Structure fraction × (solar + radiator + compute mass)."""
        return self.Mass_Fraction * self.Carried_Mass

    @Output_('Initial structure cost', '$')
    def Cost(self):
        """Structure mass × cost per kg, before scale efficiency."""
        return self.Cost_Per_Kg * self.Mass


class Spacecraft_(Component_):
    Children = ('Solar_Panels', 'Thermal_System', 'Compute_Racks', 'Bus', 'Structure', 'Reliability')

    def __init__(self, Inputs, Environment):
        super().__init__(Inputs)
        self.Environment = Environment
        self.Solar_Panels = Solar_Panels_(Inputs.Solar_Panels, self)
        self.Thermal_System = Thermal_System_(Inputs.Thermal_System, self)
        self.Compute_Racks = Compute_Racks_(Inputs.Compute_Racks, self)
        self.Bus = Bus_(Inputs.Bus, self)
        self.Structure = Structure_(Inputs.Structure, self)
        self.Reliability = Component_(Inputs.Reliability)

    @Output_('Total spacecraft mass', 'kg')
    def Mass(self):
        """Solar + radiators + compute + structure + bus."""
        return self.Structure.Carried_Mass + self.Structure.Mass + self.Bus.Mass

    @Output_('Initial Spacecraft Cost, excluding racks', '$')
    def Hardware_Cost(self):
        """Cost to make the first spacecraft without its racks: solar + radiators +
        structure + bus, before scale efficiency."""
        return (self.Solar_Panels.Cost + self.Thermal_System.Radiators.Cost
                + self.Structure.Cost + self.Bus.Cost)

    @Output_('Initial Spacecraft Cost', '$')
    def Cost(self):
        """Cost to make the first spacecraft: hardware + racks, before launch,
        insurance and scale efficiency."""
        return self.Hardware_Cost + self.Compute_Racks.Cost
